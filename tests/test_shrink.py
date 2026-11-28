"""Checks shrinking against every failing schedule of the oversell.

Runs that made draws come last, on small worlds of the tests' own.
"""

import collections
import dataclasses
import itertools

import pytest

from anyorder import configuration
from anyorder import explore
from anyorder import oracle
from anyorder import scheduler
from anyorder import shrink
from anyorder.scenarios import oversell

# One buyer reads, the other runs to its end, the first finishes.
_SMALLEST = {
    ("buyer-1", "buyer-2", "buyer-2", "buyer-2", "buyer-1", "buyer-1"),
    ("buyer-2", "buyer-1", "buyer-1", "buyer-1", "buyer-2", "buyer-2"),
}
_THIRD_BUYER_LAST = (
    "buyer-1", "buyer-2", "buyer-2", "buyer-2", "buyer-1", "buyer-1",
    "buyer-3")


class _Roll:
    """A world that keeps the names called out, in order."""

    def __init__(self) -> None:
        self.names: list[str] = []

    def call_out(self, name: str) -> None:
        self.names.append(name)


def _roll_call(
    invariant: scheduler.Invariant, calls: str = "aab"
) -> scheduler.Scenario:
    """A scenario whose agents call out their names.

    Args:
        invariant: What must hold of the roll.
        calls: One letter for each call an agent makes: with "aab", a calls
            out twice and b once.
    """
    async def caller(ctx: scheduler.AgentContext) -> None:
        for _ in range(calls.count(ctx.name)):
            await ctx.call("call_out", name=ctx.name)

    return scheduler.Scenario(
        name="roll-call",
        make_world=_Roll,
        agents={name: caller for name in sorted(set(calls))},
        invariants=(invariant,),
    )


class _Hall:
    """A world that tells each speaker who spoke before it."""

    def __init__(self) -> None:
        self.spoke: list[str] = []

    def speak(self, name: str) -> tuple[str, ...]:
        before = tuple(self.spoke)
        self.spoke.append(name)
        return before


def _hall(speaker: scheduler.Agent, apart: str) -> scheduler.Scenario:
    """Speakers a, b and c, where the two in apart must not both speak."""
    def both_spoke(hall: _Hall) -> str | None:
        if set(apart) <= set(hall.spoke):
            return f"{apart[0]} and {apart[1]} have both spoken"
        return None

    return scheduler.Scenario(
        name="hall",
        make_world=_Hall,
        agents={"a": speaker, "b": speaker, "c": speaker},
        invariants=(
            scheduler.Invariant("apart", both_spoke, every_step=True),
        ),
    )


class _Count:
    """A world that keeps one number."""

    def __init__(self) -> None:
        self.value = 0

    def reset(self) -> None:
        self.value = 0

    def add(self, amount: int) -> None:
        self.value += amount


def _never_three() -> scheduler.Scenario:
    """A scenario where b adds 2 and c resets, then adds 1 twice."""
    async def b(ctx: scheduler.AgentContext) -> None:
        await ctx.call("add", amount=2)

    async def c(ctx: scheduler.AgentContext) -> None:
        await ctx.call("reset")
        await ctx.call("add", amount=1)
        await ctx.call("add", amount=1)

    def never_three(count: _Count) -> str | None:
        return "the count is 3" if count.value == 3 else None

    return scheduler.Scenario(
        name="never-three",
        make_world=_Count,
        agents={"b": b, "c": c},
        invariants=(
            scheduler.Invariant("never-three", never_three, every_step=True),
        ),
    )


def _checked_at_the_end(scenario: scheduler.Scenario) -> scheduler.Scenario:
    """The same scenario with every invariant asked only at the end."""
    return dataclasses.replace(scenario, invariants=tuple(
        dataclasses.replace(invariant, every_step=False)
        for invariant in scenario.invariants))


def _failing(scenario: scheduler.Scenario) -> list[scheduler.RunResult]:
    return [
        run for run in explore.exhaust(scenario) if run.violation is not None]


def _counting(
    scenario: scheduler.Scenario
) -> tuple[scheduler.Scenario, list[None]]:
    """The same scenario, and a list that grows with each world it makes.

    A run makes one world, so the list counts the runs.
    """
    made: list[None] = []

    def make_world() -> object:
        made.append(None)
        return scenario.make_world()

    return dataclasses.replace(scenario, make_world=make_world), made


@pytest.mark.parametrize("schedule,switches", [
    ("", 0), ("a", 0), ("aa", 0), ("ab", 1), ("abba", 2), ("abab", 3)])
def test_context_switches_counts_changes_of_agent(schedule, switches):
    assert shrink.context_switches(schedule) == switches


def test_size_stops_at_the_violation():
    failure = explore.replay(oversell.naive(buyers=3), _THIRD_BUYER_LAST)
    # The second order is the sixth call, so buyer-3 and the switch to it
    # are not counted.
    assert failure.violation.step == 6
    assert shrink.size(failure) == (2, 2)
    assert shrink.context_switches(failure.schedule) == 3


def test_size_counts_the_whole_run_when_the_invariant_is_asked_at_the_end():
    scenario = _checked_at_the_end(oversell.naive(buyers=3))
    failure = explore.replay(scenario, _THIRD_BUYER_LAST)
    assert failure.violation.step == 7
    assert shrink.size(failure) == (3, 3)


def test_size_of_a_world_that_starts_broken_is_nothing():
    scenario = _roll_call(scheduler.Invariant(
        "never", lambda roll: "never holds", every_step=True))
    failure = explore.replay(scenario, ("a", "b", "a"))
    assert failure.violation.step == 0
    assert shrink.size(failure) == (0, 0)
    assert shrink.shrink(scenario, failure).result == failure


def test_size_refuses_a_run_that_passed():
    passing = explore.replay(oversell.atomic(), ("buyer-1", "buyer-2"))
    with pytest.raises(ValueError, match="broke no invariant"):
        shrink.size(passing)


def test_demo_failure_shrinks_from_4_context_switches_to_2():
    # The search's failure is buyer-1 buyer-2 buyer-1 buyer-2 buyer-2
    # buyer-1: the agent changes after steps 1, 2, 3 and 5, so 4 switches.
    # Two agents that both act make at least 1 switch, and a run with 1 is
    # serial, which sells one unit and passes. A run with 2 is a, then b,
    # then a. To fail, both must read 1, so a's first block is its read
    # alone: with its write in it b would read 0. b has no other block, so
    # its block is all three of its calls, and a's last block is its write
    # and its order. That is one schedule for each choice of a, so 2 is the
    # least and _SMALLEST holds every failure that reaches it.
    scenario = oversell.naive()
    failure = explore.explore(scenario, range(100))
    assert failure is not None
    assert shrink.size(failure.result) == (4, 2)
    shrunk = shrink.shrink(scenario, failure.result).result
    assert shrink.size(shrunk) == (2, 2)
    assert shrunk.schedule in _SMALLEST
    assert shrunk.violation.invariant == "no-oversell"
    assert explore.replay(scenario, shrunk.schedule) == shrunk


def test_every_two_buyer_failure_shrinks_to_2_context_switches():
    # A failing run starts with both reads, say a then b, and its four
    # other calls (a write and an order each) go in 6 ways:
    #   a b a a b b: 3 switches      a b b a a b: 3 switches
    #   a b a b a b: 5 switches      a b b a b a: 4 switches
    #   a b a b b a: 4 switches      a b b b a a: 2 switches
    # With 2 choices of a that is 2 runs with 2 switches, 4 with 3, 4 with
    # 4 and 2 with 5.
    scenario = oversell.naive()
    failing = _failing(scenario)
    assert collections.Counter(map(shrink.size, failing)) == {
        (2, 2): 2, (3, 2): 4, (4, 2): 4, (5, 2): 2}
    assert {
        run.schedule for run in failing if shrink.size(run) == (2, 2)
    } == _SMALLEST
    for run in failing:
        shrunk = shrink.shrink(scenario, run).result
        assert shrunk.schedule in _SMALLEST
        assert shrunk in failing


def test_every_three_buyer_failure_shrinks_to_two_buyers():
    # Two orders break the invariant and an order is a buyer's third call,
    # so two buyers make 6 calls before it breaks. As with two buyers, 2
    # switches are the least for them. The third buyer is not needed: put
    # off to the end it reads 0, after the violation.
    scenario = oversell.naive(buyers=3)
    failing = _failing(scenario)
    assert min(map(shrink.size, failing)) == (2, 2)
    for run in failing:
        shrunk = shrink.shrink(scenario, run).result
        assert shrink.size(shrunk) == (2, 2)
        assert shrunk.violation.invariant == "no-oversell"
        assert shrunk.violation.step == 6
        assert [step.result for step in shrunk.steps[6:]] == [0]
        assert shrunk in failing


def test_three_buyers_of_two_units_all_stay():
    # Three orders break the invariant, so every buyer makes its three
    # calls before it breaks. Three agents that all act make at least 2
    # switches, and a run with 2 is serial: it sells the two units and
    # passes. 3 are enough: a reads 2, b buys, a buys on its stale read, and
    # c reads 1 and buys.
    scenario = oversell.naive(stock=2, buyers=3)
    failing = _failing(scenario)
    assert min(map(shrink.size, failing)) == (3, 3)
    for run in failing:
        shrunk = shrink.shrink(scenario, run).result
        assert shrink.size(shrunk) == (3, 3)
        assert shrunk.violation.step == 9
        assert shrunk in failing


def test_invariant_asked_at_the_end_keeps_every_buyer():
    # The violation is seen once the run is over, so every step counts and
    # every buyer makes at least its read. Three agents make at least 2
    # switches, and a run with 2 is serial and passes. 3 are enough: a
    # reads, b buys, a buys and c reads 0.
    scenario = _checked_at_the_end(oversell.naive(buyers=3))
    failing = _failing(scenario)
    assert min(map(shrink.size, failing)) == (3, 3)
    for run in failing:
        shrunk = shrink.shrink(scenario, run).result
        assert shrink.size(shrunk) == (3, 3)
        assert shrunk in failing


def test_run_that_breaks_another_invariant_does_not_count():
    def buyer_1_orders_before_buyer_2(
        inventory: oversell.Inventory,
    ) -> str | None:
        if inventory.orders[:1] == ["buyer-2"]:
            return "buyer-2 ordered before buyer-1"
        return None

    scenario = oversell.naive()
    scenario = dataclasses.replace(scenario, invariants=(
        scheduler.Invariant(
            "buyer-1-orders-before-buyer-2", buyer_1_orders_before_buyer_2,
            every_step=True),
        *scenario.invariants))
    # buyer-1 orders at step 5 and buyer-2 at step 6, so only the oversell
    # is broken.
    failure = explore.replay(scenario, (
        "buyer-1", "buyer-2", "buyer-1", "buyer-2", "buyer-1", "buyer-2"))
    assert failure.violation.invariant == "no-oversell"
    shrunk = shrink.shrink(scenario, failure).result
    # In the other schedule of _SMALLEST buyer-2 orders at step 4, before
    # buyer-1, so the other invariant breaks before the oversell. In the
    # serial run that starts with buyer-2, which has 1 switch, buyer-2
    # orders at step 3 and buyer-1 reads 0, so only the other invariant
    # breaks.
    assert shrunk.schedule == (
        "buyer-2", "buyer-1", "buyer-1", "buyer-1", "buyer-2", "buyer-2")
    assert shrunk.violation.invariant == "no-oversell"


def test_as_many_switches_and_fewer_agents_is_smaller():
    def no_rally(roll: _Roll) -> str | None:
        """Fails on three calls in a row with a change of agent each time."""
        last = roll.names[-3:]
        if len(last) == 3 and last[0] != last[1] != last[2]:
            return f"rally: {' '.join(last)}"
        return None

    scenario = _roll_call(
        scheduler.Invariant("no-rally", no_rally, every_step=True), "aabc")
    failure = explore.replay(scenario, ("a", "b", "c", "a"))
    # a b c is a rally at step 3: 2 switches, 3 agents. A rally is 2
    # switches, so no failure has fewer. Putting a off gives b c a, still 3
    # agents. Putting b off gives a c a, a rally of 2 agents, which is kept.
    assert shrink.size(failure) == (2, 3)
    shrunk = shrink.shrink(scenario, failure).result
    assert shrunk.schedule == ("a", "c", "a", "b")
    assert shrink.size(shrunk) == (2, 2)


def test_fewer_switches_is_smaller_even_with_more_agents():
    async def restocker(ctx: scheduler.AgentContext) -> None:
        await ctx.call("write_stock", value=1)

    scenario = oversell.naive()
    scenario = dataclasses.replace(
        scenario, agents={**scenario.agents, "restocker": restocker})
    failure = explore.replay(scenario, (
        "buyer-1", "buyer-2", "buyer-1", "buyer-1", "buyer-2", "buyer-2",
        "restocker"))
    # Both buyers read 1 and the second order is step 6: 3 switches and 2
    # agents.
    assert shrink.size(failure) == (3, 2)
    shrunk = shrink.shrink(scenario, failure)
    # The first candidate puts buyer-1 off: buyer-2 buys, the restocker
    # writes 1 and buyer-1 buys. That serial run has 2 switches and 3
    # agents. Fewer switches come first, so it is kept. From it, putting
    # buyer-1 off changes nothing and is not run, with buyer-2 or the
    # restocker put off the second buyer reads 0, and no agent has two
    # blocks: 1 + 2 candidates.
    assert shrunk == shrink.Shrunk(explore.replay(scenario, (
        "buyer-2", "buyer-2", "buyer-2", "restocker",
        "buyer-1", "buyer-1", "buyer-1")), 3)
    assert shrink.size(shrunk.result) == (2, 3)
    # The search does not go back: the failure of the two buyers alone has
    # as many switches and fewer agents, and no move leads to it from here.
    assert shrink.size(explore.replay(scenario, (
        "buyer-1", "buyer-2", "buyer-2", "buyer-2", "buyer-1", "buyer-1",
        "restocker"))) == (2, 2)


def test_shrinking_can_end_above_the_smallest_failure():
    # b has one call, so there are 4 schedules, and the count goes:
    #   b c c c: 2, 0, 1, 2 and passes
    #   c b c c: 0, 2, 3 and fails at step 3 after 2 switches
    #   c c b c: 0, 1, 3 and fails at step 3 after 1 switch
    #   c c c b: 0, 1, 2, 4 and passes
    # From c b c c, putting b off or growing c's first block by its last
    # gives c c c b, and putting c off or growing its last block by its
    # first gives b c c c. Both pass, and each is run once: 2 candidates.
    # The smaller failure moves one step of c's last block and leaves the
    # other, which no move does.
    scenario = _never_three()
    failing = _failing(scenario)
    assert {run.schedule: shrink.size(run) for run in failing} == {
        ("c", "b", "c", "c"): (2, 2), ("c", "c", "b", "c"): (1, 2)}
    for run in failing:
        assert shrink.shrink(scenario, run) == shrink.Shrunk(run, 2)


def test_agents_left_when_the_order_runs_out_run_in_name_order():
    async def speaker(ctx: scheduler.AgentContext) -> None:
        """c speaks twice. a and b speak again unless c spoke before."""
        before = await ctx.call("speak", name=ctx.name)
        if ctx.name == "c" or "c" not in before:
            await ctx.call("speak", name=ctx.name)

    scenario = _hall(speaker, apart="ab")
    failure = explore.replay(scenario, ("c", "c", "a", "b"))
    # c spoke before a and b, so each of them speaks once and the invariant
    # breaks at step 4: 2 switches, 3 agents.
    assert shrink.size(failure) == (2, 3)
    shrunk = shrink.shrink(scenario, failure).result
    # With a or b put off the run still starts with c, and all three speak
    # before the invariant breaks. With c put off the order is a b c c:
    # neither a nor b has heard c, so the invariant breaks at step 2 and
    # each of them has a second call that the order does not hold. They
    # make those after c's two, in name order. 1 switch and 2 agents is the
    # least: a and b must both have spoken.
    assert shrunk.schedule == ("a", "b", "c", "c", "a", "b")
    assert shrink.size(shrunk) == (1, 2)


def test_entry_of_an_agent_that_has_finished_is_skipped():
    async def speaker(ctx: scheduler.AgentContext) -> None:
        """b speaks again if a spoke before it."""
        before = await ctx.call("speak", name=ctx.name)
        if ctx.name == "b" and "a" in before:
            await ctx.call("speak", name=ctx.name)

    scenario = _hall(speaker, apart="bc")
    failure = explore.replay(scenario, ("a", "b", "b", "c"))
    # b heard a, so it speaks twice, and the invariant breaks at step 4:
    # 2 switches, 3 agents.
    assert shrink.size(failure) == (2, 3)
    shrunk = shrink.shrink(scenario, failure).result
    # The first candidate puts a off: b b c a. b has not heard a and is
    # done after one call, so its second entry is skipped and c runs next,
    # not a, the first waiting agent. The invariant breaks at step 2, with
    # 1 switch and 2 agents, which is the least: b and c must both have
    # spoken.
    assert shrunk.schedule == ("b", "c", "a")
    assert shrink.size(shrunk) == (1, 2)


def test_agents_are_put_off_first_in_name_order_and_replays_not_counted():
    scenario = _roll_call(scheduler.Invariant(
        "never", lambda roll: "never holds", every_step=False), "abb")
    failure = explore.replay(scenario, ("b", "a", "b"))
    # Asked at the end, so all 3 steps count: b a b has 2 switches. The
    # first candidate puts a off: b b a has 1 and is kept. Putting b off
    # first, or joining b's blocks first, would give a b b. Two agents make
    # at least 1 switch, so nothing after it is smaller. From b b a,
    # putting a off changes nothing and is not run, putting b off gives
    # a b b, and no agent has two blocks. That is 1 + 1 candidates, and the
    # replay of b b a is not one of them.
    assert shrink.shrink(scenario, failure) == shrink.Shrunk(
        explore.replay(scenario, ("b", "b", "a")), 2)


def test_shrink_makes_one_run_for_each_candidate_and_for_each_run_it_keeps():
    scenario, made = _counting(_roll_call(scheduler.Invariant(
        "never", lambda roll: "never holds", every_step=False), "abb"))
    failure = explore.replay(scenario, ("b", "a", "b"))
    made.clear()
    # The search of the test above: 2 candidates, and the first is kept.
    # The given run is replayed once and the run that is kept once. The
    # candidate that is not kept is not replayed: 1 + 2 + 1 runs.
    assert shrink.shrink(scenario, failure).candidates == 2
    assert len(made) == 4


@pytest.mark.parametrize("schedule", sorted(_SMALLEST))
def test_smallest_failure_is_returned_as_it_is(schedule):
    scenario = oversell.naive()
    failure = explore.replay(scenario, schedule)
    # Each of the two agents put off gives a serial order. Joining the first
    # and the last block, either way, gives those two again, and an order
    # is run once: 2 candidates.
    assert shrink.shrink(scenario, failure) == shrink.Shrunk(failure, 2)


def test_shrink_refuses_a_run_that_passed():
    scenario = oversell.atomic()
    passing = explore.replay(scenario, ("buyer-1", "buyer-2"))
    with pytest.raises(ValueError, match="broke no invariant"):
        shrink.shrink(scenario, passing)


def test_shrink_of_a_run_that_passed_runs_nothing():
    scenario, made = _counting(oversell.atomic())
    passing = explore.replay(scenario, ("buyer-1", "buyer-2"))
    made.clear()
    with pytest.raises(ValueError, match="broke no invariant"):
        shrink.shrink(scenario, passing)
    # The run is refused before it is replayed.
    assert not made


def test_shrink_refuses_a_failure_that_does_not_replay():
    tickets = itertools.count()
    scenario = _roll_call(scheduler.Invariant(
        "ticket", lambda roll: f"ticket {next(tickets)}", every_step=False))
    failure = explore.replay(scenario, ("a", "b", "a"))
    with pytest.raises(
            scheduler.ReplayDivergenceError,
            match="schedule 'a b a' of 'roll-call'"):
        shrink.shrink(scenario, failure)


def test_shrink_refuses_a_failure_whose_steps_do_not_replay():
    tickets = itertools.count()

    class Ticketed(_Roll):
        def call_out(self, name: str) -> int:
            super().call_out(name)
            return next(tickets)

    scenario = dataclasses.replace(
        _roll_call(scheduler.Invariant(
            "never", lambda roll: "never holds", every_step=False)),
        make_world=Ticketed)
    failure = explore.replay(scenario, ("a", "b", "a"))
    # The violation is the same in every run. Only the results differ.
    with pytest.raises(
            scheduler.ReplayDivergenceError,
            match="schedule 'a b a' of 'roll-call'"):
        shrink.shrink(scenario, failure)


def test_shrink_refuses_a_failure_of_another_scenario():
    failure = explore.replay(oversell.naive(), sorted(_SMALLEST)[0])
    with pytest.raises(
            scheduler.ReplayDivergenceError, match="buyer-3 can still run"):
        shrink.shrink(oversell.naive(buyers=3), failure)


def test_shrink_refuses_a_smaller_run_that_does_not_replay():
    tickets = itertools.count()

    def ticket(roll: _Roll) -> str:
        """Fails with the same message only in the order a, b, a."""
        if roll.names == ["a", "b", "a"]:
            return "no ticket"
        return f"ticket {next(tickets)}"

    scenario = _roll_call(
        scheduler.Invariant("ticket", ticket, every_step=False))
    failure = explore.replay(scenario, ("a", "b", "a"))
    # The given run has 2 switches and replays. The two other orders have
    # 1, so either is smaller, and neither gives the same message twice.
    with pytest.raises(
            scheduler.ReplayDivergenceError,
            match="replayed to a different trace"):
        shrink.shrink(scenario, failure)


def test_shrinking_holds_a_run_against_its_steps_as_it_replays_it():
    tickets = itertools.count()

    async def caller(ctx: scheduler.AgentContext) -> None:
        # What it calls out outlives the run.
        await ctx.call("call_out", name=f"ticket {next(tickets)}")

    scenario = scheduler.Scenario(
        name="ticketed-roll",
        make_world=_Roll,
        agents={"a": caller},
        invariants=(
            scheduler.Invariant(
                "silence", lambda roll: "somebody called", every_step=False),
        ),
    )
    failure = scheduler.run(scenario, scheduler.RandomPolicy(0))
    with pytest.raises(scheduler.ReplayDivergenceError) as caught:
        shrink.shrink(scenario, failure)
    assert str(caught.value) == (
        "step 1 is call_out(name='ticket 0'), but agent 'a' waits to call "
        "call_out(name='ticket 1')")


class _Slate:
    """A world that keeps one number, which is read, raised and put."""

    def __init__(self) -> None:
        self.value = 0

    def read(self) -> int:
        return self.value

    def inc(self) -> None:
        self.value += 1

    def put(self, value: int) -> None:
        self.value = value


class _EachItsOwn:
    """A sampler of the tests' own: each agent is given one value."""

    def __init__(self, **values: str) -> None:
        self._values = values

    def sample(
        self, agent: str, request: object, moment: scheduler.Moment
    ) -> str:
        return self._values[agent]


_INC_OR_PUT = (("inc", 1), ("put", 1))


async def _adds_one(ctx: scheduler.AgentContext) -> None:
    """Reads the number, draws how it adds one, and adds it."""
    seen = await ctx.call("read")
    if await ctx.draw(_INC_OR_PUT) == "put":
        await ctx.call("put", value=seen + 1)
    else:
        await ctx.call("inc")


async def _incs(ctx: scheduler.AgentContext) -> None:
    await ctx.call("inc")


def _slate(
    invariant: scheduler.Invariant, **agents: scheduler.Agent
) -> scheduler.Scenario:
    return scheduler.Scenario(
        name="slate", make_world=_Slate, agents=agents,
        invariants=(invariant,))


def _ends_at(total: int) -> scheduler.Invariant:
    def check(slate: _Slate) -> str | None:
        if slate.value == total:
            return None
        return f"the slate ends at {slate.value}, not {total}"

    return scheduler.Invariant("total", check, every_step=False)


def test_run_that_drew_is_shrunk_with_each_draw_at_the_place_it_was_made():
    scenario = _slate(_ends_at(2), a=_adds_one, b=_adds_one)
    failure = scheduler.run(
        scenario, scheduler.ReplayPolicy(("a", "b", "a", "b")),
        _EachItsOwn(a="inc", b="put"))
    # Both read 0, a raises the number to 1, and b puts the 1 it worked
    # out before. The check is asked at the end, so all 4 steps count:
    # 3 switches.
    assert failure.violation.message == "the slate ends at 1, not 2"
    assert shrink.size(failure) == (3, 2)
    assert [(draw.agent, draw.value) for draw in failure.draws] == [
        ("a", "inc"), ("b", "put")]
    shrunk = shrink.shrink(scenario, failure)
    # A draw is held at its place: its agent, what the agent had seen and
    # done, and what it asked to draw from. Here that is each agent after
    # it read 0.
    # * a put off, b b a a: a reads 1, where the run made no draw.
    # * b put off, a a b b: b reads 1, the same.
    # * a's blocks joined, b a a b: both read 0 and are given their own
    #   draws, though b now draws first. 2 switches, and it is kept.
    # From there both agents put off give the two orders above once more,
    # and joining b's blocks gives nothing new.
    assert shrunk.result.schedule == ("b", "a", "a", "b")
    assert [(draw.agent, draw.value) for draw in shrunk.result.draws] == [
        ("b", "put"), ("a", "inc")]
    assert shrink.size(shrunk.result) == (2, 2)
    assert (shrunk.candidates, shrunk.dropped) == (5, 4)
    assert explore.replay(
        scenario, shrunk.result.steps, shrunk.result.draws) == shrunk.result


def test_run_whose_draws_allow_nothing_smaller_is_kept():
    async def sets(ctx: scheduler.AgentContext) -> None:
        seen = await ctx.call("read")
        if await ctx.draw(((True, 1), (False, 1))):
            await ctx.call("put", value=seen + 10)

    scenario = _slate(_ends_at(11), a=sets, b=_incs)
    failure = scheduler.run(
        scenario, scheduler.ReplayPolicy(("a", "b", "a")),
        _EachItsOwn(a=True))
    # a reads 0 and is to put 10, b raises the number, a puts 10.
    assert failure.violation.message == "the slate ends at 10, not 11"
    # * a put off, b a a: a reads 1, where the run made no draw. The
    #   candidate is dropped, and no draw is made for it.
    # * b put off, a a b: a reads 0 and puts 10, b makes it 11.
    assert shrink.shrink(scenario, failure) == shrink.Shrunk(failure, 2, 1)


def test_candidate_is_dropped_at_a_draw_though_the_run_made_none():
    async def draws_at_nought(ctx: scheduler.AgentContext) -> None:
        if await ctx.call("read") == 0:
            await ctx.draw(_INC_OR_PUT)

    always = scheduler.Invariant(
        "never", lambda slate: "the run ended", every_step=False)
    scenario = _slate(always, a=_incs, b=draws_at_nought)
    failure = explore.replay(scenario, ("a", "b"))
    assert not failure.draws
    # b put off is the run itself. With a put off, b reads 0 and asks for
    # a draw, and the run holds none.
    assert shrink.shrink(scenario, failure) == shrink.Shrunk(failure, 1, 1)


def test_candidate_that_failed_smaller_is_dropped_at_a_later_draw():
    async def draws_what_it_read(ctx: scheduler.AgentContext) -> None:
        await ctx.call("read")
        await ctx.draw(_INC_OR_PUT)

    def stays_at_nought(slate: _Slate) -> str | None:
        return "the slate was raised" if slate.value else None

    scenario = _slate(
        scheduler.Invariant("nought", stays_at_nought, every_step=True),
        a=_incs, b=draws_what_it_read)
    failure = scheduler.run(
        scenario, scheduler.ReplayPolicy(("b", "a")), _EachItsOwn(b="inc"))
    assert shrink.size(failure) == (1, 2)
    # With b put off, a alone breaks the invariant at the first step,
    # which is smaller. But a run is made to its end, and b then reads 1
    # and asks for a draw that the run does not hold: the candidate is
    # dropped, and the smaller failure with it. No draw is made to fill a
    # place, also not one that comes after the violation.
    assert shrink.shrink(scenario, failure) == shrink.Shrunk(failure, 1, 1)


def test_error_under_a_candidate_ends_the_search_and_is_no_drop():
    async def trips(ctx: scheduler.AgentContext) -> None:
        if await ctx.call("read"):
            await ctx.call("erase")
        await ctx.draw(_INC_OR_PUT)

    always = scheduler.Invariant(
        "never", lambda slate: "the run ended", every_step=False)
    scenario = _slate(always, a=_incs, b=trips)
    failure = scheduler.run(
        scenario, scheduler.ReplayPolicy(("b", "a")), _EachItsOwn(b="inc"))
    assert len(failure.draws) == 1
    # With b put off, b reads 1 and calls a tool the slate lacks. Only a
    # place with no draw drops a candidate: whatever else ends one ends
    # the search, as it ends a search of schedules.
    with pytest.raises(scheduler.UnknownToolError, match="has no tool 'erase'"):
        shrink.shrink(scenario, failure)


def test_value_that_no_call_carries_under_a_candidate_ends_the_search():
    async def puts_a_set_at_nought(ctx: scheduler.AgentContext) -> None:
        if await ctx.call("read") == 0:
            await ctx.call("put", value={1})

    always = scheduler.Invariant(
        "never", lambda slate: "the run ended", every_step=False)
    scenario = _slate(always, a=_incs, b=puts_a_set_at_nought)
    failure = explore.replay(scenario, ("a", "b"))
    # With a put off, b reads 0 and hands over a set, which no call
    # carries. That ends the candidate before the slate is asked, and
    # the search with it.
    with pytest.raises(scheduler.UnsupportedValueError, match="of type set"):
        shrink.shrink(scenario, failure)


@pytest.mark.parametrize(
    "error",
    [KeyError, IndexError, TypeError, scheduler.MissingSnapshotError],
    ids=lambda error: error.__name__)
def test_error_of_a_check_under_a_candidate_ends_the_search(error):
    async def adds_one(ctx: scheduler.AgentContext) -> None:
        seen = await ctx.call("read")
        await ctx.call("put", value=seen + 1)

    def loses_one(slate: _Slate) -> str:
        if slate.value == 2:
            raise error("the check knows no slate at 2")
        return "one was lost"

    scenario = _slate(
        scheduler.Invariant("lost", loses_one, every_step=False),
        a=adds_one, b=adds_one)
    failure = explore.replay(scenario, ("a", "b", "a", "b"))
    assert failure.violation.message == "one was lost"
    # Both read 0 and put 1. With a put off, b b a a, the slate ends at 2
    # and the check raises. Only a place with no draw drops a candidate,
    # so that ends the search, whatever kind the error is of.
    with pytest.raises(error, match="the check knows no slate at 2"):
        shrink.shrink(scenario, failure)


@pytest.mark.parametrize("low", [False, None, 0, ""], ids=repr)
def test_draw_that_is_not_true_is_held_like_any_other(low):
    request = ((True, 1), (low, 1))

    async def adds_one(ctx: scheduler.AgentContext) -> None:
        seen = await ctx.call("read")
        if await ctx.draw(request) is True:
            await ctx.call("inc")
        else:
            await ctx.call("put", value=seen + 1)

    scenario = _slate(_ends_at(2), a=adds_one, b=adds_one)
    failure = scheduler.run(
        scenario, scheduler.ReplayPolicy(("a", "b", "a", "b")),
        _EachItsOwn(a=True, b=low))
    shrunk = shrink.shrink(scenario, failure)
    # The run of two agents that each read 0 and draw how they add one,
    # as above, with b's draw a value that is not true. It is given back
    # where it was made, as the value it was.
    assert shrunk.result.schedule == ("b", "a", "a", "b")
    assert [
        (draw.agent, type(draw.value), draw.value)
        for draw in shrunk.result.draws
    ] == [("b", type(low), low), ("a", bool, True)]
    assert (shrunk.candidates, shrunk.dropped) == (5, 4)


def test_what_an_agent_asks_to_draw_from_is_part_of_its_place():
    made = []

    class Counted(_Slate):
        def inc(self) -> None:
            made.append(None)

        def nod(self) -> None:
            return None

    def make_world() -> Counted:
        made.clear()
        return Counted()

    async def asks_by_the_count(ctx: scheduler.AgentContext) -> None:
        await ctx.call("nod")
        # By something no call of its own showed it.
        await ctx.draw((("stay", 1), (f"after {len(made)}", 1)))

    scenario = scheduler.Scenario(
        name="counted", make_world=make_world,
        agents={"a": _incs, "b": asks_by_the_count},
        invariants=(
            scheduler.Invariant(
                "never", lambda slate: "the run ended", every_step=False),
        ))
    failure = scheduler.run(
        scenario, scheduler.ReplayPolicy(("a", "b")),
        _EachItsOwn(b="after 1"))
    # With a put off, b has seen and done the same and asks to draw from
    # something else, which does not hold what the run drew. That is
    # another place, with no draw.
    assert shrink.shrink(scenario, failure) == shrink.Shrunk(failure, 1, 1)


def test_draw_that_the_run_made_after_its_violation_is_held_as_well():
    async def draws_what_it_read(ctx: scheduler.AgentContext) -> None:
        await ctx.call("read")
        await ctx.draw(_INC_OR_PUT)

    async def reads(ctx: scheduler.AgentContext) -> None:
        await ctx.call("read")

    def stays_at_nought(slate: _Slate) -> str | None:
        return "the slate was raised" if slate.value else None

    scenario = _slate(
        scheduler.Invariant("nought", stays_at_nought, every_step=True),
        a=_incs, b=draws_what_it_read, c=reads)
    failure = scheduler.run(
        scenario, scheduler.ReplayPolicy(("c", "a", "b")),
        _EachItsOwn(b="inc"))
    # a breaks the invariant at the second step, and b reads 1 and draws
    # after that.
    assert shrink.size(failure) == (1, 2)
    assert failure.draws[0].step == 3
    shrunk = shrink.shrink(scenario, failure)
    # * a put off, c b a: b reads 0, where the run made no draw. Dropped.
    # * c put off, a b c: a alone breaks the invariant, and b reads 1 and
    #   is given the draw the run made there. Kept.
    # From a b c: a put off is dropped as before, and b put off, a c b,
    # is no smaller.
    assert shrunk.result.schedule == ("a", "b", "c")
    assert shrink.size(shrunk.result) == (0, 1)
    assert (shrunk.candidates, shrunk.dropped) == (4, 2)


def test_run_by_hand_is_shrunk_as_the_run_it_replays_to():
    scenario = _slate(_ends_at(2), a=_adds_one, b=_adds_one)
    failure = scheduler.run(
        scenario, scheduler.ReplayPolicy(("a", "b", "a", "b")),
        _EachItsOwn(a="inc", b="put"))
    first, *rest = failure.steps
    assert first.result == 0
    # A run put together by hand can hold False where the scenario gives
    # 0: the two are equal, so it replays. A place tells them apart, so
    # the draws are held as the replay made them.
    by_hand = dataclasses.replace(
        failure, steps=(dataclasses.replace(first, result=False), *rest))
    assert by_hand == failure
    shrunk = shrink.shrink(scenario, by_hand)
    assert shrunk == shrink.shrink(scenario, failure)
    assert (shrunk.candidates, shrunk.dropped) == (5, 4)
    assert type(shrunk.result.steps[1].result) is int
    # Where no move makes a run smaller, the result is that run as it
    # replayed and not as it was given.
    kept, *others = shrunk.result.steps
    again = shrink.shrink(scenario, dataclasses.replace(
        shrunk.result,
        steps=(dataclasses.replace(kept, result=False), *others)))
    assert again.result == shrunk.result
    assert type(again.result.steps[0].result) is int


def test_run_by_hand_whose_draws_are_written_otherwise_is_shrunk_alike():
    scenario = _slate(_ends_at(2), a=_adds_one, b=_adds_one)
    failure = scheduler.run(
        scenario, scheduler.ReplayPolicy(("a", "b", "a", "b")),
        _EachItsOwn(a="inc", b="put"))
    # A draw put together by hand can hold True where its agent asks
    # with the weight 1: the two requests are equal, so the run replays.
    # What an agent asks to draw from is part of a place, so the draws
    # are held as the replay made them, as the steps are.
    by_hand = dataclasses.replace(failure, draws=tuple(
        dataclasses.replace(draw, request=(("inc", True), ("put", True)))
        for draw in failure.draws))
    assert by_hand == failure
    shrunk = shrink.shrink(scenario, by_hand)
    assert shrunk == shrink.shrink(scenario, failure)
    assert (shrunk.candidates, shrunk.dropped) == (5, 4)
    for draw in shrunk.result.draws:
        assert [type(weight) for _, weight in draw.request] == [int, int]


def test_run_by_hand_is_measured_as_the_run_it_replays_to():
    scenario = _slate(_ends_at(2), a=_adds_one, b=_adds_one)
    failure = scheduler.run(
        scenario, scheduler.ReplayPolicy(("a", "b", "a", "b")),
        _EachItsOwn(a="inc", b="put"))
    assert failure.violation.step == 4
    # A violation put together by hand can be at step 4.0, which is equal
    # to 4 and cuts no schedule. A candidate that fails is held against
    # the size of the run as it replayed.
    by_hand = dataclasses.replace(
        failure, violation=dataclasses.replace(failure.violation, step=4.0))
    assert by_hand == failure
    assert shrink.shrink(scenario, by_hand) == shrink.shrink(
        scenario, failure)


def test_run_by_hand_that_drew_nothing_comes_back_as_it_replayed():
    scenario = oversell.naive()
    failure = explore.replay(scenario, sorted(_SMALLEST)[0])
    first, *rest = failure.steps
    assert first.result == 1
    # No move makes this run smaller and it made no draws. What comes
    # back is its replay all the same, with the 1 that the buyer read.
    by_hand = dataclasses.replace(
        failure, steps=(dataclasses.replace(first, result=True), *rest))
    assert by_hand == failure
    shrunk = shrink.shrink(scenario, by_hand)
    assert shrunk == shrink.Shrunk(failure, 2)
    assert type(shrunk.result.steps[0].result) is int


def test_candidate_of_a_judged_scenario_ends_the_search_at_a_draw():
    async def looks_again_from_nought(ctx: scheduler.AgentContext) -> None:
        seen = await ctx.call("read")
        if seen == 0 and await ctx.call("read") != seen:
            await ctx.draw(_INC_OR_PUT)

    plain = scheduler.Scenario(
        name="slate", make_world=_Slate,
        agents={"a": _incs, "b": looks_again_from_nought},
        invariants=(
            scheduler.Invariant(
                "never", lambda slate: "the run ended", every_step=False),
        ),
        snapshot=lambda slate: slate.value)
    # a raises the number and b reads 1 and stops. With a put off, b
    # reads 0, a raises the number, and b reads 1 and asks for a draw:
    # the candidate is dropped.
    failure = explore.replay(plain, ("a", "b"))
    assert shrink.shrink(plain, failure) == shrink.Shrunk(failure, 1, 1)
    # One after another b never draws, so the oracle takes the scenario.
    # A run of the scenario it gives ends where an agent asks for a draw,
    # before any sampler is asked, and that ends the search.
    judged = oracle.judged(plain)
    with pytest.raises(
            scheduler.UnsupportedAwaitError,
            match="awaited a draw, and a run that drew is not judged yet"):
        shrink.shrink(judged, explore.replay(judged, ("a", "b")))


def test_places_of_a_run_that_drew_nothing_are_not_read(monkeypatch):
    scenario = oversell.naive()
    failure = explore.explore(scenario, range(20)).result
    expected = shrink.shrink(scenario, failure)

    def places(run: scheduler.RunResult) -> list:
        raise AssertionError("the places of a run with no draws were read")

    # Reading them takes the key of every value of the run, which a run
    # that made no draws has no use for.
    monkeypatch.setattr(configuration, "places", places)
    assert shrink.shrink(scenario, failure) == expected


def test_draw_that_a_run_made_before_its_first_call_is_held_as_well():
    async def caller(ctx: scheduler.AgentContext) -> None:
        await ctx.draw((("go", 1),))
        await ctx.call("call_out", name=ctx.name)

    scenario = scheduler.Scenario(
        name="drawn-roll",
        make_world=_Roll,
        agents={"a": caller, "b": caller},
        invariants=(
            scheduler.Invariant(
                "silence", lambda roll: "somebody called", every_step=False),
        ),
    )
    failure = scheduler.run(
        scenario, scheduler.RandomPolicy(0), scheduler.SeededSampler(0))
    assert failure.violation is not None and len(failure.draws) == 2
    # Both agents draw before any call, each at the place of an agent
    # that has seen and done nothing. The one other order is given the
    # same two draws and is no smaller: both must call out.
    assert shrink.shrink(scenario, failure) == shrink.Shrunk(failure, 1, 0)
