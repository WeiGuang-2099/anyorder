"""Judges a run by the serial orders of its agents.

A serial order runs the agents one after another: each makes all its calls
before the next makes one. A run fails when it leaves its world in a state
that no serial order leaves: then no way of taking turns explains what the
agents did together. An invariant needs a rule about one world. This oracle
needs none, and it sees a lost update that breaks no invariant.

What a run leaves is what the scenario's snapshot gives of its world once
every agent has finished, and only that is compared. What an agent read or was
told is not, so an agent's conclusion counts only where a tool call wrote
it to the world. A failure that the serial orders share is not seen either:
the invariants are the oracle for that.

A run does not hold its world, so judge runs the schedule again to look
at it. The scheduler is used as it is.

judged gives the verdict another way: as one more invariant of the
scenario, asked of the world of the run itself once every agent has
finished. A failure that only the oracle sees is then a violation like
any other, with the state the run left in its message.

held_to asks another question of a scenario whose agents draw, which
judged does not take: whether a run leaves a state that some serial order
of the scenario's control leaves. The control does not draw.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import types
from collections.abc import Callable, Generator, Hashable, Mapping, Sequence
from typing import Any

from anyorder import explore
from anyorder import scheduler
from anyorder import values

Snapshot = Callable[[Any], Hashable]
Order = tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class SerialOutcomes:
    """What the serial orders of a scenario's agents leave.

    Attributes:
        scenario: Whose agents were run one after another. A run is judged
            with its snapshot.
        orders: The serial orders by their outcome, which is the state of
            the world once every agent has finished.
    """

    scenario: scheduler.Scenario
    orders: Mapping[Hashable, tuple[Order, ...]]


@dataclasses.dataclass(frozen=True)
class Verdict:
    """What the oracle says of one run.

    Attributes:
        outcome: The state the run left its world in.
        orders: The serial orders that end in that state. The run failed
            if there is none.
    """

    outcome: Hashable
    orders: tuple[Order, ...]

    @property
    def failed(self) -> bool:
        """True if no serial order ends as the run ended."""
        return not self.orders


def serial_outcomes(scenario: scheduler.Scenario) -> SerialOutcomes:
    """Runs every serial order of a scenario's agents.

    Each order is run twice, and the two runs must give the same trace and
    end in the same state: every run is judged against these outcomes.

    Nothing bounds the work. That is 2 * n! runs for n agents, and every
    agent must finish in every order: an agent that waits for a later one
    by trying again never does.

    The orders are run with no sampler, so a scenario whose agents draw
    has no serial outcomes yet: they would have to be those under the
    draws of the run that is judged.

    Args:
        scenario: Whose agents to run. Its snapshot gives the state of a
            world, and so decides what counts as ending the same.

    Returns:
        The serial orders, in name order, by the outcome they end in.

    Raises:
        ReplayDivergenceError: A serial order did not give the same trace
            and the same outcome twice. Either the scenario is not
            deterministic, or the snapshot gives values that are not equal
            for worlds in the same state.
        MissingSnapshotError: The scenario has no snapshot. Nothing has
            run.
        TypeError: The snapshot gave a value that cannot be hashed.
        UnsupportedAwaitError: An agent drew.
    """
    _expect_snapshot(scenario)
    orders: dict[Hashable, list[Order]] = {}
    for order in itertools.permutations(sorted(scenario.agents)):
        run, outcome = _observe(
            scenario,
            functools.partial(scheduler.run, policy=_SerialPolicy(order)))
        again = _replayed(scenario, run)
        if again != outcome:
            raise scheduler.ReplayDivergenceError(
                f"the serial order {' '.join(order)!r} of {scenario.name!r} "
                f"ended in another state when it was run again: {outcome!r}, "
                f"then {again!r}")
        orders.setdefault(outcome, []).append(order)
    return SerialOutcomes(
        scenario,
        {outcome: tuple(found) for outcome, found in orders.items()})


def judge(serial: SerialOutcomes, result: scheduler.RunResult) -> Verdict:
    """Says which serial orders end as a run ended.

    The run is replayed from its schedule to look at its world, and the
    replay must give the same trace. A run that ends as no serial order
    ends is replayed once more before it is reported, and must give the
    same trace and end in the same state again: a trace does not hold what
    the verdict rests on.

    Args:
        serial: The serial outcomes of the scenario the run is a run of.
        result: The run to judge. Whether it broke an invariant plays no
            part.

    Returns:
        The run's outcome and the serial orders that end in it.

    Raises:
        ValueError: The run made draws. A run that drew is not judged yet:
            the serial orders would have to be run under its draws, and
            nothing gives those to an order that asks for other draws.
            Nothing has run.
        ReplayDivergenceError: The run did not replay to the same trace, or
            it failed and ended in another state when it was run again.
            Either the run is not one of this scenario, or the scenario is
            not deterministic.
        TypeError: The snapshot gave a value that cannot be hashed.
    """
    if result.draws:
        raise ValueError(
            "the run made draws, and a run that drew is not judged yet")
    scenario = serial.scenario
    outcome = _replayed(scenario, result)
    orders = serial.orders.get(outcome, ())
    if not orders:
        again = _replayed(scenario, result)
        if again != outcome:
            raise scheduler.ReplayDivergenceError(
                f"the schedule {' '.join(result.schedule)!r} of "
                f"{scenario.name!r} ended as no serial order ends, and "
                f"ended in another state when it was run again: {outcome!r}, "
                f"then {again!r}")
    return Verdict(outcome, orders)


def judged(scenario: scheduler.Scenario) -> scheduler.Scenario:
    """Returns a scenario whose runs fail where the oracle says they do.

    It is the scenario with one more invariant, asked at the end and
    after its own: the state the run left is the outcome of some serial
    order. So a failure that only the oracle sees is a broken invariant
    like any other. A search finds it, its violation says what the run
    left, the shrinker shrinks it, a trace file holds it and the solver
    counts it.

    A run that breaks an invariant of the scenario itself is reported for
    that one: a run keeps its first violation.

    The shrinker holds a failure to the invariant it broke and not to
    the state it left, so a shrunk run can leave another state that no
    serial order leaves. Its violation says which.

    A trace file of a run of the scenario returned here replays on that
    scenario, and not on the one it was made from, which has no such
    check.

    The serial orders are run here, once, as serial_outcomes runs them.

    For a scenario whose agents do not draw. A check sees the world and
    not the draws of a run, so the agents of the scenario returned here
    are the given ones behind a watch: each makes the calls it made, and
    a run ends where one of them asks for a draw. An agent that draws in
    a serial order is met here, by the scheduler, and one that draws
    only under another schedule when a run comes to that draw.

    Args:
        scenario: What to judge. Its snapshot gives the state of a world.

    Raises:
        ReplayDivergenceError: A serial order did not give the same trace
            and the same outcome twice.
        MissingSnapshotError: The scenario has no snapshot. Nothing has
            run.
        TypeError: The snapshot gave a value that cannot be hashed.
        UnsupportedAwaitError: An agent drew in a serial order.
    """
    serial = serial_outcomes(scenario)

    def check(world: Any) -> str | None:
        state = scheduler.state_of(scenario, world)
        if state in serial.orders:
            return None
        return (
            f"the run left {values.shown(state)}, which no serial order "
            "leaves")

    return dataclasses.replace(
        scenario,
        agents={
            name: _ending_at_a_draw(scenario.name, name, agent)
            for name, agent in scenario.agents.items()},
        invariants=(
            *scenario.invariants,
            scheduler.Invariant("serial-outcome", check, every_step=False)))


def held_to(
    scenario: scheduler.Scenario, control: scheduler.Scenario
) -> scheduler.Scenario:
    """Returns a scenario whose runs must end as its control can end.

    It is the scenario with one more invariant, asked at the end and
    after its own: the state the run left is the outcome of some serial
    order of the control. The agents are the scenario's own and may
    draw, which judged does not take: the serial orders that are run
    here are the control's, and a control does not draw.

    So an agent that gives up after a refusal, and breaks no invariant
    by it, fails where that leaves a state the control never leaves.

    This is not the oracle's own test, which goes by the serial orders
    of the scenario's own agents. Agents that leave another state than
    their control when they run one after another fail this check in a
    serial order, and such a failure is not one of a schedule. They can
    also pass it under a schedule that happens to leave a state of the
    control. The failures are those of a schedule where every serial
    order of the scenario passes the check, whatever is drawn, which
    solve.serial says.

    The states are compared as the two snapshots give them, so the
    control must differ from the scenario in its agents only. That is
    not checked here.

    A run that breaks an invariant of the scenario itself is reported
    for that one, and a trace file of a run of the scenario returned
    here replays on that scenario, as with judged. As there, a shrunk
    run can leave another state that fails the check than the run it
    came from. A scenario that is held twice has two checks of one
    name. Their messages name the control, so they tell the two apart
    where the controls have different names.

    Args:
        scenario: What to check. Its snapshot gives the state of a world.
        control: Whose serial orders say which states pass. They are run
            here, once, as serial_outcomes runs them.

    Raises:
        ReplayDivergenceError: A serial order of the control did not give
            the same trace and the same outcome twice.
        MissingSnapshotError: The scenario or the control has no
            snapshot. Nothing has run.
        TypeError: The snapshot of the control gave a value that cannot
            be hashed. The snapshot of the scenario is not asked here.
            The check asks it at the end of a run that broke nothing
            before, and such a value of it ends that run. Whatever looks
            runs up by the state asks it sooner.
        UnsupportedAwaitError: An agent of the control drew in a serial
            order.
    """
    _expect_snapshot(scenario)
    serial = serial_outcomes(control)

    def check(world: Any) -> str | None:
        state = scheduler.state_of(scenario, world)
        if state in serial.orders:
            return None
        return (
            f"the run left {values.shown(state)}, which no serial order "
            f"of {control.name!r} leaves")

    return dataclasses.replace(
        scenario,
        invariants=(
            *scenario.invariants,
            scheduler.Invariant("control-outcome", check, every_step=False)))


def _expect_snapshot(scenario: scheduler.Scenario) -> None:
    if scenario.snapshot is None:
        raise scheduler.MissingSnapshotError(
            f"the scenario {scenario.name!r} has no snapshot, so its runs "
            "leave no outcome to compare")


def _ending_at_a_draw(
    scenario: str, name: str, agent: scheduler.Agent
) -> scheduler.Agent:
    """Returns an agent that acts as another does and may not draw.

    The watch asks what the agent awaits as the scheduler asks it: first
    whether it is a call, then whether it is a draw, each once. A call
    is handed on to the scheduler as a call of the watch's own making,
    with the tool and the arguments the agent gave, each read once and
    the arguments only where the scheduler would read them, and what
    the scheduler answers is handed back. A draw is not handed on, whether
    the agent asked for it through its context or made it by hand, and
    the sampler is not asked. Anything else is refused here in the
    scheduler's words. So nothing of the agent's own reaches the
    scheduler to be asked a second time and to answer otherwise.

    Args:
        scenario: The name of the scenario, for the refusal.
        name: The agent's name in it.
        agent: The agent to watch.

    Returns:
        The watched agent. Where the given one awaits a draw, it ends the
        run with UnsupportedAwaitError.
    """
    @types.coroutine
    def watched(ctx: scheduler.AgentContext) -> Generator[Any, Any, None]:
        acting = agent(ctx)
        answer = None
        try:
            while True:
                try:
                    awaited = acting.send(answer)
                except StopIteration:
                    return
                if isinstance(awaited, scheduler.Effect):
                    # Read as the scheduler reads a call: the tool, and
                    # the arguments only of a tool it will not refuse.
                    tool = awaited.tool
                    answer = yield scheduler.Effect(
                        tool, awaited.args if type(tool) is str else {})
                elif isinstance(awaited, scheduler.Draw):
                    raise scheduler.UnsupportedAwaitError(
                        f"agent {name!r} of {scenario!r} awaited a draw, "
                        "and a run that drew is not judged yet")
                else:
                    raise scheduler.UnsupportedAwaitError(
                        f"agent {name!r} awaited "
                        f"{values.name_of(type(awaited))}; an agent may "
                        "only await AgentContext.call and AgentContext.draw")
        finally:
            try:
                acting.close()
            except Exception:
                # As the scheduler closes an agent: an agent can fail to
                # close, and what is on its way out came first.
                pass

    return watched


class _SerialPolicy:
    """Runs the agents one after another, in a given order."""

    def __init__(self, order: Sequence[str]) -> None:
        self._order = order

    def choose(self, moment: scheduler.Moment) -> str:
        waiting = moment.waiting
        # The first that is waiting: those before it have finished.
        return next(name for name in self._order if name in waiting)


def _observe(
    scenario: scheduler.Scenario,
    run: Callable[[scheduler.Scenario], scheduler.RunResult],
) -> tuple[scheduler.RunResult, Hashable]:
    """Makes one run and returns it with the state its world ends in.

    Args:
        scenario: What to run. Its snapshot gives the state of a world.
        run: Makes the run, given a copy of the scenario that keeps the
            world it builds.
    """
    worlds: list[Any] = []

    def make_world() -> Any:
        world = scenario.make_world()
        worlds.append(world)
        return world

    result = run(dataclasses.replace(scenario, make_world=make_world))
    # One world: the scheduler builds it once for a run.
    (world,) = worlds
    return result, scheduler.state_of(scenario, world)


def _replayed(
    scenario: scheduler.Scenario, result: scheduler.RunResult
) -> Hashable:
    """Replays a run and returns the state its world ends in.

    Raises:
        ReplayDivergenceError: The replay left the run's schedule or gave
            another trace.
    """
    def replay(watched: scheduler.Scenario) -> scheduler.RunResult:
        replayed = explore.replay(watched, result.steps)
        # Here, before the snapshot is asked: the world of another run
        # may be one the snapshot was not written for.
        if replayed != result:
            raise scheduler.ReplayDivergenceError(
                f"the schedule {' '.join(result.schedule)!r} of "
                f"{scenario.name!r} replayed to a different trace")
        return replayed

    _, outcome = _observe(scenario, replay)
    return outcome
