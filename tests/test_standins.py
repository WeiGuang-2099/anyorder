"""Checks the stand-ins: scripted agents that draw what they do next.

A count of the tests' own comes first, over every schedule and every
outcome of every draw. The stand-ins of the lost update follow: with two
editors each value is worked out by hand, and with three it is held
against that count. Then a seeded search, a trace file written by hand
and weights that no draw takes. The stand-ins of the oversell and of the
write skew come after them, in the same order. Editors of the tests' own
that draw before their first call follow, then the editors that may
stop after a refusal: they break no invariant and are held to their
control, as is the oversell of two units. Shrinking follows, held
against every schedule that the draws of a failure allow, and what each
stand-in leaves in its serial orders comes last.
"""

import collections
import dataclasses
import fractions
import itertools
from typing import Any

import pytest

from anyorder import configuration
from anyorder import explore
from anyorder import oracle
from anyorder import scheduler
from anyorder import shrink
from anyorder import solve
from anyorder import tracefile
from anyorder import values
from anyorder.scenarios import lost_update
from anyorder.scenarios import oversell
from anyorder.scenarios import write_skew

Fraction = fractions.Fraction

# The weights of the right way and of the wrong one: the right way is
# drawn one time in two, nine times in ten, and one time in four.
_EVEN = (1, 1)
_MOSTLY = (9, 1)
_SELDOM = (1, 3)
_WEIGHTS = [_EVEN, _MOSTLY, _SELDOM]
_WEIGHT_IDS = ["one-in-two", "nine-in-ten", "one-in-four"]

_E1, _E2 = "editor-1", "editor-2"
_B1, _B2 = "buyer-1", "buyer-2"
_D1, _D2 = "doctor-1", "doctor-2"
# A failure of two editors that choose their write, as a trace file holds
# it: line 1 opens it, each editor reads the empty document and draws
# right after, editor-1 writes with the compare-and-set, and editor-2
# stores its own line with the naive write. Line 8 holds the violation,
# seen at the fourth call.
_CHOICE = (
    '{"$tuple": [{"$tuple": ["write_if", 1]}, {"$tuple": ["write", 1]}]}')
_CHOSEN_LINES = (
    '{"kind": "anyorder-trace", "version": 2, '
    '"scenario": "lost-update-choosing"}',
    '{"kind": "step", "agent": "editor-1", "tool": "read", "args": {}, '
    '"result": {"$tuple": [0, {"$tuple": []}]}}',
    '{"kind": "draw", "agent": "editor-1", "request": ' + _CHOICE + ', '
    '"value": "write_if"}',
    '{"kind": "step", "agent": "editor-2", "tool": "read", "args": {}, '
    '"result": {"$tuple": [0, {"$tuple": []}]}}',
    '{"kind": "draw", "agent": "editor-2", "request": ' + _CHOICE + ', '
    '"value": "write"}',
    '{"kind": "step", "agent": "editor-1", "tool": "write_if", '
    '"args": {"version": 0, "lines": {"$tuple": ["editor-1"]}}, '
    '"result": true}',
    '{"kind": "step", "agent": "editor-2", "tool": "write", '
    '"args": {"lines": {"$tuple": ["editor-2"]}}, "result": null}',
    '{"kind": "end", "violation": {"invariant": "no-line-lost", '
    '"message": "the document held editor-1 and now holds only editor-2", '
    '"step": 4}}',
)


class _StepLimitError(scheduler.SchedulerError):
    """A run made more calls than its test allows."""


class _Limited:
    """A world that refuses the call after the last one it allows.

    A stand-in reads again after a refused write, as a control does, and
    one that handled a refusal wrongly might never end. The scheduler
    passes its own errors on and gives them to no agent, so such a run
    fails its test where it would hang it.
    """

    def __init__(self, world: Any, calls: int) -> None:
        self._world = world
        self._left = calls

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._world, name)
        if not callable(value):
            return value

        def tool(**args: Any) -> Any:
            if not self._left:
                raise _StepLimitError(f"no call is left for {name!r}")
            self._left -= 1
            return value(**args)

        return tool


def _limited(scenario: scheduler.Scenario, calls: int) -> scheduler.Scenario:
    """The scenario with a world that allows this many calls in a run."""
    return dataclasses.replace(
        scenario, make_world=lambda: _Limited(scenario.make_world(), calls))


class _FirstWays:
    """A policy and a sampler in one, for the count below.

    It follows a script of decisions, each the name of an agent or the
    outcome of a draw. Past the script it takes the first way at every
    fork and keeps the ways the fork had, each with its weight: the
    agents that waited count one each.
    """

    def __init__(self, script: tuple[Any, ...]) -> None:
        self._script = list(script)
        self.forks: list[tuple[bool, list[tuple[Any, int]]]] = []

    def choose(self, moment: scheduler.Moment) -> str:
        return self._take(True, [(name, 1) for name in moment.waiting])

    def sample(self, agent: str, request: Any, moment: scheduler.Moment) -> Any:
        return self._take(False, list(request))

    def _take(self, chosen: bool, ways: list[tuple[Any, int]]) -> Any:
        if self._script:
            return self._script.pop(0)
        self.forks.append((chosen, ways))
        return ways[0][0]


def _counted(
    scenario: scheduler.Scenario, script: tuple[Any, ...] = ()
) -> tuple[Fraction, Fraction, int]:
    """Counts the runs of a scenario that follow a script, one by one.

    One run is made for each run there is, with nothing of the solver.
    A run that took the first way at each fork past the script is worth
    1 if it broke an invariant and 0 otherwise. Going back along it,
    each fork is worth what its ways are worth: at a draw their mean by
    weight, at a choice their mean under uniform scheduling and their
    largest under the best scheduler that sees what has happened.

    Returns:
        The uniform value, the adaptive value, and the number of
        choices and draws of the longest run.
    """
    walk = _FirstWays(script)
    run = scheduler.run(scenario, walk, walk)
    uniform = adaptive = Fraction(run.violation is not None)
    longest = len(script) + len(walk.forks)
    firsts = [ways[0][0] for _, ways in walk.forks]
    for at in reversed(range(len(walk.forks))):
        chosen, ways = walk.forks[at]
        start = (*script, *firsts[:at])
        uniforms, adaptives = [uniform], [adaptive]
        for way, _ in ways[1:]:
            one, best, deep = _counted(scenario, (*start, way))
            uniforms.append(one)
            adaptives.append(best)
            longest = max(longest, deep)
        weights = [weight for _, weight in ways]
        uniform = _mean(uniforms, weights)
        adaptive = max(adaptives) if chosen else _mean(adaptives, weights)
    return uniform, adaptive, longest


def _mean(worths: list[Fraction], weights: list[int]) -> Fraction:
    return sum(
        worth * weight for worth, weight in zip(worths, weights)
    ) / sum(weights)


def _serial_values(scenario: scheduler.Scenario) -> set[Fraction]:
    return {
        solve.serial(scenario, order)
        for order in itertools.permutations(scenario.agents)}


def test_count_of_the_tests_gives_the_values_of_two_naive_editors():
    # No draw: the first to read is X. With 1/2 X writes before the other
    # reads and nothing is lost, and with 1/2 both have read the empty
    # document and the second write loses a line. A scheduler that lets
    # both read first loses one every time. A run is 4 calls.
    assert _counted(lost_update.naive()) == (Fraction(1, 2), 1, 4)


@pytest.mark.parametrize(
    "weights,uniform,adaptive,round_robin",
    [
        (_EVEN, Fraction(1, 4), Fraction(3, 4), Fraction(1, 2)),
        (_MOSTLY, Fraction(1, 20), Fraction(19, 100), Fraction(1, 10)),
        (_SELDOM, Fraction(3, 8), Fraction(15, 16), Fraction(3, 4)),
    ],
    ids=_WEIGHT_IDS)
def test_two_editors_that_choose_their_write_lose_a_line_as_worked_out(
    weights, uniform, adaptive, round_robin
):
    scenario = lost_update.choosing(2, *weights)
    # An editor draws its write right after each read: the compare-and-
    # set with a chance of p, the naive write with q = 1 - p. A line is
    # lost only when both have read the empty document and the second of
    # them to write does so with the naive write: a second
    # compare-and-set is refused, and that editor then reads the line of
    # the first.
    # * Uniform. X reads first, and its write waits beside the other's
    #   read. With 1/2 the write comes first, and the other reads X's
    #   line. With 1/2 both have read the empty document, and the second
    #   to write drew the naive write with q. So q / 2.
    # * Adaptive. The scheduler lets both read. It has seen both draws
    #   then, and unless both are the compare-and-set it lets a naive
    #   one write last. So 1 - p * p.
    # * Clairvoyant. The same two draws decide, each at the place where
    #   an editor has read the empty document, so the scheduler that
    #   knows the table does no better: 1 - p * p.
    # * Round robin. Both read, editor-1 writes, and editor-2 writes
    #   second: q.
    assert solve.uniform(scenario) == uniform
    assert solve.adaptive(scenario).value == adaptive
    assert solve.clairvoyant(scenario) == adaptive
    assert solve.round_robin(scenario) == round_robin
    # One after another, each editor reads what the one before it wrote.
    assert _serial_values(scenario) == {0}
    # Both read and draw, one writes, the other is refused, reads, draws
    # and writes: 6 calls and 3 draws.
    assert _counted(scenario) == (uniform, adaptive, 9)


@pytest.mark.parametrize(
    "build", [lost_update.overwriting, lost_update.guessing],
    ids=["overwriting", "guessing"])
@pytest.mark.parametrize(
    "weights,uniform,adaptive,clairvoyant",
    [
        (_EVEN, Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)),
        (_MOSTLY, Fraction(1, 20), Fraction(1, 10), Fraction(19, 100)),
        (_SELDOM, Fraction(3, 8), Fraction(3, 4), Fraction(15, 16)),
    ],
    ids=_WEIGHT_IDS)
def test_two_editors_that_draw_after_a_refusal_lose_a_line_as_worked_out(
    build, weights, uniform, adaptive, clairvoyant
):
    scenario = build(2, *weights)
    # These editors write with the compare-and-set and draw only after a
    # refusal: with a chance of p they read again, and with q = 1 - p
    # they store what they read before, by the naive write or by asking
    # at the next version, which is the document's after one write. Both
    # lose the line of the editor that wrote first.
    # * Uniform. X reads first. With 1/2 it writes before the other
    #   reads, and nobody is refused. With 1/2 both have read the empty
    #   document, the second to write is refused and draws: q / 2.
    # * Adaptive. One editor is refused at most, and it draws after the
    #   scheduler has let the other write. So q, where the editors that
    #   choose their write have 1 - p * p: there the draws came first.
    # * Clairvoyant. Each editor has one place where it draws, after its
    #   first write was refused. The scheduler that knows the table has
    #   the editor refused whose draw there is the wrong one: 1 - p * p.
    # * Round robin. Both read, editor-1 writes, editor-2 is refused: q.
    assert solve.uniform(scenario) == uniform
    assert solve.adaptive(scenario).value == adaptive
    assert solve.clairvoyant(scenario) == clairvoyant
    assert solve.round_robin(scenario) == adaptive
    assert _serial_values(scenario) == {0}
    # Both read, one writes, the other is refused, draws, reads and
    # writes: 6 calls and a draw.
    assert _counted(scenario) == (uniform, adaptive, 7)


@pytest.mark.parametrize(
    "build", [
        lost_update.choosing, lost_update.overwriting, lost_update.guessing],
    ids=["choosing", "overwriting", "guessing"])
@pytest.mark.parametrize("weights", _WEIGHTS, ids=_WEIGHT_IDS)
def test_values_of_two_editors_are_the_same_with_no_run_looked_up(
    build, weights
):
    scenario = build(2, *weights)
    for value in (solve.uniform, solve.clairvoyant):
        assert value(scenario, lookup=False) == value(scenario)
    assert solve.adaptive(scenario, lookup=False) == solve.adaptive(scenario)


@pytest.mark.parametrize(
    "build,weights,uniform,adaptive,longest",
    [
        (lost_update.choosing, _EVEN,
         Fraction(151, 288), Fraction(31, 32), 18),
        (lost_update.choosing, _MOSTLY,
         Fraction(1501, 12000), Fraction(40951, 100000), 18),
        (lost_update.overwriting, _EVEN,
         Fraction(151, 288), Fraction(7, 8), 15),
        (lost_update.overwriting, _MOSTLY,
         Fraction(1501, 12000), Fraction(271, 1000), 15),
        (lost_update.guessing, _EVEN,
         Fraction(65, 144), Fraction(7, 8), 15),
        (lost_update.guessing, _MOSTLY,
         Fraction(563, 6000), Fraction(271, 1000), 15),
    ])
def test_values_of_three_editors_are_those_of_the_tests_own_count(
    build, weights, uniform, adaptive, longest
):
    scenario = build(3, *weights)
    # The uniform value of three has no short derivation, so it is held
    # against the count of every run. The adaptive values have a shape:
    # the scheduler lets all three read first and gets as many draws as
    # it can before a wrong one. Editors that draw after a refusal give
    # it 3: two are refused after the first write, and one once more
    # after the second. Editors that draw after each read give it 5:
    # three after the first reads, and two after the first write, where
    # the two that were refused read again. 7/8 and 271/1000 are
    # 1 - p ** 3, and 31/32 and 40951/100000 are 1 - p ** 5.
    assert solve.uniform(scenario) == uniform
    assert solve.adaptive(scenario).value == adaptive
    assert _counted(scenario) == (uniform, adaptive, longest)
    assert _serial_values(scenario) == {0}


@pytest.mark.parametrize(
    "build,longest",
    [(lost_update.choosing, 9), (lost_update.overwriting, 7),
     (lost_update.guessing, 7)],
    ids=["choosing", "overwriting", "guessing"])
def test_solver_follows_two_editors_to_the_end_of_their_longest_run(
    build, longest
):
    scenario = build()
    # With no run looked up every run is made, so the limit that is one
    # short of the longest run refuses.
    solve.uniform(scenario, limit=longest, lookup=False)
    with pytest.raises(solve.TooLongError):
        solve.uniform(scenario, limit=longest - 1, lookup=False)


def test_seeded_search_finds_a_lost_line_about_as_often_as_the_value_says():
    # A run of two editors that choose makes 6 calls at most, as a run
    # of the control does: the naive write goes through at once.
    scenario = _limited(lost_update.choosing(), 6)
    failed = [
        seed for seed in range(400)
        if explore.explore(scenario, [seed]) is not None]
    # The uniform value is 1/4, so 100 of 400 seeds are expected, give or
    # take 9.
    assert len(failed) == 104
    assert failed[:3] == [4, 6, 7]
    control = _limited(lost_update.cas(), 6)
    assert explore.explore(control, range(400)) is None


def test_failure_of_two_editors_that_choose_is_the_file_written_by_hand():
    # The file holds the name of the scenario, each draw where it was
    # made, what it was drawn from and what came out. A change to an
    # outcome, to a weight or to their order makes a file saved before it
    # replay to another trace, and a file of another name is refused.
    scenario = lost_update.choosing()
    failure = explore.explore(_limited(scenario, 6), range(400))
    assert failure.seed == 4
    run = failure.result
    assert run.schedule == (_E1, _E2, _E1, _E2)
    text = "".join(f"{line}\n" for line in _CHOSEN_LINES)
    assert tracefile.dumps(scenario, run) == text
    assert tracefile.replay(scenario, tracefile.loads(text)) == run
    assert explore.replay(scenario, run.steps, run.draws) == run


@pytest.mark.parametrize(
    "build,name,way,last_call",
    [
        (lost_update.overwriting, "lost-update-overwriting", "write",
         scheduler.Step(_E2, "write", {"lines": (_E2,)}, None)),
        (lost_update.guessing, "lost-update-guessing", "next",
         scheduler.Step(
             _E2, "write_if", {"version": 1, "lines": (_E2,)}, True)),
    ],
    ids=["overwriting", "guessing"])
def test_best_scheduler_has_one_editor_refused_and_then_draw(
    build, name, way, last_call
):
    scenario = build()
    assert scenario.name == name
    run = solve.adaptive(scenario).failure
    # Both read, editor-1 writes, editor-2 is refused, draws the wrong
    # way and stores its own line alone.
    assert run.schedule == (_E1, _E2, _E1, _E2, _E2)
    (draw,) = run.draws
    assert (draw.agent, draw.value, draw.step) == (_E2, way, 4)
    assert draw.request == (("read", 1), (way, 1))
    assert run.steps[3].result is False
    assert run.steps[4] == last_call
    assert run.violation.invariant == "no-line-lost"
    assert run.violation.step == 5
    text = tracefile.dumps(scenario, run)
    assert tracefile.replay(scenario, tracefile.loads(text)) == run


class _RaisesOnce(lost_update.Document):
    """A document whose first compare-and-set raises and stores nothing."""

    def __init__(self) -> None:
        super().__init__()
        self.raised = False

    def write_if(self, version: int, lines: Any) -> bool:
        if not self.raised:
            self.raised = True
            raise RuntimeError("try again")
        return super().write_if(version, lines)


class _Told:
    """A sampler of the tests' own: the draws it was told, in order."""

    def __init__(self, *draws: Any) -> None:
        self._draws = list(draws)

    def sample(self, agent: str, request: Any, moment: scheduler.Moment) -> Any:
        return self._draws.pop(0)


@pytest.mark.parametrize(
    "build,told",
    [
        (lost_update.choosing, ("write_if", "write_if")),
        (lost_update.overwriting, ()),
        (lost_update.guessing, ()),
    ],
    ids=["choosing", "overwriting", "guessing"])
def test_error_of_the_compare_and_set_is_no_write_and_no_refusal(
    build, told
):
    scenario = _limited(
        dataclasses.replace(build(editors=1), make_world=_RaisesOnce), 4)
    run = scheduler.run(
        scenario, scheduler.ReplayPolicy((_E1,) * 4), _Told(*told))
    # Only True is a write that went through, and a tool that raised
    # gives its editor a value that is true as well: the editor reads
    # again, as the control does. Only False is a refusal: an editor that
    # draws after a refusal draws nothing here, and the sampler has no
    # draw to give it.
    assert [step.tool for step in run.steps] == [
        "read", "write_if", "read", "write_if"]
    assert isinstance(run.steps[1].result, scheduler.Raised)
    assert run.steps[3].result is True
    assert [draw.value for draw in run.draws] == list(told)
    assert run.violation is None


def _erring_beside_another(
    scenario: scheduler.Scenario, *told: str
) -> scheduler.RunResult:
    """Runs two editors where the first write of editor-1 raises.

    editor-2 reads and writes between that error and the next read of
    editor-1, which then asks once more.
    """
    return scheduler.run(
        _limited(dataclasses.replace(scenario, make_world=_RaisesOnce), 6),
        scheduler.ReplayPolicy((_E1, _E1, _E2, _E2, _E1, _E1)),
        _Told(*told))


@pytest.mark.parametrize(
    "build,told",
    [
        (lost_update.choosing, ("write_if",) * 3),
        (lost_update.overwriting, ()),
        (lost_update.guessing, ()),
    ],
    ids=["choosing", "overwriting", "guessing"])
def test_editor_goes_on_after_an_error_with_what_it_reads_again(build, told):
    run = _erring_beside_another(build(), *told)
    # With one editor alone the second read gives what the first gave.
    # Here the document has moved on in between, and the editor asks at
    # the version it now read, with the lines it now read and its own:
    # nothing that it read before the error is used. An editor that draws
    # after a refusal draws nothing, and the one that chooses draws after
    # each of the three reads.
    assert isinstance(run.steps[1].result, scheduler.Raised)
    assert run.steps[4].result == (1, (_E2,))
    assert run.steps[5] == scheduler.Step(
        _E1, "write_if", {"version": 1, "lines": (_E2, _E1)}, True)
    assert [draw.agent for draw in run.draws] == [_E1, _E2, _E1][:len(told)]
    assert run.violation is None


def _answers_once(answer: Any) -> type[lost_update.Document]:
    """Gives a document whose first compare-and-set gives this answer.

    That call stores nothing.
    """

    class AnswersOnce(lost_update.Document):
        def __init__(self) -> None:
            super().__init__()
            self.answered = False

        def write_if(self, version: int, lines: Any) -> Any:
            if not self.answered:
                self.answered = True
                return answer
            return super().write_if(version, lines)

    return AnswersOnce


@pytest.mark.parametrize("answer", [None, 0], ids=repr)
@pytest.mark.parametrize(
    "build", [lost_update.overwriting, lost_update.guessing],
    ids=["overwriting", "guessing"])
def test_answer_that_is_not_false_is_no_refusal(build, answer):
    scenario = _limited(
        dataclasses.replace(
            build(editors=1), make_world=_answers_once(answer)), 4)
    # No tool of the package answers a compare-and-set with anything but
    # True or False. Only False is a refusal, and neither None nor 0 is
    # False: the editor reads again and draws nothing, as after an error.
    run = scheduler.run(scenario, scheduler.ReplayPolicy((_E1,) * 4), _Told())
    assert [step.tool for step in run.steps] == [
        "read", "write_if", "read", "write_if"]
    assert run.steps[1].result is answer
    assert run.steps[3].result is True
    assert run.draws == ()


def test_editor_that_overwrites_stores_the_lines_it_read_last():
    third = "editor-3"
    scenario = _limited(lost_update.overwriting(3), 12)
    # All three read the empty document and editor-1 writes. The other
    # two are refused and read editor-1's line. editor-2 writes, and
    # editor-3 is refused once more and now stores what it read last,
    # with its own line: editor-2's line is gone.
    run = scheduler.run(
        scenario,
        scheduler.ReplayPolicy((
            _E1, _E2, third, _E1, _E2, _E2, third, third, _E2, third,
            third)),
        _Told("read", "read", "write"))
    assert [draw.agent for draw in run.draws] == [_E2, third, third]
    assert run.steps[-1] == scheduler.Step(
        third, "write", {"lines": (_E1, third)}, None)
    assert run.violation == scheduler.Violation(
        "no-line-lost",
        "the document held editor-2 and now holds only editor-1, editor-3",
        11)


@pytest.mark.parametrize(
    "make,build",
    [
        (lost_update.choosing_editor, lost_update.choosing),
        (lost_update.overwriting_editor, lost_update.overwriting),
        (lost_update.guessing_editor, lost_update.guessing),
    ],
    ids=["choosing", "overwriting", "guessing"])
def test_builder_of_editors_hands_on_the_weights_as_they_are_given(
    make, build
):
    given = build(2, *_SELDOM)
    made = dataclasses.replace(
        given, agents=dict.fromkeys(given.agents, make(*_SELDOM)))
    # The right way first: 1 chance in 4, so q / 2 with q = 3/4.
    assert solve.uniform(made) == solve.uniform(given) == Fraction(3, 8)
    # With no weights given each way has the weight 1.
    assert solve.uniform(build()) == Fraction(1, 4)


def test_weight_that_is_no_positive_integer_ends_a_run_at_its_first_draw():
    # The scheduler reads a written distribution where it is drawn from,
    # and the builders do not read it before.
    with pytest.raises(scheduler.UnsupportedValueError):
        solve.uniform(lost_update.choosing(2, 1, 0))
    # An editor that draws after a refusal makes no draw in a serial
    # order, and such a run is made.
    scenario = lost_update.overwriting(2, 1, 0)
    assert _serial_values(scenario) == {0}
    with pytest.raises(scheduler.UnsupportedValueError):
        solve.uniform(scenario)


@pytest.mark.parametrize(
    "weights,uniform,adaptive,round_robin",
    [
        (_EVEN, Fraction(1, 4), Fraction(3, 4), Fraction(1, 2)),
        (_MOSTLY, Fraction(1, 20), Fraction(19, 100), Fraction(1, 10)),
        (_SELDOM, Fraction(3, 8), Fraction(15, 16), Fraction(3, 4)),
    ],
    ids=_WEIGHT_IDS)
def test_two_buyers_that_choose_oversell_one_unit_as_worked_out(
    weights, uniform, adaptive, round_robin
):
    scenario = oversell.choosing(1, 2, *weights)
    # A buyer reads the stock and, if any is left, draws how it buys:
    # the one reserve call with a chance of p, the naive pair of calls
    # with q = 1 - p. The naive pair places its order whatever the stock
    # is by then, and a reserve gets a unit only while one is left. So
    # two orders are placed against the one unit when both have read 1
    # and either both are naive, or one is and the other's reserve comes
    # before the naive write of the stock.
    # * Uniform. X reads first, and its next call waits beside the
    #   other's read. With 1/2 that call comes first, and the other
    #   reads 0 and stops. With 1/2 both have read 1: both are naive
    #   with q * q, and one is with 2 * p * q, where the reserve comes
    #   before the write with 1/2. That is q * q + p * q = q, so q / 2.
    # * Adaptive. The scheduler lets both read and has seen both draws.
    #   Unless both reserve, it lets a reserve come first: 1 - p * p.
    # * Clairvoyant. A buyer draws only where it has read 1, so the same
    #   two draws decide: 1 - p * p.
    # * Round robin. Both read, buyer-1 takes the unit with its next
    #   call, and buyer-2 places an order if it is naive: q.
    assert solve.uniform(scenario) == uniform
    assert solve.adaptive(scenario).value == adaptive
    assert solve.clairvoyant(scenario) == adaptive
    assert solve.round_robin(scenario) == round_robin
    # One after another, the second buyer reads 0.
    assert _serial_values(scenario) == {0}
    # Two reads, two draws and two naive pairs.
    assert _counted(scenario) == (uniform, adaptive, 8)


@pytest.mark.parametrize("weights", _WEIGHTS, ids=_WEIGHT_IDS)
def test_two_buyers_that_choose_never_oversell_two_units(weights):
    scenario = oversell.choosing(2, 2, *weights)
    # Each buyer places one order at most. What two naive buyers lose
    # here is a decrement of the stock, which this invariant does not
    # see.
    assert solve.uniform(scenario) == 0
    assert solve.adaptive(scenario).value == 0
    assert solve.clairvoyant(scenario) == 0
    assert _counted(scenario) == (0, 0, 8)


@pytest.mark.parametrize(
    "stock,weights,uniform,adaptive,clairvoyant",
    [
        (1, _EVEN, Fraction(7, 18), Fraction(7, 8), Fraction(7, 8)),
        (1, _MOSTLY,
         Fraction(13, 150), Fraction(271, 1000), Fraction(271, 1000)),
        (2, _EVEN, Fraction(1, 2), Fraction(7, 8), Fraction(63, 64)),
        (2, _MOSTLY,
         Fraction(17, 150), Fraction(271, 1000), Fraction(468559, 1000000)),
    ])
def test_values_of_three_buyers_are_those_of_the_tests_own_count(
    stock, weights, uniform, adaptive, clairvoyant
):
    scenario = oversell.choosing(stock, 3, *weights)
    # The uniform value is held against the count of every run. The
    # other two have a shape, with p the chance of a reserve.
    # * Adaptive. The scheduler lets all three read the full stock and
    #   has seen their draws. If one is naive it lets every reserve come
    #   before every naive write. A naive buyer places its order whatever
    #   the stock is, and the reserves take what the stock has, so k
    #   naive buyers and 3 - k reserves place k orders and the smaller of
    #   3 - k and the stock, which is more than the stock for k of 1, 2
    #   and 3: 1 - p ** 3, which is 7/8 and 271/1000.
    # * Clairvoyant, one unit. A buyer draws only where it has read 1,
    #   so the same three draws decide.
    # * Clairvoyant, two units. A buyer also draws where it has read 1.
    #   The scheduler that knows the table can have any one buyer read 2
    #   or read 1, after another's reserve, and sells the other unit by
    #   a reserve before that buyer's naive order. So one naive draw at
    #   any of the 6 places is enough: 1 - p ** 6, which is 63/64 and
    #   468559/1000000.
    assert solve.uniform(scenario) == uniform
    assert solve.adaptive(scenario).value == adaptive
    assert solve.clairvoyant(scenario) == clairvoyant
    # Three reads, three draws and three naive pairs.
    assert _counted(scenario) == (uniform, adaptive, 12)
    assert _serial_values(scenario) == {0}


def test_buyer_that_has_nothing_to_choose_draws_nothing_and_stops():
    scenario = oversell.choosing()
    # One after another: buyer-1 reads 1, draws and reserves, and
    # buyer-2 reads 0 and stops with no draw.
    run = scheduler.run(
        scenario, scheduler.ReplayPolicy((_B1, _B1, _B2)), _Told("reserve"))
    assert [(step.agent, step.tool) for step in run.steps] == [
        (_B1, "read_stock"), (_B1, "reserve"), (_B2, "read_stock")]
    assert [(draw.agent, draw.step) for draw in run.draws] == [(_B1, 1)]
    # Both read 1 and draw the reserve. The second reserve gets nothing,
    # and its buyer makes no further call.
    run = scheduler.run(
        scenario, scheduler.ReplayPolicy((_B1, _B2, _B1, _B2)),
        _Told("reserve", "reserve"))
    assert [(step.tool, step.result) for step in run.steps] == [
        ("read_stock", 1), ("read_stock", 1), ("reserve", True),
        ("reserve", False)]
    assert run.violation is None


def test_builder_of_buyers_hands_on_the_weights_as_they_are_given():
    given = oversell.choosing(1, 2, *_SELDOM)
    made = dataclasses.replace(
        given,
        agents=dict.fromkeys(given.agents, oversell.choosing_buyer(*_SELDOM)))
    # The right way first: 1 chance in 4, so q / 2 with q = 3/4.
    assert solve.uniform(made) == solve.uniform(given) == Fraction(3, 8)
    # With no weights given each way has the weight 1.
    assert solve.uniform(oversell.choosing()) == Fraction(1, 4)


def test_best_scheduler_lets_a_reserve_come_before_a_naive_order():
    scenario = oversell.choosing()
    assert scenario.name == "oversell-choosing"
    run = solve.adaptive(scenario).failure
    # Both read 1. buyer-1 drew the reserve and buyer-2 the naive pair,
    # so the reserve takes the unit first and the naive order follows.
    assert run.schedule == (_B1, _B2, _B1, _B2, _B2)
    assert [(draw.agent, draw.value, draw.step) for draw in run.draws] == [
        (_B1, "reserve", 1), (_B2, "write_stock", 2)]
    for draw in run.draws:
        assert draw.request == (("reserve", 1), ("write_stock", 1))
    assert run.violation.invariant == "no-oversell"
    assert run.violation.step == 5
    text = tracefile.dumps(scenario, run)
    assert tracefile.replay(scenario, tracefile.loads(text)) == run


@pytest.mark.parametrize(
    "weights,uniform,adaptive,round_robin",
    [
        (_EVEN, Fraction(1, 4), Fraction(3, 4), Fraction(1, 2)),
        (_MOSTLY, Fraction(1, 20), Fraction(19, 100), Fraction(1, 10)),
        (_SELDOM, Fraction(3, 8), Fraction(15, 16), Fraction(3, 4)),
    ],
    ids=_WEIGHT_IDS)
def test_two_doctors_that_choose_leave_nobody_on_call_as_worked_out(
    weights, uniform, adaptive, round_robin
):
    scenario = write_skew.choosing(2, *weights)
    # A doctor reads the rota and, if it may leave, draws how: the one
    # call that checks the others with a chance of p, the naive call
    # with q = 1 - p. The naive call takes the doctor off call whoever
    # is left, and the other is declined once nobody else is on call. So
    # nobody is on call when both have read a full rota and either both
    # are naive, or one is and the other's call comes before it.
    # * Uniform. X reads first, and its next call waits beside the
    #   other's read. With 1/2 that call comes first, and the other
    #   reads that it is alone and stays. With 1/2 both have read a full
    #   rota: both are naive with q * q, and one is with 2 * p * q,
    #   where the other's call comes first with 1/2. That is
    #   q * q + p * q = q, so q / 2.
    # * Adaptive. The scheduler lets both read and has seen both draws.
    #   Unless both check, it lets the naive call come last: 1 - p * p.
    # * Clairvoyant. A doctor draws only where it has read a full rota,
    #   so the same two draws decide: 1 - p * p.
    # * Round robin. Both read, doctor-1 leaves, and doctor-2 leaves as
    #   well if it is naive: q.
    assert solve.uniform(scenario) == uniform
    assert solve.adaptive(scenario).value == adaptive
    assert solve.clairvoyant(scenario) == adaptive
    assert solve.round_robin(scenario) == round_robin
    # One after another, the second doctor reads that it is alone.
    assert _serial_values(scenario) == {0}
    # Two reads, two draws and a call each.
    assert _counted(scenario) == (uniform, adaptive, 6)


@pytest.mark.parametrize(
    "weights,uniform,adaptive",
    [
        (_EVEN, Fraction(11, 36), Fraction(7, 8)),
        (_MOSTLY, Fraction(11, 180), Fraction(271, 1000)),
        (_SELDOM, Fraction(11, 24), Fraction(63, 64)),
    ],
    ids=_WEIGHT_IDS)
def test_values_of_three_doctors_are_those_of_the_tests_own_count(
    weights, uniform, adaptive
):
    scenario = write_skew.choosing(3, *weights)
    # The uniform value is held against the count of every run. For the
    # adaptive one the scheduler lets all three read a full rota and has
    # seen their draws. If one is naive it lets the others leave first,
    # each while somebody is still on call, and the naive call takes the
    # last doctor off call: 1 - p ** 3.
    assert solve.uniform(scenario) == uniform
    assert solve.adaptive(scenario).value == adaptive
    # Three reads, three draws and a call each.
    assert _counted(scenario) == (uniform, adaptive, 9)
    assert _serial_values(scenario) == {0}


def test_doctor_that_has_nothing_to_choose_draws_nothing_and_stops():
    scenario = write_skew.choosing()
    # One after another: doctor-1 reads a full rota, draws and leaves,
    # and doctor-2 reads that it is alone and stops with no draw.
    run = scheduler.run(
        scenario, scheduler.ReplayPolicy((_D1, _D1, _D2)),
        _Told("leave_if_covered"))
    assert [(step.agent, step.tool) for step in run.steps] == [
        (_D1, "read"), (_D1, "leave_if_covered"), (_D2, "read")]
    assert [(draw.agent, draw.step) for draw in run.draws] == [(_D1, 1)]
    # Both read a full rota and draw the call that looks at the others.
    # The second is declined, and its doctor makes no further call.
    run = scheduler.run(
        scenario, scheduler.ReplayPolicy((_D1, _D2, _D1, _D2)),
        _Told("leave_if_covered", "leave_if_covered"))
    assert [(step.tool, step.result) for step in run.steps[2:]] == [
        ("leave_if_covered", True), ("leave_if_covered", False)]
    assert run.violation is None


def test_builder_of_doctors_hands_on_the_weights_as_they_are_given():
    given = write_skew.choosing(2, *_SELDOM)
    made = dataclasses.replace(
        given,
        agents=dict.fromkeys(
            given.agents, write_skew.choosing_doctor(*_SELDOM)))
    # The right way first: 1 chance in 4, so q / 2 with q = 3/4.
    assert solve.uniform(made) == solve.uniform(given) == Fraction(3, 8)
    # With no weights given each way has the weight 1.
    assert solve.uniform(write_skew.choosing()) == Fraction(1, 4)


def test_best_scheduler_lets_the_naive_doctor_leave_last():
    scenario = write_skew.choosing()
    assert scenario.name == "write-skew-choosing"
    run = solve.adaptive(scenario).failure
    # Both read a full rota. doctor-1 drew the call that checks and
    # doctor-2 the naive one, so doctor-1 leaves while doctor-2 is on
    # call, and doctor-2 leaves after it.
    assert run.schedule == (_D1, _D2, _D1, _D2)
    assert [(draw.agent, draw.value, draw.step) for draw in run.draws] == [
        (_D1, "leave_if_covered", 1), (_D2, "leave", 2)]
    for draw in run.draws:
        assert draw.request == (("leave_if_covered", 1), ("leave", 1))
    # The wrong way is the naive call, which asks nothing.
    assert run.steps[2:] == (
        scheduler.Step(_D1, "leave_if_covered", {"person": _D1}, True),
        scheduler.Step(_D2, "leave", {"person": _D2}, None))
    assert run.violation.invariant == "someone-on-call"
    assert run.violation.step == 4
    text = tracefile.dumps(scenario, run)
    assert tracefile.replay(scenario, tracefile.loads(text)) == run


def test_rota_of_doctors_that_choose_needs_a_doctor():
    with pytest.raises(ValueError, match="at least 1 doctor, not 0"):
        write_skew.choosing(doctors=0)


def _drawing_first(
    editors: int, right: int, wrong: int
) -> scheduler.Scenario:
    """Editors of the tests' own that draw their write before any call.

    Each draws once, the compare-and-set or the naive write, and keeps
    to it at every write, where an editor of the package draws anew
    after each read.
    """
    request = (("write_if", right), ("write", wrong))

    async def editor(ctx: scheduler.AgentContext) -> None:
        tool = await ctx.draw(request)
        while True:
            version, lines = await ctx.call("read")
            mine = (*lines, ctx.name)
            if tool == "write":
                await ctx.call("write", lines=mine)
                return
            wrote = await ctx.call("write_if", version=version, lines=mine)
            if wrote is True:
                return

    given = lost_update.cas(editors)
    return dataclasses.replace(
        given, name="lost-update-drawn-first",
        agents=dict.fromkeys(given.agents, editor))


@pytest.mark.parametrize(
    "editors,weights,uniform,best,longest",
    [
        (2, _EVEN, Fraction(1, 4), Fraction(3, 4), 8),
        (2, _MOSTLY, Fraction(1, 20), Fraction(19, 100), 8),
        (3, _EVEN, Fraction(71, 144), Fraction(7, 8), 15),
        (3, _MOSTLY, Fraction(133, 1200), Fraction(271, 1000), 15),
    ])
def test_best_scheduler_knows_every_draw_made_before_the_first_call(
    editors, weights, uniform, best, longest
):
    scenario = _drawing_first(editors, *weights)
    # Every agent is started before the first choice, and a draw is made
    # at once. So the best scheduler that sees what has happened has seen
    # every draw of these editors before it chooses anything, and is the
    # one that knows the table: the adaptive value is the clairvoyant
    # one. Where an editor draws after a refusal the two are apart with
    # two editors already, as the tests above work out.
    # The value itself: a line is lost exactly when some editor is naive.
    # The scheduler lets that one read, lets another write, and lets it
    # write. With p the chance of the compare-and-set that is
    # 1 - p ** 2 and 1 - p ** 3.
    assert solve.adaptive(scenario).value == best
    assert solve.clairvoyant(scenario) == best
    assert solve.uniform(scenario) == uniform
    assert _counted(scenario) == (uniform, best, longest)
    run = solve.adaptive(scenario).failure
    assert len(run.draws) == editors
    assert {draw.step for draw in run.draws} == {0}


def _held_quitting(
    editors: int, right: int, wrong: int
) -> scheduler.Scenario:
    """Editors that may stop after a refusal, held to their control.

    The control goes through the guard, as every run of it does: its
    serial orders are run when the scenario is held to it.
    """
    return oracle.held_to(
        lost_update.quitting(editors, right, wrong),
        _limited(lost_update.cas(editors), editors * (editors + 1)))


@pytest.mark.parametrize("editors", [2, 3])
@pytest.mark.parametrize("weights", _WEIGHTS, ids=_WEIGHT_IDS)
def test_editors_that_may_stop_after_a_refusal_break_no_invariant(
    editors, weights
):
    scenario = lost_update.quitting(editors, *weights)
    # An editor that stops stores nothing, so no line that the document
    # held is gone: one was never added.
    assert solve.uniform(scenario) == 0
    assert solve.adaptive(scenario).value == 0
    if editors == 2:
        assert solve.clairvoyant(scenario) == 0


@pytest.mark.parametrize(
    "weights,uniform,adaptive,clairvoyant",
    [
        (_EVEN, Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)),
        (_MOSTLY, Fraction(1, 20), Fraction(1, 10), Fraction(19, 100)),
        (_SELDOM, Fraction(3, 8), Fraction(3, 4), Fraction(15, 16)),
    ],
    ids=_WEIGHT_IDS)
def test_two_editors_that_may_stop_leave_a_line_out_as_worked_out(
    weights, uniform, adaptive, clairvoyant
):
    scenario = _held_quitting(2, *weights)
    # Held to the control, a run fails where it leaves another document
    # than two compare-and-set editors leave one after another, which is
    # both lines at version 2. An editor that stops after a refusal
    # leaves one line at version 1. It draws as the editors that
    # overwrite and that guess do, after a refusal, with a chance of p
    # to read again and of q = 1 - p to stop, so the values are theirs:
    # q / 2 under uniform scheduling, q for the best scheduler that sees
    # what has happened, 1 - p * p for the one that knows the table, and
    # q for round robin.
    assert solve.uniform(scenario) == uniform
    assert solve.adaptive(scenario).value == adaptive
    assert solve.clairvoyant(scenario) == clairvoyant
    assert solve.round_robin(scenario) == adaptive
    # One after another nobody is refused, and nobody draws.
    assert _serial_values(scenario) == {0}
    assert _counted(scenario) == (uniform, adaptive, 7)
    for value in (solve.uniform, solve.clairvoyant):
        assert value(scenario, lookup=False) == value(scenario)


@pytest.mark.parametrize(
    "weights,uniform,adaptive",
    [
        (_EVEN, Fraction(151, 288), Fraction(7, 8)),
        (_MOSTLY, Fraction(1501, 12000), Fraction(271, 1000)),
        (_SELDOM, Fraction(539, 768), Fraction(63, 64)),
    ],
    ids=_WEIGHT_IDS)
def test_values_of_three_editors_that_may_stop_are_those_of_the_count(
    weights, uniform, adaptive
):
    scenario = _held_quitting(3, *weights)
    # The values of three editors that overwrite: to a scheduler it is
    # the same whether a refused editor stores stale lines or stops, a
    # run fails in the same places.
    assert solve.uniform(scenario) == uniform
    assert solve.adaptive(scenario).value == adaptive
    assert _counted(scenario) == (uniform, adaptive, 15)
    assert _serial_values(scenario) == {0}


@pytest.mark.parametrize(
    "weights,uniform,best",
    [
        (_EVEN, Fraction(1, 4), Fraction(3, 4)),
        (_MOSTLY, Fraction(1, 20), Fraction(19, 100)),
        (_SELDOM, Fraction(3, 8), Fraction(15, 16)),
    ],
    ids=_WEIGHT_IDS)
def test_two_buyers_that_choose_lose_a_decrement_of_two_units_as_worked_out(
    weights, uniform, best
):
    scenario = oracle.held_to(
        oversell.choosing(2, 2, *weights), oversell.atomic(2, 2))
    # Two atomic buyers leave no stock and two orders. Two buyers that
    # choose place two orders as well, and leave a unit in stock when
    # both have read 2 and a naive write of 1 comes after the other's
    # decrement: both are naive, or one is and the other's reserve comes
    # before its write. A naive draw of a buyer that has read 1 loses
    # nothing. So the values are those of one unit, with p the chance of
    # a reserve and q = 1 - p: q / 2 under uniform scheduling, and
    # 1 - p * p for both of the best schedulers.
    assert solve.uniform(scenario) == uniform
    assert solve.adaptive(scenario).value == best
    assert solve.clairvoyant(scenario) == best
    assert _serial_values(scenario) == {0}
    assert _counted(scenario) == (uniform, best, 8)


def test_editor_that_may_stop_draws_nothing_after_an_error_of_its_write():
    scenario = _limited(
        dataclasses.replace(
            lost_update.quitting(editors=1), make_world=_RaisesOnce), 4)
    # Only False is a refusal: after the error the editor reads again, as
    # the control does, and the sampler has no draw to give it.
    run = scheduler.run(scenario, scheduler.ReplayPolicy((_E1,) * 4), _Told())
    assert [step.tool for step in run.steps] == [
        "read", "write_if", "read", "write_if"]
    assert isinstance(run.steps[1].result, scheduler.Raised)
    assert run.steps[3].result is True
    assert run.draws == ()
    # Beside another editor that wrote in between, it goes on with what
    # it reads again, as the other editors do.
    run = _erring_beside_another(lost_update.quitting())
    assert run.steps[5] == scheduler.Step(
        _E1, "write_if", {"version": 1, "lines": (_E2, _E1)}, True)
    assert run.draws == ()


@pytest.mark.parametrize("answer", [None, 0], ids=repr)
def test_editor_that_may_stop_takes_only_false_for_a_refusal(answer):
    scenario = _limited(
        dataclasses.replace(
            lost_update.quitting(editors=1),
            make_world=_answers_once(answer)), 4)
    # Neither None nor 0 is False: the editor reads again and draws
    # nothing, as after an error.
    run = scheduler.run(scenario, scheduler.ReplayPolicy((_E1,) * 4), _Told())
    assert [step.tool for step in run.steps] == [
        "read", "write_if", "read", "write_if"]
    assert run.steps[1].result is answer
    assert run.steps[3].result is True
    assert run.draws == ()


def test_builder_of_editors_that_may_stop_hands_on_the_weights():
    control = _limited(lost_update.cas(), 6)
    given = lost_update.quitting(2, *_SELDOM)
    made = dataclasses.replace(
        given,
        agents=dict.fromkeys(
            given.agents, lost_update.quitting_editor(*_SELDOM)))
    # The right way first: 1 chance in 4, so q / 2 with q = 3/4.
    for scenario in (given, made):
        held = oracle.held_to(scenario, control)
        assert solve.uniform(held) == Fraction(3, 8)
    # With no weights given each way has the weight 1.
    plain = oracle.held_to(lost_update.quitting(), control)
    assert solve.uniform(plain) == Fraction(1, 4)


def test_search_finds_an_editor_that_stopped_only_through_its_control():
    plain = lost_update.quitting()
    assert plain.name == "lost-update-quitting"
    assert explore.explore(_limited(plain, 6), range(400)) is None
    held = _limited(_held_quitting(2, *_EVEN), 6)
    failed = [
        seed for seed in range(400)
        if explore.explore(held, [seed]) is not None]
    # The uniform value is 1/4, so 100 of 400 seeds are expected, give or
    # take 9.
    assert len(failed) == 105
    failure = explore.explore(held, range(400))
    assert failure.seed == failed[0] == 6
    run = failure.result
    # Both read, one writes, the other is refused, draws and stops.
    assert len(run.steps) == 4
    (draw,) = run.draws
    assert (draw.value, draw.step) == ("stop", 4)
    assert draw.request == (("read", 1), ("stop", 1))
    first = run.steps[2].agent
    assert run.violation == scheduler.Violation(
        "control-outcome",
        f"the run left (1, ({first!r},), ({first!r},)), which no serial "
        "order of 'lost-update-cas' leaves", 4)
    text = tracefile.dumps(held, run)
    assert tracefile.replay(held, tracefile.loads(text)) == run


class _NoDrawThere(Exception):
    """A run came to a place where the run it is held to made no draw."""


class _DrawsOf:
    """A sampler of the tests' own: the draws of a run, each at its place."""

    def __init__(self, run: scheduler.RunResult) -> None:
        self._held = {
            place: draw.value for place, draw in configuration.places(run)}

    def sample(self, agent: str, request: Any, moment: scheduler.Moment) -> Any:
        place = (
            agent, configuration.local_history(moment, agent),
            values.key(request))
        if place not in self._held:
            raise _NoDrawThere
        return self._held[place]


def _failures_within(
    scenario: scheduler.Scenario, run: scheduler.RunResult
) -> list[scheduler.RunResult]:
    """Every failure of a run's invariant that the draws of the run allow.

    Every schedule is run to its end, with nothing of the shrinker. An
    agent is given the draw that the given run made at the place it
    stands at, and a schedule that brings an agent to a place with no
    draw is left out.
    """
    draws = _DrawsOf(run)
    found = []

    def follow(script: tuple[str, ...]) -> None:
        walk = _FirstWays(script)
        try:
            made = scheduler.run(scenario, walk, draws)
        except _NoDrawThere:
            made = None
        if (made is not None and made.violation is not None
                and made.violation.invariant == run.violation.invariant):
            found.append(made)
        firsts = [ways[0][0] for _, ways in walk.forks]
        for at, (_, ways) in enumerate(walk.forks):
            for name, _ in ways[1:]:
                follow((*script, *firsts[:at], name))

    follow(())
    return found


def test_lost_line_of_two_editors_that_choose_shrinks_with_its_draws():
    scenario = _limited(lost_update.choosing(), 6)
    failure = explore.explore(scenario, range(400)).result
    # The run of the file written by hand: both read and draw, editor-1
    # the compare-and-set and editor-2 the naive write, then both write.
    assert failure.schedule == (_E1, _E2, _E1, _E2)
    assert shrink.size(failure) == (3, 2)
    shrunk = shrink.shrink(scenario, failure)
    # Each draw is held where its editor has read the empty document.
    # * editor-1 put off: editor-2 writes, and editor-1 reads its line,
    #   where the run made no draw. Dropped.
    # * editor-2 put off: the same the other way round. Dropped.
    # * editor-1's blocks joined: editor-2 reads, editor-1 reads and
    #   writes, editor-2 writes naively. Both are given their own draws,
    #   editor-2 first now, and the run has 2 switches: kept.
    # From there the two orders above are tried once more and dropped.
    assert shrunk.result.schedule == (_E2, _E1, _E1, _E2)
    assert [
        (draw.agent, draw.value, draw.step) for draw in shrunk.result.draws
    ] == [(_E2, "write", 1), (_E1, "write_if", 2)]
    assert shrunk.result.violation == failure.violation
    assert (shrunk.candidates, shrunk.dropped) == (5, 4)
    text = tracefile.dumps(scenario, shrunk.result)
    assert tracefile.replay(scenario, tracefile.loads(text)) == shrunk.result


def _shrunk_over(
    scenario: scheduler.Scenario, seeds: range
) -> tuple[collections.Counter, int, int, int]:
    """Shrinks the failure of every seed that has one.

    Returns:
        The sizes the shrunk runs end at, how many candidates were run
        and how many dropped, and how many shrunk runs are above the
        smallest failure that their draws allow.
    """
    ends: collections.Counter = collections.Counter()
    candidates = dropped = above = 0
    for seed in seeds:
        failure = explore.explore(scenario, [seed])
        if failure is None:
            continue
        shrunk = shrink.shrink(scenario, failure.result)
        size = shrink.size(shrunk.result)
        ends[size] += 1
        candidates += shrunk.candidates
        dropped += shrunk.dropped
        within = _failures_within(scenario, failure.result)
        # A shrunk run uses draws of the run it came from and no others.
        assert shrunk.result in within
        smallest = min(map(shrink.size, within))
        assert size >= smallest
        above += size > smallest
    return ends, candidates, dropped, above


@pytest.mark.parametrize(
    "build,failing,candidates,dropped",
    [
        (lambda: _limited(lost_update.choosing(), 6), 57, 204, 174),
        (lambda: _limited(lost_update.overwriting(), 6), 56, 199, 0),
        (lambda: _limited(lost_update.guessing(), 6), 56, 199, 0),
        (lambda: _limited(_held_quitting(2, *_EVEN), 6), 56, 199, 0),
        (oversell.choosing, 57, 300, 0),
        (write_skew.choosing, 57, 204, 0),
    ],
    ids=["choosing", "overwriting", "guessing", "quitting", "oversell",
         "write-skew"])
def test_failure_of_two_stand_ins_shrinks_to_the_smallest_its_draws_allow(
    build, failing, candidates, dropped
):
    # One agent reads, the other runs to its end, the first finishes: 2
    # switches and 2 agents, as for the scenarios that do not draw.
    # Editors that draw after a refusal lose no candidate. The draw of
    # the found run is held where its editor was refused after it read
    # the empty document, and a candidate either brings that editor
    # there again or has nobody refused, so that nobody draws. A
    # schedule in which the other editor is the one refused would come
    # to a place with no draw. Joining the blocks of the editor that was
    # refused makes one, and the search never comes to it: joining the
    # other's blocks is tried first and kept, and no move of the kept
    # run makes one. An editor that draws after each read has another
    # place once it reads the other's line, so the serial candidates are
    # dropped.
    ends, ran, lost, above = _shrunk_over(build(), range(200))
    assert ends == {(2, 2): failing}
    assert (ran, lost, above) == (candidates, dropped, 0)


@pytest.mark.parametrize(
    "build,ends,candidates,dropped,above",
    [
        (lambda: _limited(lost_update.choosing(3), 12),
         {(2, 2): 16, (3, 3): 32, (4, 3): 13}, 489, 444, 1),
        (lambda: _limited(lost_update.overwriting(3), 12),
         {(2, 2): 38, (3, 3): 12, (4, 3): 3}, 405, 34, 0),
        (lambda: oversell.choosing(2, 3),
         {(3, 3): 40, (4, 3): 19}, 603, 310, 2),
        (lambda: write_skew.choosing(3),
         {(3, 3): 20, (4, 3): 14}, 255, 96, 0),
    ],
    ids=["choosing", "overwriting", "oversell-of-two-units", "write-skew"])
def test_failure_of_three_stand_ins_shrinks_within_the_draws_it_made(
    build, ends, candidates, dropped, above
):
    # A shrunk run is the smallest failure only among the runs that the
    # draws of the found run allow, and those are few where an agent
    # draws after each read: most candidates of three editors that
    # choose are dropped, and a failure that took all three editors
    # stays at three. The shrinker is a search by single moves, so here
    # and there it ends above the smallest failure its draws allow, as
    # it does where nothing is drawn.
    assert _shrunk_over(build(), range(100)) == (
        ends, candidates, dropped, above)


_CAS_OF_THREE = _limited(lost_update.cas(3), 12)


@pytest.mark.parametrize(
    "scenario,control",
    [
        (lost_update.choosing(3, *_MOSTLY), _CAS_OF_THREE),
        (lost_update.overwriting(3, *_MOSTLY), _CAS_OF_THREE),
        (lost_update.guessing(3, *_MOSTLY), _CAS_OF_THREE),
        (lost_update.quitting(3, *_MOSTLY), _CAS_OF_THREE),
        (oversell.choosing(1, 3, *_MOSTLY), oversell.atomic(1, 3)),
        (oversell.choosing(2, 3, *_MOSTLY), oversell.atomic(2, 3)),
        (write_skew.choosing(3, *_MOSTLY), write_skew.atomic(3)),
    ],
    ids=["choosing", "overwriting", "guessing", "quitting",
         "oversell-of-one-unit", "oversell-of-two-units", "write-skew"])
def test_stand_in_leaves_what_its_control_leaves_in_every_serial_order(
    scenario, control
):
    # Whatever it draws. So where a stand-in fails the check against its
    # control, a schedule made it fail, and the check says of these
    # agents what the oracle would say of them. The control of the lost
    # update goes through the guard, as every run of it does.
    assert _serial_values(oracle.held_to(scenario, control)) == {0}
