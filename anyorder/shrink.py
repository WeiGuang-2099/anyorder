"""Shrinks a failing run to one that is easier to read.

A failing run is smaller when fewer context switches lead to its violation,
or as many and fewer agents. The search moves steps of the schedule it was
given, keeps a move when the run it leads to breaks the same invariant and
is smaller, and stops when no move helps. What it returns has been replayed.

A run that made draws is shrunk with those draws and no others. Each is
held at the place it was made at: its agent, what the agent had seen and
done, and what it asked to draw from. An agent that comes to the same
place under another schedule is given the same draw. A candidate that
comes to a place with no draw is dropped there: no draw is made for it.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Hashable, Iterator, Sequence
from typing import Any

from anyorder import configuration
from anyorder import explore
from anyorder import scheduler


@dataclasses.dataclass(frozen=True)
class Shrunk:
    """A failing run after shrinking.

    Attributes:
        result: The smallest failing run found, replayed from its schedule
            and its draws. It is the given run, as it replayed, if no move
            made it smaller.
        candidates: How many candidate runs the search made. Replays are
            not counted.
        dropped: How many of the candidates were dropped: an agent asked
            for a draw at a place where the given run made none.
    """

    result: scheduler.RunResult
    candidates: int
    dropped: int = 0


def context_switches(schedule: Sequence[str]) -> int:
    """Counts the steps taken by another agent than the step before."""
    return sum(
        name != previous for previous, name in itertools.pairwise(schedule))


def size(failure: scheduler.RunResult) -> tuple[int, int]:
    """Measures a failing run by the steps that led to its violation.

    Steps after the violation are not counted: the invariant had broken
    without them. An invariant that must hold only at the end is seen to
    break at the end, so there every step counts.

    Args:
        failure: A run that broke an invariant.

    Returns:
        The context switches among those steps, then the agents that took
        one of them. Tuples compare in that order, which is the order a
        smaller failure is judged in.

    Raises:
        ValueError: The run broke no invariant.
    """
    if failure.violation is None:
        raise ValueError("the run broke no invariant, so it has no size")
    seen = failure.schedule[:failure.violation.step]
    return context_switches(seen), len(set(seen))


def shrink(
    scenario: scheduler.Scenario, result: scheduler.RunResult
) -> Shrunk:
    """Searches for a smaller run that breaks the same invariant.

    Each candidate moves steps of the current run's schedule: one agent's
    steps are put off to the end, or two of an agent's blocks are joined,
    where a block is a stretch of steps by one agent. The first candidate
    that breaks the same invariant with a smaller size becomes the current
    run, and the search starts again from it. It ends when no candidate
    does.

    The result is a local minimum: no single move makes it smaller. It is
    not always the smallest failing run: a move takes whole blocks and
    never part of one, and the search does not go back on a run it has
    kept. A run keeps only its first violation, so a candidate that breaks
    another invariant before this one is passed over.

    The draws of the given run are held, each at its place, and a
    candidate is given those. A candidate under which an agent asks for a
    draw at another place is dropped and counted. So the result uses only
    draws that the given run made, and it is at best the smallest failure
    among the runs those draws allow: a dropped candidate might have
    failed smaller with a draw of its own. A candidate is made to its end,
    so one is dropped also where it had broken the invariant, with a
    smaller size, before it came to that place. Only a place with no draw
    drops a candidate: any other error under one ends the search. At each
    draw of a candidate the history of its agent is read off the run so
    far.

    Nothing bounds a candidate run. Every agent must finish under every
    candidate, as under every schedule of an exhaustive search: an agent
    that waits for another by trying again can keep a candidate from
    ending, and then the search does not return.

    Args:
        scenario: What the run is a run of.
        result: A run that broke an invariant.

    Returns:
        The smallest failing run found, how many candidates were run and
        how many of them were dropped.

    Raises:
        ValueError: The run broke no invariant. Nothing has run.
        ReplayDivergenceError: The given run or a smaller one did not
            replay to the same trace. Either the run is not one of this
            scenario, or the scenario is not deterministic.
        UnsupportedAwaitError: An agent asked for a draw under a candidate
            of a scenario that oracle.judged gave. A run of such a
            scenario ends there, and no sampler is asked.
    """
    if result.violation is None:
        raise ValueError(
            "the run broke no invariant, so there is nothing to shrink")
    # The run as it replayed, in the scheduler's own records: a run put
    # together by hand can hold values that are equal to those and are
    # written otherwise, and a place goes by how a value is written.
    result = _confirm(scenario, result)
    draws = _HeldDraws(result)
    candidates = dropped = 0
    orders = _orders(result.schedule)
    while (order := next(orders, None)) is not None:
        candidates += 1
        try:
            candidate = scheduler.run(scenario, _FollowPolicy(order), draws)
        except _NoDrawHeld:
            dropped += 1
            continue
        if _is_smaller(candidate, result):
            result = _confirm(scenario, candidate)
            orders = _orders(result.schedule)
    return Shrunk(result, candidates, dropped)


class _FollowPolicy:
    """Follows an order as far as the run allows.

    A candidate is an order to prefer and not a schedule: moving an agent's
    steps can change what it reads, and with that how many calls it makes.
    An entry whose agent has finished is skipped, and once the order runs
    out the first waiting agent runs. So no candidate has to be refused for
    leaving the order, and one that ends gives a complete run with a
    schedule of its own. A candidate does not end if the first waiting
    agent keeps calling until another agent acts.
    """

    def __init__(self, order: Sequence[str]) -> None:
        self._order = iter(order)

    def choose(self, moment: scheduler.Moment) -> str:
        waiting = moment.waiting
        for name in self._order:
            if name in waiting:
                return name
        return waiting[0]


class _NoDrawHeld(Exception):
    """A candidate came to a place where the given run made no draw."""


class _HeldDraws:
    """Gives the draws of one run back, each at the place it was made at.

    A sampler for the candidates of that run. It does not read what an
    agent asks to draw from: the request is part of the place, and a draw
    is given back as the run holds it.
    """

    def __init__(self, run: scheduler.RunResult) -> None:
        # The places of a run cost a reading of every value it holds. A
        # run that made no draws has none, and is not read.
        placed = configuration.places(run) if run.draws else []
        self._held: dict[Hashable, Any] = {
            stood_at: draw.value for stood_at, draw in placed}

    def sample(
        self, agent: str, request: Any, moment: scheduler.Moment
    ) -> Any:
        stood_at = configuration.place(moment, agent, request)
        if stood_at not in self._held:
            raise _NoDrawHeld
        return self._held[stood_at]


def _confirm(
    scenario: scheduler.Scenario, run: scheduler.RunResult
) -> scheduler.RunResult:
    """Replays a run and refuses it if the trace is not the same.

    Returns:
        The run as it replayed, which is equal to the given one.
    """
    again = explore.replay(scenario, run.steps, run.draws)
    if again != run:
        raise scheduler.ReplayDivergenceError(
            f"the schedule {' '.join(run.schedule)!r} of {scenario.name!r} "
            "replayed to a different trace")
    return again


def _is_smaller(
    candidate: scheduler.RunResult, failure: scheduler.RunResult
) -> bool:
    """Tells whether a run breaks a failure's invariant with a smaller size.

    The invariant is compared by name. The message and the step change with
    the schedule.
    """
    return (
        candidate.violation is not None
        and candidate.violation.invariant == failure.violation.invariant
        and size(candidate) < size(failure))


def _orders(schedule: Sequence[str]) -> Iterator[tuple[str, ...]]:
    """Yields the orders to try from a schedule, each of them once.

    Each agent put off comes first, in name order, then each two blocks
    joined, in the order of the blocks. A move can give the schedule itself
    or an order another move gave. Those are left out: the run they lead to
    has been seen.
    """
    seen = {tuple(schedule)}
    for order in itertools.chain(_put_off(schedule), _joined(schedule)):
        if order not in seen:
            seen.add(order)
            yield order


def _put_off(schedule: Sequence[str]) -> Iterator[tuple[str, ...]]:
    """Yields the schedule with each agent's steps moved to the end.

    This is how an agent leaves the steps that lead to the violation.
    """
    for name in sorted(set(schedule)):
        others = [entry for entry in schedule if entry != name]
        yield (*others, *[name] * (len(schedule) - len(others)))


def _joined(schedule: Sequence[str]) -> Iterator[tuple[str, ...]]:
    """Yields the schedule with each two blocks of one agent made one.

    One block is taken out and the other grows by its length, either way
    round, so an agent's earlier steps are put off or its later steps are
    brought forward. That removes at least one context switch from the
    order.
    """
    blocks = [
        (name, len(list(steps)))
        for name, steps in itertools.groupby(schedule)]
    for taken, (name, length) in enumerate(blocks):
        for kept, (other, other_length) in enumerate(blocks):
            if taken == kept or name != other:
                continue
            joined = list(blocks)
            joined[kept] = (name, length + other_length)
            del joined[taken]
            yield tuple(
                entry for entry, count in joined for _ in range(count))
