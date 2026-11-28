"""Editors adding a line each to one document.

The naive editor reads the document and writes it back with its own line
added, in separate tool calls, so two editors can both start from the same
lines, and the write of the second then drops the line of the first. The
compare-and-set editor writes only if the document still has the version it
read, and reads again when that write is refused. The two scenarios differ
only in the editor, which makes the compare-and-set one the control: a
failure reported there is a bug in the tester.

The invariant asks that no line the document once held is gone, and knows a
line by its text. That is a rule for editors that only add lines, each a
line of its own, as these do. It does not see an editor that stops after a
refused write: no line is lost, one was never added. The
serial-equivalence oracle sees that.

Four more editors are stand-ins for a model: scripted editors that draw
what they do next, at each decision, from two ways with a weight each.
The first way is the control's and the second is a mistake. One chooses
its write after each read, one answers a refused write with the naive
write, one answers it by asking again at the next version, and one stops
after it. Each makes a scenario with a bug, whose control is the
compare-and-set editor. The editor that stops loses no line, so the
invariant passes it: oracle.held_to with the control sees it.
"""

from __future__ import annotations

from collections.abc import Sequence

from anyorder import scheduler


class Document:
    """Lines, and a version that goes up by one with every write.

    The lines are a tuple that is replaced and never changed, so what a
    read returned stays what was read.
    """

    def __init__(self) -> None:
        self.version = 0
        self.lines: tuple[str, ...] = ()
        # Every line a write stored, once, in the order they came. An
        # invariant is asked about the world alone and keeps no memory.
        self.held: tuple[str, ...] = ()

    def read(self) -> tuple[int, tuple[str, ...]]:
        return self.version, self.lines

    def write(self, lines: Sequence[str]) -> None:
        """Stores the lines, whatever the version is."""
        self.lines = tuple(lines)
        for line in self.lines:
            if line not in self.held:
                self.held += (line,)
        self.version += 1

    def write_if(self, version: int, lines: Sequence[str]) -> bool:
        """Stores the lines if the document still has this version."""
        if self.version != version:
            return False
        self.write(lines)
        return True


async def naive_editor(ctx: scheduler.AgentContext) -> None:
    _, lines = await ctx.call("read")
    await ctx.call("write", lines=(*lines, ctx.name))


async def cas_editor(ctx: scheduler.AgentContext) -> None:
    # A write is refused only when another editor's write went through
    # since the read, and each editor's goes through once, so this ends on
    # a document that does not raise.
    while True:
        version, lines = await ctx.call("read")
        wrote = await ctx.call(
            "write_if", version=version, lines=(*lines, ctx.name))
        # Only True is a write that went through: a tool that raised gives
        # its editor a value that is true as well.
        if wrote is True:
            return


def choosing_editor(right: int, wrong: int) -> scheduler.Agent:
    """Gives an editor that chooses its write anew after each read.

    Args:
        right: The weight of the compare-and-set at each draw.
        wrong: The weight of the naive write.
    """
    request = (("write_if", right), ("write", wrong))

    async def editor(ctx: scheduler.AgentContext) -> None:
        # As the compare-and-set editor, but for the write it draws. The
        # naive write always goes through, so this ends where that one
        # ends.
        while True:
            version, lines = await ctx.call("read")
            mine = (*lines, ctx.name)
            if await ctx.draw(request) == "write":
                await ctx.call("write", lines=mine)
                return
            wrote = await ctx.call("write_if", version=version, lines=mine)
            if wrote is True:
                return

    return editor


def overwriting_editor(right: int, wrong: int) -> scheduler.Agent:
    """Gives an editor that may answer a refused write with the naive one.

    After each refusal it draws whether it reads again or stores the
    lines it had read, with its own line added, whatever the version is.

    Args:
        right: The weight of reading again at each draw.
        wrong: The weight of the naive write.
    """
    request = (("read", right), ("write", wrong))

    async def editor(ctx: scheduler.AgentContext) -> None:
        while True:
            version, lines = await ctx.call("read")
            mine = (*lines, ctx.name)
            wrote = await ctx.call("write_if", version=version, lines=mine)
            if wrote is True:
                return
            # Only False is a refusal. After a tool that raised, the
            # editor reads again and draws nothing, as the control does.
            if wrote is False and await ctx.draw(request) == "write":
                await ctx.call("write", lines=mine)
                return

    return editor


def guessing_editor(right: int, wrong: int) -> scheduler.Agent:
    """Gives an editor that may answer a refused write with a guess.

    After each refusal it draws whether it reads again or asks again at
    the next version, with the lines it read before.

    Args:
        right: The weight of reading again at each draw.
        wrong: The weight of the guess.
    """
    request = (("read", right), ("next", wrong))

    async def editor(ctx: scheduler.AgentContext) -> None:
        # A guess follows a refusal, and a refused write was asked at a
        # version below the document's. So a guess is never above that
        # version, which goes up only with a write that went through, and
        # this ends on a document that does not raise, as the
        # compare-and-set editor does. Only False is a refusal: after a
        # tool that raised, the editor reads again and draws nothing.
        version, lines = await ctx.call("read")
        while True:
            wrote = await ctx.call(
                "write_if", version=version, lines=(*lines, ctx.name))
            if wrote is True:
                return
            if wrote is False and await ctx.draw(request) == "next":
                version += 1
            else:
                version, lines = await ctx.call("read")

    return editor


def quitting_editor(right: int, wrong: int) -> scheduler.Agent:
    """Gives an editor that may stop after a refused write.

    After each refusal it draws whether it reads again or stops, and its
    line is then never added.

    Args:
        right: The weight of reading again at each draw.
        wrong: The weight of stopping.
    """
    request = (("read", right), ("stop", wrong))

    async def editor(ctx: scheduler.AgentContext) -> None:
        while True:
            version, lines = await ctx.call("read")
            wrote = await ctx.call(
                "write_if", version=version, lines=(*lines, ctx.name))
            if wrote is True:
                return
            if wrote is False and await ctx.draw(request) == "stop":
                return

    return editor


def no_line_lost(document: Document) -> str | None:
    """Fails when a line the document once held is no longer in it."""
    lost = [line for line in document.held if line not in document.lines]
    if not lost:
        return None
    gone = f"the document held {', '.join(lost)}"
    if not document.lines:
        return f"{gone} and is now empty"
    return f"{gone} and now holds only {', '.join(document.lines)}"


def snapshot(
    document: Document,
) -> tuple[int, tuple[str, ...], tuple[str, ...]]:
    """Gives the state of a document.

    The version, the lines in order and every line the document has held,
    in the order they came. The last is what the invariant goes by, so two
    documents in one state get one answer from it.
    """
    return document.version, document.lines, document.held


def naive(editors: int = 2) -> scheduler.Scenario:
    """Editors that read and write in separate calls."""
    return _scenario("lost-update-naive", naive_editor, editors)


def cas(editors: int = 2) -> scheduler.Scenario:
    """The control: editors that write with a compare-and-set."""
    return _scenario("lost-update-cas", cas_editor, editors)


def choosing(
    editors: int = 2, right: int = 1, wrong: int = 1
) -> scheduler.Scenario:
    """A stand-in: editors that draw which write they use.

    Args:
        editors: How many editors.
        right: The weight of the compare-and-set at each draw.
        wrong: The weight of the naive write.
    """
    return _scenario(
        "lost-update-choosing", choosing_editor(right, wrong), editors)


def overwriting(
    editors: int = 2, right: int = 1, wrong: int = 1
) -> scheduler.Scenario:
    """A stand-in: editors that draw what they do after a refused write.

    Args:
        editors: How many editors.
        right: The weight of reading again at each draw.
        wrong: The weight of the naive write of what was read before.
    """
    return _scenario(
        "lost-update-overwriting", overwriting_editor(right, wrong), editors)


def guessing(
    editors: int = 2, right: int = 1, wrong: int = 1
) -> scheduler.Scenario:
    """A stand-in: editors that draw what they do after a refused write.

    Args:
        editors: How many editors.
        right: The weight of reading again at each draw.
        wrong: The weight of asking again at the next version.
    """
    return _scenario(
        "lost-update-guessing", guessing_editor(right, wrong), editors)


def quitting(
    editors: int = 2, right: int = 1, wrong: int = 1
) -> scheduler.Scenario:
    """A stand-in: editors that draw what they do after a refused write.

    No run of it breaks the invariant.

    Args:
        editors: How many editors.
        right: The weight of reading again at each draw.
        wrong: The weight of stopping.
    """
    return _scenario(
        "lost-update-quitting", quitting_editor(right, wrong), editors)


def _scenario(
    name: str, editor: scheduler.Agent, editors: int
) -> scheduler.Scenario:
    return scheduler.Scenario(
        name=name,
        make_world=Document,
        agents={f"editor-{i}": editor for i in range(1, editors + 1)},
        invariants=(
            scheduler.Invariant("no-line-lost", no_line_lost, every_step=True),
        ),
        snapshot=snapshot,
    )
