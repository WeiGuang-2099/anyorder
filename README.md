# anyorder

By [WeiGuang-2099](https://github.com/WeiGuang-2099).

A tester for concurrency bugs in multi-agent systems. When several agents
share state through tools, the result can depend on the order their tool
calls happen to run in. anyorder controls that order, searches for
an order that breaks an invariant, shrinks it, and reports it as a schedule
that replays the failure exactly.

## Status

Early. What works today:

* A deterministic scheduler. Agents are coroutines, every tool call is a
  scheduling point, and nothing reads the clock or starts a thread.
* Calls by value. Every argument and every result is taken at its call, so
  a trace holds each value as it was then, and an agent and its world
  share nothing but what a call carries.
* Draws. An agent can ask for a sample, such as a choice between outcomes
  with written weights, and the run's sampler gives it at once. A run is
  fixed by its schedule and its draws together.
* Seeded random search over schedules, with fresh draws for each seed.
* Exhaustive search over every schedule of a small scenario. A scenario
  that draws is searched under a table of draws, which gives an agent the
  same draw wherever it has seen and done the same.
* Replay of a recorded schedule and its draws. A run that leaves either is
  refused, not tolerated. Given the steps of the run it replays, a replay
  holds each call against its step before the call is made.
* Configurations. Where a run stands, the state of its world and what
  each agent that waits or draws has seen and done, is a value that a
  search can look up by.
* Shrinking of a failing schedule toward fewer context switches, then fewer
  agents. A run that drew is shrunk with the draws it made and no others.
* Trace files. A run is written as JSON lines, read back and replayed. A
  file that replays to another trace than it holds is refused.
* A serial-equivalence oracle. A run fails when it leaves its world in a
  state that no serial order of the agents leaves, whether or not it broke
  an invariant. Its verdict can be one more invariant of a scenario, so
  that such a failure is searched for, shrunk and written like any other.
* A check against a control. A scenario whose agents draw is held to the
  serial orders of its control, which does not draw: a run fails where it
  leaves a state that no serial order of the control leaves.
* Exact values. For a small scenario whose agents draw from written
  weights, the chance of a failing run is worked out as a fraction: under
  uniform random scheduling, with the agents one after another or in
  turn, under the scheduler that does the most harm of all that see what
  has happened so far, and under one that also knows every draw to come.
* Example scenarios, an oversell, a lost update and a write skew, each
  with a control that must pass. The write skew also has a fix that must
  fail.
* Stand-ins for a model on each example: scripted agents that draw what
  they do next, at each decision, between the control's way and a mistake.
  They choose the naive tool, or after a refused compare-and-set they
  overwrite, guess the next version or give up.

Agents are scripted Python for now. Model calls, fault injection and
adapters for agent frameworks are not built yet.

## Run

    pip install -e ".[test]"
    python -m pytest -q
    python -m anyorder

The last command searches the naive buyer scenario for a schedule that
oversells, shrinks it and prints the trace of the shrunk one:

    oversell-naive: violation found at seed 4
      2 orders placed against a stock of 1: buyer-2, buyer-1
    schedule: buyer-1 buyer-2 buyer-1 buyer-2 buyer-2 buyer-1
    shrunk from 4 context switches to 2
      2 orders placed against a stock of 1: buyer-1, buyer-2
    schedule: buyer-2 buyer-1 buyer-1 buyer-1 buyer-2 buyer-2
      1. buyer-2: read_stock() -> 1
      2. buyer-1: read_stock() -> 1
      3. buyer-1: write_stock(value=0) -> None
      4. buyer-1: place_order(buyer='buyer-1') -> None
      5. buyer-2: write_stock(value=0) -> None
      6. buyer-2: place_order(buyer='buyer-2') -> None

Both buyers read a stock of 1 before either writes, so both place an order.
Run one after the other, the same two buyers sell one unit. In the shrunk
schedule one buyer reads, the other runs to its end, and the one that read
finishes on what it read.

To keep the shrunk failure and replay it later:

    python -m anyorder --save oversell.jsonl
    python -m anyorder --replay oversell.jsonl

The first prints the same and also writes the shrunk run to a trace file,
in place of any file of that name. The second searches nothing. It runs
the schedule the file holds, checks every step and the violation against
the file, and prints:

    oversell-naive: the file replays to the same trace
      2 orders placed against a stock of 1: buyer-1, buyer-2
    schedule: buyer-2 buyer-1 buyer-1 buyer-1 buyer-2 buyer-2
      1. buyer-2: read_stock() -> 1
      2. buyer-1: read_stock() -> 1
      3. buyer-1: write_stock(value=0) -> None
      4. buyer-1: place_order(buyer='buyer-1') -> None
      5. buyer-2: write_stock(value=0) -> None
      6. buyer-2: place_order(buyer='buyer-2') -> None

A replay exits with 0 when the file replays, also when the run it holds
broke an invariant, where the search exits with 1 on a violation. A file
that cannot be read, is not a trace file or names a scenario the demo does
not know ends it with 2. A file that replays to another trace than it
holds ends it with an error that says where the two differ, at a step, at
the violation or in the number of steps, and the run is not printed.

A replay runs the scenario the file names. The demo knows these by name:

    oversell-naive
    oversell-atomic
    lost-update-naive
    lost-update-cas
    write-skew-naive
    write-skew-cas
    write-skew-atomic

It builds the oversell with a stock of 1 and 2 buyers, the lost update
with 2 editors and the write skew with 2 doctors. `oversell-atomic`,
`lost-update-cas` and `write-skew-atomic` are the controls. A file names
its scenario and nothing else of it. A file of a scenario built with other
numbers is replayed on the build above, and where its run differs it ends
the demo with the error of a file that replays to another trace.

The search runs the first of them. To search another, name it:

    python -m anyorder --scenario lost-update-naive

The search of a control finds no violation and exits with 0. `--save`
then writes no file, and a file of that name is left as it was.
`--scenario` is not taken together with `--replay`, whose file names its
scenario.

`write-skew-cas` is not a control but a fix that fails. Its search finds
the failure of `write-skew-naive` again and exits with 1:

    write-skew-cas: violation found at seed 4
      nobody is on call
    schedule: doctor-1 doctor-2 doctor-1 doctor-2
    shrunk from 3 context switches to 2
      nobody is on call
    schedule: doctor-2 doctor-1 doctor-1 doctor-2
      1. doctor-2: read() -> (('doctor-1', 0, True), ('doctor-2', 0, True))
      2. doctor-1: read() -> (('doctor-1', 0, True), ('doctor-2', 0, True))
      3. doctor-1: leave_if(person='doctor-1', version=0) -> True
      4. doctor-2: leave_if(person='doctor-2', version=0) -> True

Each doctor leaves if its own entry still has the version it read. Both
entries do, so both writes go through.

## How it works

* An agent reaches its world only through `AgentContext.call`. Each call
  suspends the agent and hands the scheduler one pending tool call.
* The scheduler holds one pending call per unfinished agent and asks a
  policy which runs next. The list of chosen agent names is the schedule.
  Agents are started in name order, whatever order a scenario lists them
  in.
* A policy is shown the run as it stands, as a `Moment`: the agents that
  wait, the call each of them waits to make, every step and draw so far,
  the first violation so far and, where the scenario has a snapshot, the
  state of the world. A sampler is shown the same at a draw, and which
  agent draws. The moment shows the run when it is looked at and costs
  nothing until then.
* A call is by value. An argument is taken when the agent awaits the call
  and a result when the tool returns. The tool, the agent and the trace
  each get a copy of their own of every list and dict in it, at any depth,
  and share what cannot change, such as a string or a tuple of numbers.
* An agent draws through `AgentContext.draw`. It asks for one sample, and
  the sampler that the run was given answers at once. A draw is not a
  scheduling point: no other agent acts between a draw and what its agent
  does next. What was asked for and what was given are taken by value, as
  the arguments and the result of a call are, and the run keeps every
  draw with the number of steps that ran before it.
* `explore.explore` runs one random schedule per seed until an invariant
  fails. Agents that draw are given fresh draws for each seed, from a
  seeded sampler whose stream is apart from the one that picks the
  schedule. It replays the failing schedule with its draws and checks that
  the trace is the same before returning it.
* `explore.exhaust` runs every complete schedule of a scenario, depth
  first, and replays each run before yielding it. Given a sampler, it runs
  a scenario that draws, and refuses a sampler that gives an agent two
  draws where it has seen and done the same.
* `explore.replay` runs a scenario under a given schedule and gives the
  draws it is given back to the agents that made them, in order. The
  schedule is the names of the agents or the steps of the run that is
  replayed. Given the steps, each call is held against its step when the
  policy chooses, tool and arguments, and a run that would make another
  call ends before it makes it. The searches and the oracle replay from
  steps.
* `configuration.local_history` gives what an agent has done and been
  given so far, its own calls and draws in order. `configuration.at`
  gives the configuration a run stands at: the state of the world and the
  local history of every agent that still waits and, at a draw, of the
  agent that draws. Two runs at one configuration go on alike under the
  same choices and draws. A value in a history is held by `values.key`,
  which tells True from 1 as a trace file does and keeps the order of a
  dict's keys. The state is whatever the snapshot gives.
* `configuration.TableSampler` holds one draw for each agent, local
  history and request, made from its seed and that place alone. Under one
  table the agents are a program with no chance left in it, so every
  schedule can be run, and all of them need no more draws than there are
  places.
* `shrink.shrink` looks for a smaller failure of the same invariant: fewer
  context switches before the invariant breaks, then fewer agents among
  the steps up to there. It moves steps of the failing schedule, runs each
  candidate, and replays the one it keeps before going on from it. The
  draws of the failing run are held, each at the place it was made at: its
  agent, what the agent had seen and done, and what it asked to draw from.
  A candidate is given those, and one that brings an agent to a place with
  no draw is dropped and counted.
* `tracefile.dumps` gives a run as the text of a trace file: JSON lines,
  one that names the format, its version and the scenario, one for each
  step with its agent, its call and the result, one for each draw, where
  it was made, with its agent, what it asked for and what it was given,
  and one with the violation. It reads the text back and replays it
  before it returns it. `tracefile.loads` reads such a text, of the
  version that is written or of the one before it, which has no draws.
  `tracefile.replay` runs the schedule it holds, gives each draw back to
  its agent and refuses the file unless every step, every draw and the
  violation come out as the file holds them.
* `oracle.serial_outcomes` runs every serial order of a scenario's agents,
  each agent making all its calls before the next makes one, and keeps the
  state each order leaves its world in, as the scenario's snapshot gives
  it.
  `oracle.judge` takes those outcomes and a run. It replays the run to
  look at its world and names the serial orders that end in the same
  state. With none the run failed, and it is replayed once more before
  that is reported: both replays must end in the same state.
  `oracle.judged` gives a scenario back with one more invariant, asked at
  the end and after its own: the state the run left is the outcome of
  some serial order. A failure that only the oracle sees is then a broken
  invariant: `explore.explore` finds it, the violation says what the run
  left, `shrink.shrink` shrinks it and a trace file holds it. The agents
  of that scenario act as they did, and a run ends with an error where
  one of them asks for a draw.
  `oracle.held_to` takes a scenario and its control and gives the
  scenario back with another invariant of the end: the state the run left
  is the outcome of some serial order of the control. The agents are the
  scenario's own and may draw: the serial orders that are run are the
  control's.
* `solve` works out the chance of a failing run as an exact fraction, for
  a scenario whose agents draw from written distributions. A failure is a
  broken invariant. `solve.uniform` gives it under a uniform choice among
  the waiting agents at every step, which is what a seeded search does,
  `solve.serial` with the agents one after another in a given order, and
  `solve.round_robin` with one call each in turn, in name order.
  `solve.adaptive` gives the largest chance that any scheduler reaches
  that sees everything so far and no draw to come, with one failing run,
  replayed before it is returned. `solve.clairvoyant` gives the chance,
  over the tables of draws, that some schedule fails: what a scheduler
  reaches that also knows every draw to come.
  An agent cannot be copied in the middle of a run, so the solver reaches
  a point by running again: one run for each choice and each outcome of a
  draw, its start replayed from the steps and draws of the run before.
  Every run that is made goes to its end. `solve.uniform`,
  `solve.adaptive` and `solve.clairvoyant` try every choice, also once a
  schedule has failed, so whatever ends a run under a schedule, such as a
  call to a tool the world lacks, ends those three as it ends an
  exhaustive search. `solve.serial` and `solve.round_robin` follow one
  schedule each and meet only what ends a run under it. The clairvoyant
  value is worked out one table at a time, and its search starts again
  from the first step at each place a table lacks. What follows a
  configuration is worked out once and looked up after that, by the
  state of the world as `values.key` writes it, the local histories and
  whether an invariant has broken on the way. With `lookup=False` every
  run of a search is made. `solve.serial` and `solve.round_robin` look
  nothing up.

Seeds find schedules and draws. The schedule, with the draws, is what a
failure is stored and reported as.

## Writing a scenario

A scenario is a world (any object whose public methods are the tools), a set
of agents by name, and invariants. The name of an agent and the name of a
tool are strings and nothing more. Each invariant has a name and says whether it
must hold from the start and after every step, or only once every agent has
finished. Every scenario with a bug has a control that differs only in the
fix. The examples are in `anyorder/scenarios`:

* `oversell.py`: buyers of limited stock. The naive buyer reads the stock
  and writes it back one lower in separate calls, so two buyers can both
  take the last unit. The control checks and decrements in one call.
* `lost_update.py`: editors that each add a line to one document. The
  naive editor reads the lines and writes them back with its own, so when
  two read the same lines the second write drops the line of the first.
  The control writes with a compare-and-set on the version it read, and
  reads again when that write is refused.
* `write_skew.py`: doctors on a rota, where one must stay on call. The
  naive doctor reads the rota and, if another doctor is on call, takes
  itself off call in a second call, so two doctors can each see the other
  on call and both leave. A compare-and-set on the doctor's own entry is a
  fix that fails: the doctors write different entries, so no write is
  refused. The control looks at the other entries and writes its own in
  one call.

Each example also has a stand-in for a model, the lost update four. A
stand-in is a scripted agent that draws what it does next from two ways
with a weight each, the control's way first and a mistake second. It
draws at each decision, after the result that the decision goes by, as a
model answers after each tool result. The builders take the two weights
as `right` and `wrong`.

* `lost_update.choosing`: an editor that draws its write after each read,
  the compare-and-set or the naive write. `lost_update.overwriting`,
  `lost_update.guessing` and `lost_update.quitting` write with the
  compare-and-set and draw after a refusal. Each reads again or makes its
  mistake: the first stores the lines it had read, with its own line
  added, by the naive write, the second asks again at the next version
  with those lines, and the third stops.
* `oversell.choosing`: a buyer that reads the stock and, if any is left,
  draws the reserve call or the naive pair of calls.
* `write_skew.choosing`: a doctor that reads the rota and, if it may
  leave, draws the call that looks at the others or the naive call.

The control of a stand-in is the control of its example. An editor that
stops after a refusal loses no line and breaks no invariant, so its
failures are those of `oracle.held_to` with the control.

A tool takes and returns the values a call carries: None, booleans,
integers, finite floats, strings, lists, tuples, dicts with string keys
and tool errors. It may return a list of its own, since the caller gets a
copy. A tuple of strings and numbers is cheaper: nothing in it can change,
so none of it is copied.

An agent that acts by chance draws, and does not use randomness of its
own, which no replay could give back:

    async def buyer(ctx):
        if await ctx.draw((("buy", 1), ("leave", 3))) == "buy":
            await ctx.call("reserve", buyer=ctx.name)

What it draws from is a written distribution: pairs of an outcome and a
weight, each weight a positive integer, so that every chance is an exact
fraction. This buyer of the oversell's world buys one time in four.
`explore.explore` draws from a written distribution with a seeded sampler,
and `scheduler.run` takes any sampler, which may read what an agent asks
for in another way.

An invariant's check is asked about the world alone. One that kept a
memory of its own would carry it from one run into the next, and a replay
could then come out otherwise. A rule about the past needs a world that
keeps that past: the document of the lost update keeps every line it has
held, so that its invariant can ask whether one of them is gone.

For the serial-equivalence oracle a scenario also needs a snapshot, such
as `oversell.snapshot` or `lost_update.snapshot`, which the scenario holds
as its `snapshot`. It gives the state of a world as a value that can be
hashed and that is equal for two worlds in the same state, such as a tuple
of numbers and strings, and so says what counts as ending the same. It
must say everything of the world that a later call or a later check can
go by. The solver needs one as well where it looks runs up, which it does
unless it is told `lookup=False`, and there the state must be made of
values a call carries. A scenario that is never asked for the state of
its world needs none.

## Limits

* A run goes on to its end after an invariant fails, and keeps only the
  first violation.
* A tool that raises does not end the run. Its agent gets the error's
  class name and text as the result of the call, and may ignore it. That
  result is true, so an agent that reads a result by truth takes an error
  for a yes. A call with the wrong arguments is such an error. A call to a
  tool the world lacks still ends the run, and so does an interrupt or one
  of the scheduler's own errors raised inside a tool.
* A call carries None, booleans, integers, finite floats, strings, lists,
  tuples, dicts with string keys and tool errors, each of exactly that
  type. A call with any other value among its arguments, such as a set,
  bytes, a dataclass, an enum or a NaN, ends the run with an error when
  the agent awaits it, before its tool runs. A tool that returns one ends
  the run after it ran. Neither error is handed to the agent. A search, a
  shrink, the oracle or the replay of a file that meets such a call under
  a schedule ends with that error, which names no schedule, and a failure
  that was found before it is not reported. A draw is held to the same in
  what it asks for and in what it is given, and an error of a sampler
  ends the run as well: unlike a tool's, it is never handed to the agent.
  So does the name of an agent or of a tool that is not a string and
  nothing more, such as an instance of a subclass of str, and so does a
  policy that chooses such a name.
* The seeded sampler makes its draws from one stream, in the order they
  are asked for. So what an agent draws depends on the draws made before
  it, by any agent, and the same seed can give an agent another sample
  under another schedule where it has seen and done the same. The table
  sampler does not, and an exhaustive search of a scenario that draws
  takes one: it refuses a sampler that gives an agent two draws at one
  place, by the place or because the run cannot follow the start of its
  schedule. The serial-equivalence oracle does not take a scenario whose
  agents draw yet: `oracle.judge` refuses a run that made draws before it
  runs anything, `oracle.serial_outcomes` ends with an error at the first
  draw, and so does a run of a scenario that `oracle.judged` gave, also
  where no serial order comes to that draw.
* A run that drew is shrunk within its own draws. No draw is made for a
  candidate, so one that brings an agent to a place where the found run
  made no draw is dropped, also where it had already broken the invariant
  with a smaller size before it came there. The shrunk run is at best the
  smallest failure among the runs that those draws allow, and those are
  few where an agent draws after each thing it reads. Any other error
  under a candidate ends the search.
* A table sampler seeds a generator for every draw it has not made yet,
  with the local history of the agent written out, which costs far more
  than a draw of the seeded sampler. And at every draw, held or not, it
  reads the agent's history off the run so far. A place that holds an
  integer too long for Python to write as text has no draw in a table,
  and the run ends there. A table is not built with such a seed.
* A moment shows a run when it is looked at. A policy that holds on to it
  sees the run move on. The steps and the draws it gives are the run's
  own records and must not be changed, where the calls it gives are
  copies.
* A configuration is as good as the snapshot of its scenario. A snapshot
  that leaves out something a later call or check goes by makes two runs
  stand at one configuration and go on otherwise, and nothing here tells.
  The tests ask it of the three examples: over every schedule, runs at
  one configuration make the same steps from there and break the same
  invariant as many steps on. A state is held as Python compares, which
  takes True, 1 and 1.0 for equal: a snapshot that gives a value a tool
  can hand back must keep those apart, as `values.key` does. A
  configuration does not say whether an invariant broke on the way, which
  the moment does.
* A replay gives a draw back as it was recorded and does not ask whether a
  sampler could have given it. A trace file that holds a draw of 1 where
  the outcomes are True and False replays, if the run that comes of the 1
  is the run the file holds.
* An agent that goes on drawing and never calls a tool never lets its run
  end. Nothing bounds a run.
* A call is by value. A tool that fills a list it was given hands nothing
  back through it, and a list that is used as a handle is another object
  on the other side. The copies are made at every call: a large list or
  dict costs time whenever a call carries it, and a tuple of strings and
  numbers costs a look.
* A part that a value holds twice, as in `[part, part]`, is taken once for
  each place: a list is copied twice, and a tuple that needs no copy is
  looked through twice. So a value nested that way can take time that
  doubles with every level. Nothing bounds the size of a value.
* The nesting of a value is bounded: none is nested deeper than a line of
  a trace file lets it be. Taking a value near that bound needs about a
  hundred calls of Python's stack, and twice as many before Python 3.12,
  so a run that is started from deep inside other calls can end in a
  RecursionError where a shallower value would run. The key of such a
  value, which a table sampler, a configuration and the shrinker of a run
  that drew make, needs about two hundred under every Python. Before
  Python 3.12 a table sampler, and whatever looks a configuration up,
  needs up to about a hundred more for a dict nested that deep: writing a
  place out and comparing two keys count there as well.
* Agents that share an object outside every call, such as a list both
  were built with, still share it. The scheduler sees calls and nothing
  else.
* Search is uniform random or exhaustive. Neither prunes equivalent
  schedules. The solver alone works out once what follows a
  configuration.
* Shrinking ends at a failure that none of its moves makes smaller. That
  is not always the smallest one. The tests compare it with exhaustive
  search: for the sizes of the three examples that they cover, it reaches
  the smallest failure from every failing schedule, and they hold small
  scenarios where it ends above the smallest. A candidate that breaks
  another invariant before the one being shrunk is passed over.
* Exhaustive search has no bound. Every agent must finish under every
  schedule, and the number of schedules can grow exponentially with the
  number of calls and factorially with the number of agents.
* Shrinking has no bound either: every agent must finish under every
  candidate. Once a candidate's order runs out, the first waiting agent by
  name runs, so an agent that waits for another by trying again, as for a
  lock, can keep a candidate from ending although the given failure ended.
* The control of the lost update tries again after a refused write, and
  still ends under every schedule: it reads again first, a write is
  refused only when another editor's went through since the read, and each
  editor's goes through once. An editor that made the same refused call
  again would never end, and nothing here would cut its run. Nor would the
  control end on a document whose compare-and-set raised every time: only
  True is a write that went through to it, and it tries again.
* The invariant of the lost update, that no line the document once held is
  gone, knows a line by its text. It is a rule for editors that only add
  lines, each a line of its own: two that add the same text can lose an
  update that it does not see. Nor does it see an editor that stops after
  a refused write, which loses no line and never adds its own. The
  serial-equivalence oracle sees both where the editors do not draw, and
  `oracle.held_to` sees the stand-in that may stop, which draws.
* The write skew reads the whole rota in one call, so it does not show a
  doctor that reads the entries one at a time. No compare-and-set is
  refused in it, so what its compare-and-set doctor does after a refusal
  is seen only in tests, on rotas that somebody else writes. Like the
  control of the lost update, that doctor, when it may leave, would ask
  again without end on a rota whose compare-and-set raised every time.
  The control of the write skew passes the serial-equivalence oracle
  whatever its tool does: each of its doctors makes one call, so every
  schedule is a serial order. What it does is checked by a test that
  counts the doctors that leave.
* The serial-equivalence oracle compares the state a run leaves and
  nothing else. What an agent read or was told is not compared, so a read
  that no serial order gives is seen only where a tool call wrote what
  came of it to the world. A failure that the serial orders share is not
  seen at all: that takes an invariant.
* A failure that only the oracle sees is searched for and shrunk through
  `oracle.judged`, for a scenario whose agents do not draw: a run of the
  scenario it gives ends with an error at a draw, since the oracle does
  not judge a run that drew and its check sees the world alone. A shrunk
  run breaks the same check and can leave another state that no serial
  order leaves than the run it came from: its violation says which. A
  trace file of such a run replays on the scenario that `oracle.judged`
  gave, and not on the one it was made from. A run that also breaks an
  invariant of the scenario is reported for that one. The demo searches
  the scenarios as they are, with no such check. The oracle has no bound
  either: it runs the n! serial orders of n agents, each twice, and every
  agent must finish in each of them.
* An exact value is the scenario's only if every run ends. The solver
  follows a run for a number of choices and draws, `solve.LIMIT` unless
  it is told another, and past that it refuses and gives no value. With
  runs looked up, that holds the runs that are made: a run is followed
  no further than a configuration that is known, so a long run that
  comes to one is not counted, and whether it is refused goes by which
  run the search made first. The search is one call of Python's stack
  deep for each choice and draw of a run, so a number near Python's
  recursion limit ends in a RecursionError.
* With runs looked up, an exact value rests on the snapshot. A snapshot
  that leaves out something a later call or check goes by makes two runs
  one that are not, and the solver then gives another value with no
  error. Solving again with `lookup=False` is the check: it needs no
  snapshot and makes every run. A scenario with no snapshot is solved
  only so, and so is one whose snapshot gives a state that no call
  carries, such as a frozenset.
* The solver replays the start of every run, which probes whether a
  scenario is the same twice and does not prove it: a check at the end
  that is not the same twice is not seen. The clairvoyant search makes
  other runs than the others, and it starts again at each place a table
  lacks and holds no run against the one before across such a place. So
  a scenario that the other values refuse can get a value from it, and
  one that draws from something else in every run ends it in a
  RecursionError.
* The solver's work grows with the number of schedules times the outcomes
  of the draws, or with the number of configurations where runs are
  looked up. The clairvoyant value takes the tables of draws apart place
  by place and tries every schedule under each, which can grow with the
  product of the outcomes over the places. Nothing is promised of
  either.
* Round robin goes by the names of the agents: the same agents under other
  names take their turns in another order and can have another value.
  The value of a serial order is a failure rate over fresh draws, and not
  the oracle's serial orders, which are held against one run.
* The failing run that comes with the adaptive value is one way to fail,
  the first the search met. The scheduler that reaches the value is not
  returned.
* Replaying a run checks that it gives the same trace twice. That probes
  whether a scenario is deterministic and does not prove it.
* A trace file holds the values a call carries, but for two: a string that
  holds a surrogate, and an integer too long for Python to write as text.
  A call and a draw carry both, and a run with either is not written.
* A trace file of version 1 was written when a trace kept its values by
  reference, so that a list changed after its call was written with its
  final content. Such a file is still read. It replays where its run did
  not rest on a value being shared: none was changed after its call, and
  neither an agent nor a tool went by a list that the other still held.
* A trace file names its scenario and not what the scenario was built
  with, such as the stock or the number of editors. Whoever replays it
  brings the scenario, and the demo brings the build it knows by that
  name. The replay tells a wrong one only where its run of the schedule is
  written differently: a scenario built with other numbers that gives the
  same trace replays the file.
* A trace file is checked against a run of its schedule once that run is
  over, not call by call. A scenario that is not the file's can make
  every call of the schedule before it is refused. A replay from the
  steps of a run in memory is checked call by call, for the tool and the
  arguments as Python compares them. `explore.replay` holds no result
  against a step: whoever replays, as the searches and the oracle do,
  holds the run it gets against the run it replayed once it is over.
* A tool's error is kept as the text Python gives it. That text can
  differ between versions of Python, and then a file that holds one does
  not replay on the other version.
* A stand-in is a script with two ways at each decision and weights that
  whoever builds it gives. It is no model, and its values say nothing of
  one. A weight that is no positive integer is refused where the first
  draw is made, and not when the scenario is built.
* The stand-ins use the tools the examples have. Only the lost update
  has a compare-and-set that is refused: a reserve that gets nothing and a
  doctor that is declined end their agent. So only that example has
  stand-ins that act after a refusal. A refusal is the tool's False, and
  an error of the tool is none: after it an editor that draws after a
  refusal reads again and draws nothing, as the control does, and like
  the control it does not end on a compare-and-set that raises every
  time. The editor that chooses its write draws again after that read,
  and ends once it draws the naive write. An editor that stops after a
  refusal and one that takes the refused write for done make the same
  calls, and one stand-in stands for both. The stand-in of the write skew
  takes the one call that looks at the others for the right way. None
  makes the same refused call again, and nothing bounds a run: every
  stand-in ends because its world lets it.
* `oracle.held_to` is not the serial-equivalence oracle, which goes by
  the serial orders of the scenario's own agents. Agents that leave
  another state than their control when they run one after another fail
  the check in a serial order, and such a failure says nothing of a
  schedule. They can also pass it under a schedule that happens to leave
  a state of the control. As with `oracle.judged`, a shrunk run breaks
  the same check and can leave another state than the run it came from.
  The check asks the scenario's own snapshot at the end of a run that
  broke nothing before, and a scenario held twice has two checks of one
  name. The stand-ins leave what their controls leave in every serial
  order, whatever they draw, which a test asks of each. The two scenarios
  must differ in their agents only, which is not checked. The demo
  searches and replays no stand-in.
* Where agents draw at each decision, the value of the scheduler that
  knows every draw to come counts the places at which one wrong draw is
  enough, and those grow fast with the number of agents. `solve.clairvoyant`
  tries every schedule under every table, which for three such editors
  is more runs than a test can wait for. So no test asks it for that
  value, or for that of three doctors.
* The example worlds are synthetic. Nothing here has been run against a
  real agent framework or a real model.

## License

MIT. See [LICENSE](LICENSE).
