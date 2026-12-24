"""Concurrent execution that does not break the statistics.

Eval calls run concurrently, and cases that finish quickly are not a random sample:
an agent that solves a task stops early, one that is lost keeps going until it times
out. Feeding results to the gate in *completion* order therefore feeds it a biased
sample. The runner shuffles the suite once, dispatches in that order, and commits
results to the gate in that same order, holding early finishers in a buffer until
their turn comes.

The price is some waste: calls in flight when the verdict lands are cancelled.
``lookahead`` bounds it.

For the estimand "reruns" the order is a sequence of random draws with replacement
instead of a shuffle; everything else is the same.
"""

from __future__ import annotations

import asyncio
import random
import secrets
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

from .gate import Gate, Verdict
from .models import Case, Evaluate, Outcome


class CaseError(RuntimeError):
    """A case produced no trustworthy outcome, so no valid verdict is possible.

    Skipping it would be worse than stopping: cases that crash are rarely a random
    sample either.
    """

    def __init__(self, case_id: str, cause: BaseException) -> None:
        super().__init__(f"case {case_id!r} failed to evaluate: {cause!r}")
        self.case_id = case_id


class RunsExhausted(RuntimeError):
    """A case was drawn again but no unused recorded run of it is left.

    Ends a comparison without a verdict. Reusing a run would break the guarantee;
    stopping does not.
    """


@dataclass(frozen=True)
class PairedOutcome:
    case: Case
    baseline: Outcome
    candidate: Outcome


@dataclass
class RunResult:
    verdict: Verdict
    seed: int
    suite_size: int
    committed: list[PairedOutcome] = field(default_factory=list)
    dispatched: int = 0
    discarded_cost_usd: float = 0.0
    elapsed_s: float = 0.0
    stop_reason: str = ""

    @property
    def cost_usd(self) -> float:
        """Money spent by this run. Cached outcomes were paid for earlier."""
        paid = (o for p in self.committed for o in (p.baseline, p.candidate) if not o.cached)
        return sum(o.cost_usd for o in paid) + self.discarded_cost_usd


def draw_with_replacement(cases: Sequence[Case], count: int, seed: int) -> list[Case]:
    """``count`` uniform draws, each marked with how often the case came up before.

    A larger count continues the same sequence, so an undecided comparison can be resumed.
    """
    rng = random.Random(seed)
    seen: Counter[str] = Counter()
    order = []
    for _ in range(count):
        case = cases[rng.randrange(len(cases))]
        order.append(replace(case, run=seen[case.id]))
        seen[case.id] += 1
    return order


async def run_gate(
    cases: Sequence[Case],
    baseline: Evaluate,
    candidate: Evaluate,
    gate: Gate,
    *,
    concurrency: int = 8,
    lookahead: int | None = None,
    seed: int | None = None,
    budget_usd: float | None = None,
    on_commit: Callable[[PairedOutcome], None] | None = None,
) -> RunResult:
    """Evaluate ``cases`` in random order until ``gate`` reaches a verdict.

    If the gate's estimand is "reruns", cases are drawn with replacement up to
    ``gate.limit`` times. ``Case.run`` then counts the draws of that case, and both
    evaluators must really run again for each new value: a cached or seeded repeat of an
    old answer breaks the guarantee.

    Args:
        concurrency: cases evaluated at the same time.
        lookahead: how far past the oldest unfinished case to dispatch. Larger keeps
            workers busy behind a slow case, smaller wastes less at the end.
        seed: order of the suite. Leave unset: a fresh order per run is what the
            guarantee rests on. It is recorded so any run can be reproduced.
        budget_usd: stop with INCONCLUSIVE once this much has been spent. The
            confidence interval stays valid, since stopping rules do not affect it.
    """
    if gate.n:
        raise ValueError("the gate has already seen data")
    if len(cases) != gate.suite_size:
        raise ValueError(f"gate expects {gate.suite_size} cases, got {len(cases)}")
    if len({c.id for c in cases}) != len(cases):
        raise ValueError("case ids must be unique")
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    lookahead = 2 * concurrency if lookahead is None else lookahead
    if lookahead < concurrency:
        raise ValueError("lookahead must be at least the concurrency")

    seed = secrets.randbits(32) if seed is None else seed
    if gate.estimand == "reruns":
        order = draw_with_replacement(cases, gate.limit, seed)
    else:
        order = list(cases)
        random.Random(seed).shuffle(order)

    workers = asyncio.Semaphore(concurrency)

    async def evaluate(case: Case) -> PairedOutcome:
        async with workers:
            async with asyncio.TaskGroup() as both:
                b = both.create_task(baseline(case))
                c = both.create_task(candidate(case))
            return PairedOutcome(case, b.result(), c.result())

    result = RunResult(Verdict.RUNNING, seed, len(cases))
    started = time.perf_counter()
    window: list[asyncio.Task[PairedOutcome]] = []
    try:
        while gate.verdict is Verdict.RUNNING:
            while len(window) < lookahead and result.dispatched < len(order):
                window.append(asyncio.create_task(evaluate(order[result.dispatched])))
                result.dispatched += 1
            head = window[0]
            try:
                paired = await head
            except Exception as error:
                window.pop(0)
                cause = error
                while isinstance(cause, ExceptionGroup):  # one per level of concurrency
                    cause = cause.exceptions[0]
                if isinstance(cause, RunsExhausted):
                    result.verdict = Verdict.INCONCLUSIVE
                    result.stop_reason = str(cause)
                    break
                raise CaseError(order[len(result.committed)].id, cause) from error
            window.pop(0)
            gate.observe(paired.baseline.scores, paired.candidate.scores)
            result.committed.append(paired)
            if on_commit:
                on_commit(paired)
            if budget_usd is not None and gate.verdict is Verdict.RUNNING:
                buffered = _finished_cost(window)
                if result.cost_usd + buffered >= budget_usd:
                    result.verdict = Verdict.INCONCLUSIVE
                    result.stop_reason = f"budget of ${budget_usd:g} reached"
                    break
    finally:
        result.discarded_cost_usd = _finished_cost(window)
        for task in window:
            task.cancel()
        await asyncio.gather(*window, return_exceptions=True)
        result.elapsed_s = time.perf_counter() - started

    if not result.stop_reason:
        result.verdict = gate.verdict
        if gate.estimand == "reruns":
            undecided = gate.verdict is Verdict.INCONCLUSIVE
            result.stop_reason = (
                f"limit of {gate.limit} pairs reached" if undecided else "verdict proven"
            )
        else:
            everything = len(result.committed) == len(order)
            result.stop_reason = "suite exhausted" if everything else "verdict proven"
    return result


def _finished_cost(tasks: Sequence[asyncio.Task[PairedOutcome]]) -> float:
    """Cost of outcomes that were paid for but not (yet) used."""
    done = [t.result() for t in tasks if t.done() and not t.cancelled() and not t.exception()]
    return sum(o.cost_usd for p in done for o in (p.baseline, p.candidate) if not o.cached)
