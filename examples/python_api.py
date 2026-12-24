"""Simulated arithmetic eval using the public Python API.

Both "models" below are simulated: no network calls are made. Each case decides
whether the simulated model is right from a deterministic per-case seed, and a short
sleep stands in for real latency.
"""

import asyncio
import random

from evalbrake import Case, Gate, Metric, Outcome, run_gate

COST_USD = 0.01


def make_cases(count: int = 400) -> list[Case]:
    cases = []
    for i in range(count):
        a, b = i % 20, (i * 7) % 20
        cases.append(Case(str(i), {"a": a, "b": b}, expected=str(a + b)))
    return cases


async def simulated_model(case: Case, accuracy: float, label: str) -> Outcome:
    rng = random.Random(f"{label}:{case.id}")
    delay = rng.uniform(0.001, 0.004)
    await asyncio.sleep(delay)
    a, b = case.input["a"], case.input["b"]
    answer = a + b if rng.random() < accuracy else a + b + 1
    score = 1.0 if str(answer) == case.expected else 0.0
    return Outcome({"accuracy": score}, str(answer), COST_USD, delay)


async def baseline(case: Case) -> Outcome:
    return await simulated_model(case, 0.90, "baseline")


async def candidate(case: Case) -> Outcome:
    return await simulated_model(case, 0.75, "candidate")


async def main() -> None:
    cases = make_cases()
    gate = Gate([Metric("accuracy", margin=0.02)], len(cases), alpha=0.05)
    result = await run_gate(cases, baseline, candidate, gate, seed=0)
    state = gate.metrics[0].state()
    full_cost = len(cases) * 2 * COST_USD
    saved = full_cost - result.cost_usd
    print(f"Verdict: {result.verdict}")
    print(f"Cases used: {len(result.committed)} of {len(cases)}")
    print(f"90% interval for difference: {state.ci_low:.3f} to {state.ci_high:.3f}")
    print(f"Cost: ${result.cost_usd:.2f} of ${full_cost:.2f}; saved ${saved:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
