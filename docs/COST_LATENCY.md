# Cost and Latency (SCOPE Part 4)

*Measured on 2026-12-03 from the traces of two runs of the three mock applications (`python -m underwriting run`). Every number below comes from those traces; none is estimated.*

## Verdict

- **Real-time (a customer waiting in an online quote flow): not acceptable.**
  - Every case took 11.0–18.8 s end to end (mean 13.0 s), which is 2.2–3.8× the 5 s budget.
  - The four agents must run one after another, because each needs the previous agent's output.
  - Even the fastest single step (2.0 s) uses 40% of the budget.
- **Overnight batch: acceptable.**
  - A case costs $0.046–$0.078 (mean $0.063), about a quarter of the $0.25 budget.
  - 10,000 cases take about 36 hours one at a time. Five workers in parallel finish them within the 8-hour window, or seven at the slowest case observed.
  - That load needs about 84,000 tokens and 83 requests per minute.

## How the numbers were measured

- **Source:** the trace each run prints (see screenshot 5).
  - Each LLM span carries the token counts the Azure API reported for that call.
  - `cost.py` prices each call.
  - A case's latency is its case span's duration, from the start of intake to the end of recommendation.
- **Price:** GPT-6 Astra, US Data Zone Standard, short context (the deployment's type): $11.00 input, $1.10 cached input, $13.75 cache write and $55.00 output per 1M tokens. Source: Microsoft's GA announcement, checked 2026-12-03.
- **Formula, per call:**

  ```
  cost = (input − cached − cache_write) × input rate
       + cached × cached rate + cache_write × cache-write rate + output × output rate
  ```
- **Runs:**
  - Run 1, `20261203T211944Z`: the day's first run, so nothing was in the prompt cache.
  - Run 2, `20261203T212323Z`: four minutes later.
  - In both, every step succeeded on its first attempt with deployment `gpt-6-astra`; no retry or fallback was needed.

## Per case

| Run | Case | Decision | Latency | Input tokens (cached) | Output tokens | Cost |
|---|---|---|---:|---:|---:|---:|
| 1 | APP-1001 | approve | 11.4 s | 3,344 (0) | 373 | $0.0603 |
| 1 | APP-1002 | deny | 18.8 s | 3,537 (0) | 477 | $0.0681 |
| 1 | APP-1003 | refer | 12.9 s | 3,795 (0) | 556 | $0.0784 |
| 2 | APP-1001 | approve | 11.0 s | 3,345 (1,094) | 371 | $0.0464 |
| 2 | APP-1002 | deny | 12.1 s | 3,603 (1,089) | 504 | $0.0595 |
| 2 | APP-1003 | refer | 11.8 s | 3,767 (1,083) | 526 | $0.0626 |
| | **Mean** | | **13.0 s** | **3,565** | **468** | **$0.0625** |

All six runs reached the expected decision. APP-1002's 18.8 s in run 1 came from two slow calls, intake at 5.7 s and recommendation at 7.0 s. The same case took 12.1 s four minutes later.

## Per agent

Means over the six case runs:

| Agent | Latency, mean (range) | Share of case time | Input tokens | Output tokens | Cost |
|---|---:|---:|---:|---:|---:|
| intake | 3.3 s (2.6–5.7) | 25% | 1,092 | 131 | $0.0153 |
| enrichment | 2.2 s (2.0–2.8) | 17% | 540 | 75 | $0.0100 |
| risk scoring | 3.8 s (3.0–4.8) | 29% | 926 | 170 | $0.0195 |
| recommendation | 3.6 s (2.7–7.0) | 28% | 1,008 | 92 | $0.0176 |

No single agent dominates. The time is spread over four sequential calls of 2–7 s each, so tuning one step can't bring a case under 5 s.

## Why not real-time

- **The budget is out of reach:**
  - Even halving every call would leave about 6.5 s per case.
  - The steps can't run in parallel: enrichment needs intake's license number, risk scoring needs both, and recommendation needs all three.
- **Failures make it worse:** a step whose providers keep timing out holds the case for up to about 6 minutes before it is referred (DESIGN.md section 13: 3 attempts × 2 providers × 60 s, plus backoff). A waiting customer can't absorb that; a batch job can.
- **What would change the verdict:**
  - **Fewer calls:** one LLM call instead of four, which gives up the per-step guardrails and the per-agent audit trail.
  - **A much faster model for some steps:** `node_specs` already accepts a different LLM per step, and the same traces would measure the effect.
  - **An asynchronous quote flow:** the simpler product answer is "we'll email your quote in a minute", which turns each quote into a small batch job.

## Why batch works

- **Cost:**
  - The mean of $0.0625 is 75% under budget; the most expensive case, $0.0784, is 69% under.
  - Suppose every step needed three answered attempts, each rejected by a guardrail. The worst case would still be 3 × $0.0784 = $0.235, under $0.25.
  - 10,000 cases cost about $626 at the mean, or $784 if every case cost as much as the most expensive one.
- **Time:**
  - 10,000 cases × 13.0 s is 36.1 hours one at a time, so 5 parallel workers fit the 8-hour window.
  - At the slowest observed case, 18.8 s, it takes 7 workers.
  - Running cases in parallel is safe: each case gets its own fresh state and checkpointer (DESIGN.md section 4), so cases share nothing.
- **Quota:**
  - Average load is about 84,000 tokens per minute (4,033 tokens per case) and 83 requests per minute.
  - The largest case, 4,351 tokens, implies about 91,000 tokens per minute.
  - The deployment's quota in Foundry should allow that with headroom.
- **Failures:** a case whose step keeps failing is referred to a human, not lost, and the other workers keep going.

## Against the pre-build estimate (DESIGN.md section 13)

| Per case | Estimated | Measured |
|---|---:|---:|
| Input tokens | 4,900 | 3,565 (mean) |
| Output tokens, reasoning included | 3,200 | 468 (mean) |
| Cost | ≈ $0.23 | $0.0625 (mean) |
| Latency | 12–32 s | 11.0–18.8 s |

- **Output was far below the estimate:** the model wrote short structured answers and few reasoning tokens.
- **So input, not output, is most of the cost:** 61% in run 1.
- **That would make prompt caching worthwhile, but it rarely applies:**
  - Caching only helps when the start of a prompt repeats exactly.
  - In run 2 only intake hit the cache: all but 3 of its 1,086–1,097 input tokens, because re-running the same application repeats its prompt word for word. That cut intake's cost from $0.0203–0.0235 to $0.0065–0.0101.
  - The other steps' prompts include earlier steps' LLM output, which varies from run to run.
  - A new application repeats only the short fixed instructions, so in production caching would save little.
- **Latency landed at the fast end of the estimate:** the real-time conclusion the estimate pointed to holds.

## Caveats

- **Small sample:** six case runs from one machine, within four minutes. The table reports ranges and means, not percentiles; latency at other times of day or under load may differ.
- **Failed calls cost nothing here:** a call that times out or can't be parsed reports no tokens, so it adds no cost, even though Azure may still bill it.
- **The fallback was never needed:** the OVHcloud fallback is free but rate-limited.
- **List prices only:** commitment discounts and batch pricing aren't included.
