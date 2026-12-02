# Design: State and Memory for the Underwriting Pipeline

*Written 2026-12-02, before any implementation (SCOPE Part 1).*

Four agents underwrite a **personal auto** insurance application: intake → enrichment → risk scoring → recommendation (approve, deny, or refer to a human underwriter). Each agent makes one LLM call (Azure AI Foundry, GPT-6 Astra, via the OpenAI Responses API) for its reasoning step. Each case runs start to finish in a single process.

## 1. Decision

**The agents share one case record per application: the shared state store pattern, implemented as a LangGraph `StateGraph` state.**

- Each agent is a plain Python function that can be tested on its own.
- A graph node reads only the sections of the record its agent needs, calls the agent, and writes back **only that agent's section**.
- The record lives in memory for one run. LangGraph's in-memory checkpointer snapshots it after every step. The per-case JSONL trace file is the durable record.

## 2. Why shared state

- **The case record is the unit of underwriting work.** An underwriter reviewing a referral needs one place that shows what intake captured, what enrichment found, the score, and the decision. This is the state & memory article's Use Case 4.
- **Escalation writes into the same record.** When a step fails after its retries, the failure and the forced referral sit alongside everything earlier agents produced. Nothing is silently lost.
- **Tracing maps onto it directly.** The observability article's trace for this pipeline is "what each agent read from shared state and what it wrote". Each node declares its read and write sets, so the trace records exactly that.
- **Routing is explicit.** LangGraph's conditional edges send a failed step to escalation instead of the next agent.

## 3. Alternatives considered

| Alternative | Why not chosen |
|---|---|
| Message passing in plain Python (each output handed directly to the next agent) | Simpler, with boundaries enforced by function signatures. But there's no single case record for escalation and audit, and the recommendation agent would need three separate handoffs |
| Durable shared store (SQLite checkpointer or database) | Would allow multi-day cases (state & memory article, Use Case 3). SCOPE runs each case in one process, so it adds a dependency and test-isolation work with no requirement behind it |
| AutoGen | In maintenance mode since October 2025, and designed for LLM-driven group chats rather than a fixed chain |
| Microsoft Agent Framework | AutoGen's supported successor, but a new dependency and API with no advantage for a fixed four-step chain |
| LangSmith for tracing | A hosted service that sends case data to a third party and needs an account. The graded tracing and the cost numbers must come from our own reproducible traces |

## 4. Risks of shared state and how they are contained

The article warns that shared state is "simpler to set up initially but riskier". Each risk it names has a specific mitigation and a test that proves it.

| Risk | How it would show up here | Mitigation | Proven by |
|---|---|---|---|
| An agent reads or writes something it shouldn't | Risk scoring overwrites the intake section | **Single writer:** a node returns only its own key (or `escalation` on failure). An agent receives only its declared reads | Ownership test, parametrized over every node |
| Stale data | Recommendation runs before risk scoring has written its section | Graph edges fix the order. Checkpoint snapshots show each section is written before anything reads it | Snapshot test |
| Context bleed (article Use Case 5) | A second applicant starts with the first applicant's sections | Fresh state per run; a fresh checkpointer per run; a unique thread ID `<case_id>:<run_id>`, so a re-run never resumes old state | Back-to-back and same-case-twice tests |
| Unbounded growth | Checkpoints and traces pile up | The checkpointer is discarded with its run; each trace file is overwritten when its case is run again | Tracer test |

## 5. The case record (`CaseState`)

| Key | Contents | Written by | Read by |
|---|---|---|---|
| `case_id` | e.g. `APP-1001` | `run_case` (initial state) | all nodes (trace labels) |
| `application` | Raw form fields + free-text `notes` | `run_case` (initial state) | intake |
| `intake` | Normalized applicant, vehicle, disclosures, `missing_fields` | intake node | enrichment, risk scoring, recommendation |
| `enrichment` | Driving record, claims, vehicle data, `undisclosed_items`, summary | enrichment node | risk scoring, recommendation |
| `risk` | `risk_score`, `risk_level`, `risk_factors`, rationale | risk scoring node | recommendation |
| `recommendation` | `decision`, `allowed_decisions`, rationale, `needs_human_review`, `decided_by` | recommendation node, **or** escalate node (exclusive paths) | final output |
| `escalation` | `needs_human_review`, `failed_step`, `reason`, `attempts`, `errors` | the node that failed after retries | escalate node, routing |

## 6. Agent contracts

The LLM interprets; code holds the facts and the rules.

| Agent | Reads | LLM's job | Code's job | Writes |
|---|---|---|---|---|
| `intake_agent(raw_application, llm)` | `application` | Normalize the form, and extract claims and violations the applicant mentions in the free-text notes | Reject an empty application before calling the LLM; compute `missing_fields` from a fixed required list | `intake` |
| `enrichment_agent(intake, lookup, llm)` | `intake` | Compare what was disclosed with what the records show; list `undisclosed_items`; summarize | Look up the license number in the driving-record fixtures and pass the records through unchanged. If no record is found, skip the LLM and set `record_found: false` | `enrichment` |
| `risk_scoring_agent(intake, enrichment, llm)` | `intake`, `enrichment` | Score 0–100, assign a level, name the risk factors | Reject a score outside 0–100 as an invalid response | `risk` |
| `recommendation_agent(intake, enrichment, risk, llm)` | `intake`, `enrichment`, `risk` | Choose a decision from the allowed set and write the rationale | Compute the allowed set (section 7); reject a decision outside it as an invalid response | `recommendation` |

The application's expected outcome, used only by the tests, is stored outside the application, so no agent ever sees it.

## 7. Decision guardrails

Code applies these before the recommendation agent's LLM call, and the LLM can't override them. Dates are measured from the application date, never the real clock.

- **Deny only:** a DUI/DWI within 36 months of the application date, or a license that is suspended or revoked.
- **Refer only:** intake reports `missing_fields`, no driving record was found, or enrichment found `undisclosed_items`.
- **Otherwise:** approve, deny or refer, chosen by the LLM from the risk score and factors.

## 8. Failure handling (retry, then escalate)

Following the integration article (Use Case 5):

- **Retried:** transient errors (timeouts, connection errors, HTTP 429, 5xx) and invalid responses (malformed output, score out of range, disallowed decision).
- **Policy:** 3 attempts in total, with exponential backoff of 1 s and then 2 s. Each request times out after 60 s. The OpenAI SDK's own retries are turned off, so every attempt appears in the trace.
- **Not retried:** anything else (e.g. an authentication error) escalates immediately.
- **Escalation:**
  - The failing node writes `escalation`, and the graph skips every later agent.
  - An escalate node then writes `recommendation = {decision: "refer", needs_human_review: true, decided_by: "escalation"}`.
  - A case with a failed step can therefore never be approved or denied, and the pipeline never crashes.

## 9. Memory layers

| Layer (article term) | Where it lives | Lifetime |
|---|---|---|
| Working (short-term) memory | `CaseState` inside the graph | One run; returned to the caller at the end |
| Step snapshots | `InMemorySaver` checkpoints, one after each node, under thread `<case_id>:<run_id>` | One run. Returned with the final state, then the checkpointer is discarded |
| Durable record | `traces/<case_id>.jsonl`: each step's input, output, tokens, duration, attempts, errors and final decision | On disk |
| Long-term memory | None | Out of scope. Swapping `InMemorySaver` for `SqliteSaver` would let an escalated case resume at its failed step on a later day without paying again for earlier agents |

## 10. Trace record

One JSON line per step, using the observability article's fields:
- `step`, `agent`, `timestamp` (UTC start), `duration_ms`
- `reads` and `input` (the sections the node read)
- `writes` and `output`
- `model`, `input_tokens`, `cached_input_tokens`, `output_tokens` (taken from the API response's `usage`, never estimated)
- `status`, `attempts`, `errors`

The escalate step is recorded too. Traces contain fictional applicants only; a production system would redact personal data before logging.

## 11. Pre-build cost and latency budget

Set before building, as the observability article advises. These are **estimates**; Part 4 replaces them with measured numbers.

**Prices:** GPT-6 Astra, Global Standard, short context: $10 per 1M input tokens and $50 per 1M output tokens. Source: Microsoft's announcement *"GPT-6 Astra, Sol and Luna for production agents in Microsoft Foundry"*, checked 2026-12-02. The deployment type is still to be confirmed; US Data Zone pricing is 10% higher.

| Agent | Est. input tokens | Est. output tokens (incl. reasoning) | Est. cost | Est. latency |
|---|---:|---:|---:|---:|
| intake | 700 | 750 | $0.045 | 3–8 s |
| enrichment | 1,150 | 700 | $0.047 | 3–8 s |
| risk scoring | 1,400 | 950 | $0.062 | 3–8 s |
| recommendation | 1,650 | 800 | $0.057 | 3–8 s |
| **Per case** | **4,900** | **3,200** | **≈ $0.21** | **12–32 s** |

Reasoning tokens are billed as output, so output dominates the cost. At 10,000 applications a month (the article's example volume), that's about **$2,100 per month**.

**Budgets the measured numbers will be judged against:**
- **Real-time** (a customer waiting in an online quote flow): **at most 5 s end-to-end per case.** The estimate of 12–32 s for four sequential reasoning calls already suggests this budget will be missed. The parallelization the article suggests doesn't help here, because each agent needs the previous agent's output.
- **Overnight batch:** **10,000 cases within an 8-hour window.**
  - Sequential processing at about 20 s per case would take around 56 hours, so at least 7 cases must run concurrently.
  - The deployment then needs a throughput quota of roughly 170,000 tokens per minute (10,000 cases × 8,100 tokens over 480 minutes).
- **Cost:** at most **$0.25 per case.**
- **Worst-case failure latency:** a step that times out on every attempt adds about 183 s (3 × 60 s timeouts plus 3 s of backoff) before the case is referred. That's acceptable in a batch job, but not while a customer is waiting.

## 12. Out of scope

Durable or multi-day case storage, human-in-the-loop resume, queues and webhooks, parallel agent branches, hosted observability tools, and real applicant data.
