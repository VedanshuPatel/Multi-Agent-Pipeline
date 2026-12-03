# Multi-Agent Underwriting Pipeline

A four-agent pipeline that underwrites personal auto insurance applications: intake → enrichment → risk scoring → recommendation (approve, deny, or refer to a human underwriter). Each agent makes one LLM call: Azure AI Foundry GPT-6 Astra by default, with a keyless OVHcloud model as the fallback.

The design (state and memory, LLM layer, guardrails, observability) is in [docs/DESIGN.md](docs/DESIGN.md). The measured cost and latency, and whether the pipeline suits real-time or batch use, are in [docs/COST_LATENCY.md](docs/COST_LATENCY.md).

## Setup

Requires Python 3.15.

```bash
python3.15 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env    # then fill in your Azure OpenAI endpoint and key
```

`.env` is git-ignored. Never commit real keys.

## Configuration

Every setting comes from an environment variable (or `.env`) and is validated at startup. [.env.example](.env.example) lists them all with their defaults. Only `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY` are required; the OVHcloud fallback needs no key. Business rules and prompts live in code, not in configuration.

## Run

```bash
python -m underwriting run
```

Underwrites the three mock applications in `data/applications.json`, which are designed to be approved, denied and referred, one case at a time. As each case finishes, its trace prints (see Tracing), followed by a result line: the decision, the risk score, whether a human must review it, and the rules behind the decision. It needs the Azure values in `.env` and makes four LLM calls per case.

## Failure simulation

```bash
python -m underwriting demo-failure --mode recover     # the first attempt fails; the retry succeeds
python -m underwriting demo-failure --mode fallback    # Azure fails; the OVHcloud fallback answers
python -m underwriting demo-failure --mode exhaust     # every attempt fails; the case is referred to a human
```

Each mode injects timeouts into the risk scoring agent's LLM and underwrites one case: APP-1001 by default, or another with `--case APP-1002`. The trace lists each failed attempt with the wait before the next one, and, when retries run out, an escalation step that refers the case to a human underwriter. The process never crashes and exits with status 0.

## Tracing

Every case is traced with OpenTelemetry: one span for the case, one per agent step, and one per LLM call. When a case finishes, its trace prints to the terminal: one block per step (agent, status, attempts, timestamp, duration, model, tokens, and the full input and output), then a summary table. No trace files are written.

To also browse traces in [Arize Phoenix](https://phoenix.arize.com), which runs locally with no account or key, start Phoenix (for example `docker run -p 6006:6006 arizephoenix/phoenix`) and set `PHOENIX_COLLECTOR_ENDPOINT=http://localhost:6006/v1/traces` in `.env`. Phoenix is not a project dependency.

## Tests

```bash
pytest -m "not slow"    # fast suite: fakes only, no network, runs in seconds
pytest -m slow -rs      # live LLM calls (Azure is paid, the fallback is free); skipped when no key is set
```

CI (GitHub Actions) runs on every pull request and every push to `main`, in three jobs: ruff (lint and formatting), the fast suite (the gate), then the slow suite. The slow suite skips every live test, because CI is never given an API key, so CI never calls an LLM.
