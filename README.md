# Multi-Agent Underwriting Pipeline

A four-agent pipeline that underwrites personal auto insurance applications: intake → enrichment → risk scoring → recommendation (approve, deny, or refer to a human underwriter). Each agent makes one LLM call to an Azure AI Foundry deployment (GPT-6 Astra) through the OpenAI Responses API.

The state and memory design is in [docs/DESIGN.md](docs/DESIGN.md).

## Setup

Requires Python 3.15.

```bash
python3.15 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env    # then fill in your Azure OpenAI endpoint, key and deployment
```

`.env` is git-ignored. Never commit real keys.

## Tests

```bash
pytest -m "not slow"    # fast suite: fakes only, no network, runs in seconds
pytest -m slow -rs      # real Azure OpenAI calls (paid); skipped with a reason when no key is set
```

CI (GitHub Actions) runs the fast suite on every pull request and on every push to `main`.
