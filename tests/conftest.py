"""Shared test setup.

- Loads `.env` (if present) so slow tests can reach the Azure OpenAI deployment.
- Skips every test marked `eval` (a paid API call) when AZURE_OPENAI_API_KEY is not set,
  with a reason that `pytest -rs` prints. CI sets no key, so its slow stage reports skips.
"""

import os

import pytest
from dotenv import load_dotenv

load_dotenv()


def pytest_collection_modifyitems(config, items):
    if os.environ.get("AZURE_OPENAI_API_KEY"):
        return
    skip_paid = pytest.mark.skip(reason="AZURE_OPENAI_API_KEY not set: paid Azure OpenAI test")
    for item in items:
        if "eval" in item.keywords:
            item.add_marker(skip_paid)
