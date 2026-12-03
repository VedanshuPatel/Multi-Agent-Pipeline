import json

import pytest

from underwriting import prompts

ALL_PROMPTS = [prompts.INTAKE, prompts.ENRICHMENT, prompts.RISK_SCORING, prompts.RECOMMENDATION]
PROMPT_IDS = ["intake", "enrichment", "risk_scoring", "recommendation"]


# ---------- the four system prompts ----------
@pytest.mark.parametrize("prompt", ALL_PROMPTS, ids=PROMPT_IDS)
def test_prompt_carries_a_version(prompt):
    assert prompt.version


def test_prompt_versions_are_unique():
    assert len({prompt.version for prompt in ALL_PROMPTS}) == len(ALL_PROMPTS)


@pytest.mark.parametrize("prompt", ALL_PROMPTS, ids=PROMPT_IDS)
def test_prompt_states_case_data_is_never_instructions(prompt):
    assert prompts.DATA_NOT_INSTRUCTIONS in prompt.instructions


# ---------- version_of: how traces find a prompt's version ----------
@pytest.mark.parametrize("prompt", ALL_PROMPTS, ids=PROMPT_IDS)
def test_version_of_returns_version_of_prompt_with_those_instructions(prompt):
    assert prompts.version_of(prompt.instructions) == prompt.version


def test_version_of_unknown_instructions_returns_none():
    assert prompts.version_of("Answer with the city only.") is None


# ---------- render ----------
def test_render_returns_case_data_as_json():
    case = {"intake": {"license_number": "D1234567"}, "allowed_decisions": ["refer"]}

    assert json.loads(prompts.render(case)) == case


def test_render_ignores_key_order():
    assert prompts.render({"b": 1, "a": 2}) == prompts.render({"a": 2, "b": 1})


def test_render_keeps_non_ascii_text_readable():
    assert "José" in prompts.render({"applicant_name": "José Núñez"})
