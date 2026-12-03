import io
import json
from datetime import UTC, datetime, timedelta

import pydantic
import pytest
from openinference.semconv.trace import SpanAttributes
from opentelemetry.sdk.trace import Event, ReadableSpan
from opentelemetry.trace import SpanContext, Status, StatusCode

from underwriting import prompts, tracing
from underwriting.llm import LLMResponse, Usage

KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
APPLICATION = {"case_id": "APP-T01", "notes": "José has no tickets."}
INPUTS = {"application": APPLICATION}
OUTPUT = {"intake": {"license_number": "D1234567"}}
PARAMETERS = {"max_output_tokens": 8000, "reasoning": {"effort": "low"}}


class _Answer(pydantic.BaseModel):
    city: str


RESPONSE = LLMResponse(
    output=_Answer(city="Paris"),
    usage=Usage(
        input_tokens=1412, cached_input_tokens=256, cache_write_input_tokens=128, output_tokens=388
    ),
    model="gpt-6-astra-2026-09-22",
)


def _only(spans):
    (span,) = spans()
    return span


# ---------- case_span: the root of each case's trace ----------
def _case(spans, case_id="APP-T01"):
    with tracing.case_span(case_id, "run-1", APPLICATION):
        pass
    return _only(spans)


CASE_ATTRIBUTES = [
    pytest.param(KIND, "CHAIN", id="kind"),
    pytest.param(tracing.CASE_ID, "APP-T01", id="case-id"),
    pytest.param(tracing.RUN_ID, "run-1", id="run-id"),
    pytest.param(SpanAttributes.INPUT_MIME_TYPE, "application/json", id="input-mime-type"),
]


@pytest.mark.parametrize(("attribute", "expected"), CASE_ATTRIBUTES)
def test_case_span_records_attribute(spans, attribute, expected):
    assert _case(spans).attributes[attribute] == expected


def test_case_span_records_application_as_input(spans):
    assert json.loads(_case(spans).attributes[SpanAttributes.INPUT_VALUE]) == APPLICATION


def test_case_span_without_case_id_leaves_case_id_out(spans):
    assert tracing.CASE_ID not in _case(spans, case_id=None).attributes


# ---------- agent_span: one per step ----------
def _step(spans, output=None):
    with tracing.agent_span("intake_agent", "APP-T01", INPUTS) as span:
        if output is not None:
            tracing.record_output(span, output)
    return _only(spans)


def _failed_step(spans):
    with pytest.raises(ValueError):
        with tracing.agent_span("intake_agent", "APP-T01", INPUTS):
            raise ValueError("bad step")
    return _only(spans)


AGENT_ATTRIBUTES = [
    pytest.param(KIND, "AGENT", id="kind"),
    pytest.param(SpanAttributes.AGENT_NAME, "intake_agent", id="agent-name"),
    pytest.param(tracing.CASE_ID, "APP-T01", id="case-id"),
    pytest.param(SpanAttributes.INPUT_MIME_TYPE, "application/json", id="input-mime-type"),
]


@pytest.mark.parametrize(("attribute", "expected"), AGENT_ATTRIBUTES)
def test_agent_span_records_attribute(spans, attribute, expected):
    assert _step(spans).attributes[attribute] == expected


def test_agent_span_records_sections_read_as_input(spans):
    assert json.loads(_step(spans).attributes[SpanAttributes.INPUT_VALUE]) == INPUTS


def test_agent_span_input_keeps_non_ascii_text_readable(spans):
    assert "José" in _step(spans).attributes[SpanAttributes.INPUT_VALUE]


def test_record_output_records_section_written_as_output(spans):
    assert json.loads(_step(spans, OUTPUT).attributes[SpanAttributes.OUTPUT_VALUE]) == OUTPUT


def test_record_output_marks_output_as_json(spans):
    assert _step(spans, OUTPUT).attributes[SpanAttributes.OUTPUT_MIME_TYPE] == "application/json"


def test_agent_span_success_sets_status_ok(spans):
    assert _step(spans).status.status_code is StatusCode.OK


def test_agent_span_exception_sets_status_error(spans):
    assert _failed_step(spans).status.status_code is StatusCode.ERROR


def test_agent_span_exception_becomes_status_description(spans):
    assert _failed_step(spans).status.description == "ValueError: bad step"


def test_agent_span_inside_case_span_is_its_child(spans):
    with tracing.case_span("APP-T01", "run-1", APPLICATION):
        with tracing.agent_span("intake_agent", "APP-T01", INPUTS):
            pass

    step, case = spans()

    assert step.parent.span_id == case.context.span_id


# ---------- llm_span: one per LLM call ----------
def _llm_call(spans, instructions=prompts.INTAKE.instructions, response=None):
    with tracing.llm_span("gpt-6-astra", instructions, PARAMETERS) as span:
        if response is not None:
            tracing.record_llm_response(span, response)
    return _only(spans)


LLM_ATTRIBUTES = [
    pytest.param(KIND, "LLM", id="kind"),
    pytest.param(SpanAttributes.LLM_MODEL_NAME, "gpt-6-astra", id="requested-model"),
    pytest.param(SpanAttributes.LLM_PROMPT_TEMPLATE_VERSION, "intake-v1", id="prompt-version"),
]


@pytest.mark.parametrize(("attribute", "expected"), LLM_ATTRIBUTES)
def test_llm_span_records_attribute(spans, attribute, expected):
    assert _llm_call(spans).attributes[attribute] == expected


def test_llm_span_records_generation_parameters(spans):
    attributes = _llm_call(spans).attributes

    assert json.loads(attributes[SpanAttributes.LLM_INVOCATION_PARAMETERS]) == PARAMETERS


def test_llm_span_unknown_instructions_leave_prompt_version_out(spans):
    attributes = _llm_call(spans, instructions="Answer with the city only.").attributes

    assert SpanAttributes.LLM_PROMPT_TEMPLATE_VERSION not in attributes


RESPONSE_ATTRIBUTES = [
    pytest.param(SpanAttributes.LLM_MODEL_NAME, "gpt-6-astra-2026-09-22", id="answering-model"),
    pytest.param(SpanAttributes.LLM_TOKEN_COUNT_PROMPT, 1412, id="input-tokens"),
    pytest.param(
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ, 256, id="cached-input-tokens"
    ),
    pytest.param(
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE, 128, id="cache-write-tokens"
    ),
    pytest.param(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION, 388, id="output-tokens"),
    pytest.param(SpanAttributes.LLM_TOKEN_COUNT_TOTAL, 1800, id="total-tokens"),
]


@pytest.mark.parametrize(("attribute", "expected"), RESPONSE_ATTRIBUTES)
def test_record_llm_response_records_attribute(spans, attribute, expected):
    assert _llm_call(spans, response=RESPONSE).attributes[attribute] == expected


# ---------- record_attempts ----------
def test_record_attempts_sets_attempts_on_current_span(spans):
    with tracing.agent_span("intake_agent", "APP-T01", INPUTS):
        tracing.record_attempts(2)

    assert _only(spans).attributes[tracing.ATTEMPTS] == 2


# ---------- add_event ----------
def test_add_event_adds_named_event_with_message_to_current_span(spans):
    with tracing.agent_span("intake_agent", "APP-T01", INPUTS):
        tracing.add_event("fallback", "primary failed")

    (event,) = _only(spans).events

    assert (event.name, event.attributes[tracing.EVENT_MESSAGE]) == ("fallback", "primary failed")


# ---------- format_case_trace: the terminal printout ----------
TRACE_ID = 0xA
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
FALLBACK_MODEL = "Mistral-Small-3.2-24B-Instruct-2506"
OK = Status(StatusCode.OK)


def _ns(clock):
    """Nanoseconds since the epoch for a UTC clock time on 2026-12-04, e.g. "14:22:00.100"."""
    moment = datetime.fromisoformat(f"2026-12-04T{clock}+00:00")
    return (moment - EPOCH) // timedelta(microseconds=1) * 1000


def _span(name, span_id, parent_id, attributes, start, end, events=(), status=OK):
    return ReadableSpan(
        name=name,
        context=SpanContext(TRACE_ID, span_id, is_remote=False),
        parent=SpanContext(TRACE_ID, parent_id, is_remote=False) if parent_id else None,
        attributes=attributes,
        events=events,
        status=status,
        start_time=_ns(start),
        end_time=_ns(end),
    )


def _case_attributes():
    return {KIND: "CHAIN", tracing.CASE_ID: "APP-T01", tracing.RUN_ID: "run-1"}


def _agent_attributes(name, inputs, output=None):
    attributes = {
        KIND: "AGENT",
        SpanAttributes.AGENT_NAME: name,
        tracing.ATTEMPTS: 1,
        SpanAttributes.INPUT_VALUE: json.dumps(inputs),
    }
    if output is not None:
        attributes[SpanAttributes.OUTPUT_VALUE] = json.dumps(output)
    return attributes


def _answered_call_attributes(
    input_tokens, cached_input_tokens, output_tokens, model=FALLBACK_MODEL, cache_write_tokens=0
):
    return {
        KIND: "LLM",
        SpanAttributes.LLM_MODEL_NAME: model,
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT: input_tokens,
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: cached_input_tokens,
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE: cache_write_tokens,
        SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: output_tokens,
    }


CASE = _span("underwriting_case", 1, None, _case_attributes(), "14:22:00.000", "14:22:03.000")
INTAKE_STEP = _span(
    "intake_agent",
    2,
    1,
    _agent_attributes(
        "intake_agent",
        {"application": {"case_id": "APP-T01"}},
        {"intake": {"license_number": "D1234567"}},
    ),
    "14:22:00.100",
    "14:22:01.940",
    events=[
        Event(
            "fallback",
            {tracing.EVENT_MESSAGE: "primary failed (TransientLLMError: timeout)"},
            timestamp=_ns("14:22:00.500"),
        )
    ],
)
# The primary timed out (no tokens), then the fallback answered twice.
FAILED_CALL = _span(
    "llm_call",
    3,
    2,
    {KIND: "LLM", SpanAttributes.LLM_MODEL_NAME: "gpt-6-astra"},
    "14:22:00.150",
    "14:22:00.500",
    status=Status(StatusCode.ERROR, "TransientLLMError: timeout"),
)
FIRST_ANSWER = _span(
    "llm_call", 4, 2, _answered_call_attributes(1000, 200, 300), "14:22:00.500", "14:22:01.200"
)
SECOND_ANSWER = _span(
    "llm_call", 5, 2, _answered_call_attributes(412, 56, 88), "14:22:01.200", "14:22:01.900"
)
ENRICHMENT_STEP = _span(
    "enrichment_agent",
    6,
    1,
    _agent_attributes(
        "enrichment_agent",
        {"intake": {"license_number": "D1234567"}},
        {"enrichment": {"record_found": False}},
    ),
    "14:22:02.000",
    "14:22:02.900",
)
# Azure answered directly. Of its 2,000 input tokens, 400 were written to the prompt cache:
# (1,600 x $11 + 400 x $13.75 + 500 x $55) per 1M tokens = $0.0506.
ENRICHMENT_CALL = _span(
    "llm_call",
    7,
    6,
    _answered_call_attributes(2000, 0, 500, model="gpt-6-astra-2026-09-22", cache_write_tokens=400),
    "14:22:02.050",
    "14:22:02.850",
)
# Out of start order on purpose: the printer orders steps by start time.
CASE_SPANS = [
    ENRICHMENT_CALL,
    ENRICHMENT_STEP,
    SECOND_ANSWER,
    FIRST_ANSWER,
    FAILED_CALL,
    INTAKE_STEP,
    CASE,
]

FAILED_CASE = _span(
    "underwriting_case",
    1,
    None,
    _case_attributes(),
    "14:22:00.000",
    "14:22:01.000",
    status=Status(StatusCode.ERROR, "TransientLLMError: simulated timeout"),
)
FAILED_STEP = _span(
    "risk_scoring_agent",
    2,
    1,
    _agent_attributes("risk_scoring_agent", {"intake": {}, "enrichment": {}}),
    "14:22:00.100",
    "14:22:00.900",
    events=[
        Event(
            "exception",
            {"exception.type": "TransientLLMError", "exception.message": "simulated timeout"},
            timestamp=_ns("14:22:00.900"),
        )
    ],
    status=Status(StatusCode.ERROR, "TransientLLMError: simulated timeout"),
)


def _one_step_case(call_attributes, case_end):
    """A case with one step that made one LLM call."""
    return [
        _span("underwriting_case", 1, None, _case_attributes(), "14:22:00.000", case_end),
        _span(
            "risk_scoring_agent",
            2,
            1,
            _agent_attributes("risk_scoring_agent", {"intake": {}}, {"risk": {}}),
            "14:22:00.100",
            "14:22:00.900",
        ),
        _span("llm_call", 3, 2, call_attributes, "14:22:00.200", "14:22:00.800"),
    ]


# 10,000 output tokens x $55 per 1M = $0.55, over the $0.25 budget; 8 s, over the 5 s budget.
EXPENSIVE_SLOW_CASE = _one_step_case(
    _answered_call_attributes(0, 0, 10_000, model="gpt-6-astra"), "14:22:08.000"
)
UNPRICED_CASE = _one_step_case(
    _answered_call_attributes(1000, 0, 100, model="some-other-model"), "14:22:01.000"
)


@pytest.fixture
def printout():
    return tracing.format_case_trace(CASE_SPANS)


@pytest.fixture
def lines(printout):
    return printout.splitlines()


@pytest.fixture
def failed_lines():
    return tracing.format_case_trace([FAILED_CASE, FAILED_STEP]).splitlines()


def _summary_row(lines, first_cell):
    summary = lines[lines.index("summary") + 1 :]
    return next(line.split() for line in summary if line.split()[0] == first_cell)


def test_format_case_trace_first_line_names_case_run_trace_status_and_duration(lines):
    assert lines[0] == (
        "case APP-T01  run run-1  trace_id 0000000000000000000000000000000a  "
        "status OK  duration_ms 3000"
    )


def test_format_case_trace_step_line_shows_step_agent_status_attempts_timestamp_duration(lines):
    assert (
        "step 1  agent intake_agent  status OK  attempts 1  "
        "timestamp 2026-12-04T14:22:00.100Z  duration_ms 1840"
    ) in lines


def test_format_case_trace_usage_line_sums_tokens_of_every_answered_llm_call(lines):
    assert (
        f"  model {FALLBACK_MODEL}  input_tokens 1412  cached_input_tokens 256  "
        "output_tokens 388  cost_usd 0.0000"
    ) in lines


def test_format_case_trace_usage_line_prices_the_calls_of_the_step(lines):
    assert (
        "  model gpt-6-astra-2026-09-22  input_tokens 2000  cached_input_tokens 0  "
        "output_tokens 500  cost_usd 0.0506"
    ) in lines


def test_format_case_trace_step_without_llm_call_shows_no_model_and_zero_tokens(failed_lines):
    assert (
        "  model -  input_tokens 0  cached_input_tokens 0  output_tokens 0  cost_usd 0.0000"
    ) in failed_lines


def test_format_case_trace_prints_full_input_as_indented_json(printout):
    assert (
        '  input:\n    {\n      "application": {\n        "case_id": "APP-T01"\n      }\n    }\n'
    ) in printout


def test_format_case_trace_prints_full_output_as_indented_json(printout):
    assert (
        '  output:\n    {\n      "intake": {\n'
        '        "license_number": "D1234567"\n      }\n    }\n'
    ) in printout


def test_format_case_trace_prints_step_events_with_timestamp_and_message(lines):
    assert (
        "    2026-12-04T14:22:00.500Z  fallback: primary failed (TransientLLMError: timeout)"
    ) in lines


def test_format_case_trace_numbers_steps_in_start_order(lines):
    agents = [line.split()[3] for line in lines if line.startswith("step ")]

    assert agents == ["intake_agent", "enrichment_agent"]


def test_format_case_trace_summary_names_its_columns(lines):
    assert _summary_row(lines, "step") == [
        "step",
        "agent",
        "status",
        "attempts",
        "duration_ms",
        "input_tokens",
        "cached_input_tokens",
        "output_tokens",
        "cost_usd",
        "model",
    ]


def test_format_case_trace_summary_row_shows_step_totals(lines):
    assert _summary_row(lines, "1") == [
        "1",
        "intake_agent",
        "OK",
        "1",
        "1840",
        "1412",
        "256",
        "388",
        "0.0000",
        FALLBACK_MODEL,
    ]


def test_format_case_trace_summary_total_sums_tokens_and_cost_and_shows_case_duration(lines):
    # The case's own duration (3000 ms), not the sum of its steps (2740 ms).
    assert _summary_row(lines, "total") == ["total", "3000", "3412", "256", "888", "0.0506"]


# ---------- format_case_trace: cost and latency against the budgets ----------
def test_format_case_trace_shows_case_cost_within_budget(lines):
    assert "  cost_usd 0.0506 per case: within the 0.25 budget" in lines


def test_format_case_trace_shows_case_latency_within_real_time_budget(lines):
    assert "  latency_ms 3000 end to end: within the 5000 real-time budget" in lines


def test_format_case_trace_shows_case_cost_over_budget():
    lines = tracing.format_case_trace(EXPENSIVE_SLOW_CASE).splitlines()

    assert "  cost_usd 0.5500 per case: over the 0.25 budget" in lines


def test_format_case_trace_shows_case_latency_over_real_time_budget():
    lines = tracing.format_case_trace(EXPENSIVE_SLOW_CASE).splitlines()

    assert "  latency_ms 8000 end to end: over the 5000 real-time budget" in lines


def test_format_case_trace_unpriced_model_makes_case_total_cost_unknown():
    lines = tracing.format_case_trace(UNPRICED_CASE).splitlines()

    assert _summary_row(lines, "total")[-1] == "unknown"


def test_format_case_trace_unpriced_model_says_why_case_cost_is_unknown():
    lines = tracing.format_case_trace(UNPRICED_CASE).splitlines()

    assert "  cost_usd unknown per case: no price for some-other-model" in lines


def test_format_case_trace_failed_step_shows_error_in_status(failed_lines):
    assert (
        "step 1  agent risk_scoring_agent  status ERROR (TransientLLMError: simulated timeout)  "
        "attempts 1  timestamp 2026-12-04T14:22:00.100Z  duration_ms 800"
    ) in failed_lines


def test_format_case_trace_failed_step_prints_no_output(failed_lines):
    assert "  output: -" in failed_lines


def test_format_case_trace_leaves_exception_events_to_the_status(failed_lines):
    assert not any("exception" in line for line in failed_lines)


# ---------- TerminalTraceExporter ----------
def test_terminal_exporter_prints_nothing_before_case_ends():
    stream = io.StringIO()

    tracing.TerminalTraceExporter(stream).export([INTAKE_STEP, FIRST_ANSWER])

    assert stream.getvalue() == ""


def test_terminal_exporter_prints_case_when_its_root_span_ends():
    stream = io.StringIO()
    exporter = tracing.TerminalTraceExporter(stream)

    exporter.export([FAILED_CALL, FIRST_ANSWER, SECOND_ANSWER, INTAKE_STEP])
    exporter.export([ENRICHMENT_CALL, ENRICHMENT_STEP])
    exporter.export([CASE])

    assert stream.getvalue() == tracing.format_case_trace(CASE_SPANS)
