"""Tracing: OpenTelemetry spans with OpenInference attribute names, and the terminal printout.

What each run records (DESIGN.md section 12):

- **Case span** (kind CHAIN), one per run: the root, so each case is one trace.
- **Agent span** (kind AGENT), one per step: exactly the sections the step read (input) and the
  section it wrote (output), its attempts and its status.
- **LLM span** (kind LLM), one per model call, inside its step: the model, prompt version and
  generation parameters, and the token counts the API reported.
- **Events** on an agent span: each failed attempt, the fallback model answering, an escalation.

Spans go to the global tracer provider, which ``bootstrap.build_tracer_provider`` configures
(terminal printout, optional Phoenix). With none configured, spans are no-ops.
"""

import json
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, TextIO

from openinference.semconv.trace import (
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import Span, StatusCode

from underwriting import cost, prompts

if TYPE_CHECKING:
    from underwriting.llm import LLMResponse

# Our own attributes, namespaced as OpenTelemetry recommends.
CASE_ID = "underwriting.case_id"
RUN_ID = "underwriting.run_id"
ATTEMPTS = "underwriting.attempts"
EVENT_MESSAGE = "message"

_KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
_JSON = OpenInferenceMimeTypeValues.JSON.value
_tracer = trace.get_tracer("underwriting")


# ---------- recording ----------
@contextmanager
def case_span(case_id: str | None, run_id: str, application: dict) -> Generator[Span]:
    """The root span of one run of one case."""
    attributes = {CASE_ID: case_id, RUN_ID: run_id, **_input(application)}
    with _span("underwriting_case", OpenInferenceSpanKindValues.CHAIN, attributes) as span:
        yield span


@contextmanager
def agent_span(name: str, case_id: str | None, inputs: Mapping[str, object]) -> Generator[Span]:
    """One step: ``inputs`` are the sections it read, recorded before the agent can touch them."""
    attributes = {SpanAttributes.AGENT_NAME: name, CASE_ID: case_id, **_input(inputs)}
    with _span(name, OpenInferenceSpanKindValues.AGENT, attributes) as span:
        yield span


def record_output(span: Span, output: Mapping[str, object]) -> None:
    """The section the step wrote."""
    span.set_attributes(
        {SpanAttributes.OUTPUT_VALUE: _json(output), SpanAttributes.OUTPUT_MIME_TYPE: _JSON}
    )


@contextmanager
def llm_span(model: str, instructions: str, parameters: Mapping[str, object]) -> Generator[Span]:
    """One LLM call to the ``model`` requested, with the generation ``parameters`` sent."""
    attributes = {
        SpanAttributes.LLM_MODEL_NAME: model,
        SpanAttributes.LLM_PROMPT_TEMPLATE_VERSION: prompts.version_of(instructions),
        SpanAttributes.LLM_INVOCATION_PARAMETERS: _json(parameters),
    }
    with _span("llm_call", OpenInferenceSpanKindValues.LLM, attributes) as span:
        yield span


def record_llm_response(span: Span, response: LLMResponse) -> None:
    """The model that answered and the token counts the API reported for the call."""
    usage = response.usage
    span.set_attributes(
        {
            SpanAttributes.LLM_MODEL_NAME: response.model,
            SpanAttributes.LLM_TOKEN_COUNT_PROMPT: usage.input_tokens,
            SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: usage.cached_input_tokens,
            SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE: (
                usage.cache_write_input_tokens
            ),
            SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: usage.output_tokens,
            SpanAttributes.LLM_TOKEN_COUNT_TOTAL: usage.input_tokens + usage.output_tokens,
        }
    )


def record_attempts(attempts: int) -> None:
    """How many attempts the current span (the running step) has made so far."""
    trace.get_current_span().set_attribute(ATTEMPTS, attempts)


def add_event(name: str, message: str) -> None:
    """An event on the current span (the running step), printed under the step."""
    trace.get_current_span().add_event(name, {EVENT_MESSAGE: message})


@contextmanager
def _span(
    name: str, kind: OpenInferenceSpanKindValues, attributes: Mapping[str, object]
) -> Generator[Span]:
    """A span that is OK when its block finishes, and ERROR (with the exception) when it raises."""
    known = {key: value for key, value in attributes.items() if value is not None}
    with _tracer.start_as_current_span(name, attributes={_KIND: kind.value, **known}) as span:
        yield span
        span.set_status(StatusCode.OK)


def _input(value: object) -> dict[str, str]:
    return {SpanAttributes.INPUT_VALUE: _json(value), SpanAttributes.INPUT_MIME_TYPE: _JSON}


def _json(value: object) -> str:
    # default=str: a value JSON can't represent is shown as text instead of failing the step.
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


# ---------- the terminal printout ----------
# Printout field -> the LLM span attribute it sums. The names follow the observability article.
_TOKEN_FIELDS = {
    "input_tokens": SpanAttributes.LLM_TOKEN_COUNT_PROMPT,
    "cached_input_tokens": SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ,
    "output_tokens": SpanAttributes.LLM_TOKEN_COUNT_COMPLETION,
}
_SUMMARY_COLUMNS = [
    "step",
    "agent",
    "status",
    "attempts",
    "duration_ms",
    *_TOKEN_FIELDS,
    "cost_usd",
    "model",
]


@dataclass(frozen=True)
class _Usage:
    """What LLM calls used, for a step or a whole case: the models that answered, the tokens
    and the cost. A model without a price makes the cost unknown rather than understated."""

    model: str
    tokens: dict[str, int]
    cost_usd: float
    unpriced: tuple[str, ...]

    @property
    def cost_text(self) -> str:
        return "unknown" if self.unpriced else f"{self.cost_usd:.4f}"


class TerminalTraceExporter(SpanExporter):
    """Prints each case's trace to ``stream`` as soon as the case's root span ends.

    Spans arrive as they end (LLM calls, then steps, then the case), so each case's spans are
    held until its root span arrives, then printed and dropped.
    """

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._open_cases: dict[int, list[ReadableSpan]] = {}

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        for span in spans:
            trace_id = span.context.trace_id
            self._open_cases.setdefault(trace_id, []).append(span)
            if span.parent is None:
                self._stream.write(format_case_trace(self._open_cases.pop(trace_id)))
        return SpanExportResult.SUCCESS


def format_case_trace(spans: Sequence[ReadableSpan]) -> str:
    """One case's trace as text: a header line, one block per step, a summary table, then the
    case's cost and latency against their budgets.

    A step block shows step, agent, status, attempts, timestamp, duration_ms, the model, and the
    tokens and cost summed over every LLM call of the step, then the full input and output as
    JSON, then the step's events (e.g. a failed attempt or a fallback).
    """
    root = next(span for span in spans if span.parent is None)
    steps = [
        (step, _usage(_children(spans, step, OpenInferenceSpanKindValues.LLM)))
        for step in _children(spans, root, OpenInferenceSpanKindValues.AGENT)
    ]
    case_usage = _combined([usage for _, usage in steps])
    lines = [
        f"case {root.attributes.get(CASE_ID, '-')}  run {root.attributes.get(RUN_ID, '-')}  "
        f"trace_id {root.context.trace_id:032x}  status {_status(root)}  "
        f"duration_ms {_duration_ms(root)}"
    ]
    for number, (step, usage) in enumerate(steps, start=1):
        lines += ["", *_step_block(number, step, usage)]
    lines += ["", "summary", *_summary_table(root, steps, case_usage)]
    lines += ["", "cost and latency", *_budget_lines(root, case_usage)]
    return "\n".join(lines) + "\n\n"


def _step_block(number: int, step: ReadableSpan, usage: _Usage) -> list[str]:
    attributes = step.attributes
    tokens = "  ".join(f"{field} {count}" for field, count in usage.tokens.items())
    lines = [
        f"step {number}  agent {attributes.get(SpanAttributes.AGENT_NAME)}  "
        f"status {_status(step)}  attempts {attributes.get(ATTEMPTS)}  "
        f"timestamp {_timestamp(step.start_time)}  duration_ms {_duration_ms(step)}",
        f"  model {usage.model}  {tokens}  cost_usd {usage.cost_text}",
        *_json_block("input", attributes.get(SpanAttributes.INPUT_VALUE)),
        *_json_block("output", attributes.get(SpanAttributes.OUTPUT_VALUE)),
    ]
    # An exception is already in the status line; every other event is listed.
    events = [event for event in step.events if event.name != "exception"]
    if events:
        lines.append("  events:")
    for event in events:
        message = event.attributes.get(EVENT_MESSAGE)
        lines.append(f"    {_timestamp(event.timestamp)}  {event.name}: {message}")
    return lines


def _summary_table(
    root: ReadableSpan, steps: list[tuple[ReadableSpan, _Usage]], case_usage: _Usage
) -> list[str]:
    rows = [_SUMMARY_COLUMNS]
    for number, (step, usage) in enumerate(steps, start=1):
        rows.append(
            [
                str(number),
                str(step.attributes.get(SpanAttributes.AGENT_NAME)),
                step.status.status_code.name,
                str(step.attributes.get(ATTEMPTS)),
                str(_duration_ms(step)),
                *(str(count) for count in usage.tokens.values()),
                usage.cost_text,
                usage.model,
            ]
        )
    # The case's duration, not the sum of its steps: it includes the time between them.
    totals = [str(count) for count in case_usage.tokens.values()]
    rows.append(["total", "", "", "", str(_duration_ms(root)), *totals, case_usage.cost_text, ""])
    return _table(rows)


def _budget_lines(root: ReadableSpan, case_usage: _Usage) -> list[str]:
    """The case's cost and end-to-end latency, each against its budget (DESIGN.md section 13)."""
    if case_usage.unpriced:
        cost_line = f"  cost_usd unknown per case: no price for {', '.join(case_usage.unpriced)}"
    else:
        verdict = cost.against_budget(case_usage.cost_usd, cost.COST_BUDGET_USD)
        cost_line = (
            f"  cost_usd {case_usage.cost_text} per case: "
            f"{verdict} the {cost.COST_BUDGET_USD:g} budget"
        )
    latency_ms = _duration_ms(root)
    verdict = cost.against_budget(latency_ms, cost.REAL_TIME_BUDGET_MS)
    latency_line = (
        f"  latency_ms {latency_ms} end to end: "
        f"{verdict} the {cost.REAL_TIME_BUDGET_MS} real-time budget"
    )
    return [cost_line, latency_line]


def _usage(calls: list[ReadableSpan]) -> _Usage:
    """Tokens and cost summed over the calls that answered. A failed call reports no tokens
    and answered nothing, so it counts toward neither."""
    answered = [call for call in calls if SpanAttributes.LLM_TOKEN_COUNT_PROMPT in call.attributes]
    models = dict.fromkeys(str(call.attributes[SpanAttributes.LLM_MODEL_NAME]) for call in answered)
    tokens = {
        field: sum(int(call.attributes.get(attribute, 0)) for call in answered)
        for field, attribute in _TOKEN_FIELDS.items()
    }
    costs = {call.context.span_id: _call_cost(call) for call in answered}
    unpriced = dict.fromkeys(
        str(call.attributes[SpanAttributes.LLM_MODEL_NAME])
        for call in answered
        if costs[call.context.span_id] is None
    )
    return _Usage(
        model=", ".join(models) or "-",
        tokens=tokens,
        cost_usd=sum(usd for usd in costs.values() if usd is not None),
        unpriced=tuple(unpriced),
    )


def _call_cost(call: ReadableSpan) -> float | None:
    attributes = call.attributes
    return cost.call_cost_usd(
        str(attributes[SpanAttributes.LLM_MODEL_NAME]),
        input_tokens=int(attributes.get(SpanAttributes.LLM_TOKEN_COUNT_PROMPT, 0)),
        cached_input_tokens=int(
            attributes.get(SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ, 0)
        ),
        cache_write_input_tokens=int(
            attributes.get(SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE, 0)
        ),
        output_tokens=int(attributes.get(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION, 0)),
    )


def _combined(usages: list[_Usage]) -> _Usage:
    """Several steps' usage as one, for the case."""
    return _Usage(
        model="",
        tokens={field: sum(usage.tokens[field] for usage in usages) for field in _TOKEN_FIELDS},
        cost_usd=sum(usage.cost_usd for usage in usages),
        unpriced=tuple(dict.fromkeys(model for usage in usages for model in usage.unpriced)),
    )


def _children(
    spans: Sequence[ReadableSpan], parent: ReadableSpan, kind: OpenInferenceSpanKindValues
) -> list[ReadableSpan]:
    """The direct children of ``parent`` of one kind, in the order they started."""
    children = [
        span
        for span in spans
        if span.parent is not None
        and span.parent.span_id == parent.context.span_id
        and span.attributes.get(_KIND) == kind.value
    ]
    return sorted(children, key=lambda span: span.start_time)


def _json_block(label: str, value: object) -> list[str]:
    if value is None:
        return [f"  {label}: -"]
    pretty = json.dumps(json.loads(str(value)), indent=2, ensure_ascii=False)
    return [f"  {label}:", *(f"    {line}" for line in pretty.splitlines())]


def _table(rows: list[list[str]]) -> list[str]:
    """Rows as left-aligned columns, each as wide as its widest cell."""
    widths = [max(len(cell) for cell in column) for column in zip(*rows, strict=True)]
    lines = []
    for row in rows:
        cells = (cell.ljust(width) for cell, width in zip(row, widths, strict=True))
        lines.append(("  " + "  ".join(cells)).rstrip())
    return lines


def _status(span: ReadableSpan) -> str:
    status = span.status
    if status.status_code is StatusCode.ERROR and status.description:
        return f"ERROR ({status.description})"
    return status.status_code.name


def _duration_ms(span: ReadableSpan) -> int:
    return round((span.end_time - span.start_time) / 1_000_000)


def _timestamp(nanoseconds: int) -> str:
    """UTC with milliseconds, e.g. 2026-12-04T14:22:00.100Z."""
    moment = datetime.fromtimestamp(nanoseconds / 1_000_000_000, tz=UTC)
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")
