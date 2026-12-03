"""The pipeline: the agents wired as a LangGraph workflow over one shared case record.

State-sharing mechanism (DESIGN.md sections 2-5):

- **Shared state store.** ``CaseState`` is the case record. LangGraph holds it while the case
  runs; every step reads sections from it and writes one section back.
- **Single writer.** Each step is declared once in a ``NodeSpec``: the sections it reads and
  the one section it writes. The node wrapper passes the agent copies of only its reads, and
  stores its result under only its own section, so no agent can change another's data.
- **No stale reads, no lost writes.** Steps run in a fixed order, and ``run_case`` refuses a step
  list in which a step reads a section that no earlier step has written, or writes a section
  ``CaseState`` doesn't declare (LangGraph would drop that write without an error).
- **No context bleed.** Every run gets a fresh graph, a fresh in-memory checkpointer and a unique
  thread ID ``<case_id>:<run_id>``, so nothing from another case or an earlier run carries over.
  The checkpointer snapshots the record after each step; ``run_case`` returns those snapshots
  and then discards it.
- **Fail-safe.** Each step retries transient failures (``retry.py``). A step that gives up
  writes ``escalation`` instead of its own section; the graph then skips every later agent and
  the escalation step refers the case to a human. Nothing a step raises crashes the pipeline,
  and a case with a failed step can never be approved or denied.
- **Traced.** Each run is one trace: a case span, with one agent span per step recording the
  sections the step read, the section it wrote, each failed attempt and any escalation
  (``tracing.py``).
"""

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from underwriting import tracing
from underwriting.agents.enrichment import enrichment_agent
from underwriting.agents.intake import intake_agent
from underwriting.agents.recommendation import recommendation_agent
from underwriting.agents.risk_scoring import risk_scoring_agent
from underwriting.errors import StepFailed
from underwriting.llm import LLM
from underwriting.repositories import DriverRecordRepository
from underwriting.retry import RetryPolicy, call_with_retry


class CaseState(TypedDict, total=False):
    """The case record. Each section has exactly one writer on any path (DESIGN.md section 5):
    ``recommendation`` is written by the recommendation agent or, after a failure, by the
    escalation step; ``escalation`` by the step that failed."""

    case_id: str | None
    application: dict
    intake: dict
    enrichment: dict
    risk: dict
    recommendation: dict
    escalation: dict


INITIAL_SECTIONS = ("case_id", "application")  # written by run_case
ESCALATION_STEP = "escalation"
DEFAULT_RETRY = RetryPolicy()


@dataclass(frozen=True)
class NodeSpec:
    """One step: the agent it runs, the sections it reads (passed to ``run`` in this order) and
    the one section it writes."""

    name: str
    reads: tuple[str, ...]
    writes: str
    run: Callable[..., dict]


@dataclass(frozen=True)
class CaseRun:
    """One run of one case: the final record, the record after each step (the first snapshot is
    the initial record), and the run's thread ID."""

    state: CaseState
    snapshots: list[CaseState]
    thread_id: str


def node_specs(
    llm: LLM, records: DriverRecordRepository, *, step_llms: Mapping[str, LLM] | None = None
) -> list[NodeSpec]:
    """The underwriting steps in pipeline order, bound to their dependencies.

    ``step_llms`` gives a step its own LLM, by step name (the failure demo injects faults this
    way); every other step uses ``llm``.
    """
    own_llms = dict(step_llms or {})

    def llm_for(step: str) -> LLM:
        return own_llms.get(step, llm)

    specs = [
        NodeSpec(
            "intake_agent",
            reads=("application",),
            writes="intake",
            run=lambda application: intake_agent(application, llm_for("intake_agent")),
        ),
        NodeSpec(
            "enrichment_agent",
            reads=("intake",),
            writes="enrichment",
            run=lambda intake: enrichment_agent(intake, records, llm_for("enrichment_agent")),
        ),
        NodeSpec(
            "risk_scoring_agent",
            reads=("intake", "enrichment"),
            writes="risk",
            run=lambda intake, enrichment: risk_scoring_agent(
                intake, enrichment, llm_for("risk_scoring_agent")
            ),
        ),
        NodeSpec(
            "recommendation_agent",
            reads=("intake", "enrichment", "risk"),
            writes="recommendation",
            run=lambda intake, enrichment, risk: recommendation_agent(
                intake, enrichment, risk, llm_for("recommendation_agent")
            ),
        ),
    ]
    unknown = sorted(set(own_llms) - {spec.name for spec in specs})
    if unknown:
        raise ValueError(f"step_llms names steps that don't exist: {', '.join(unknown)}")
    return specs


def run_case(
    application: dict,
    specs: Sequence[NodeSpec],
    *,
    run_id: str,
    retry: RetryPolicy = DEFAULT_RETRY,
) -> CaseRun:
    """Run one application through the steps, on a fresh graph and checkpointer.

    Each step is retried as ``retry`` says. The application is validated by the intake agent,
    not here, so the case ID may be missing.
    """
    _check_order(specs)
    graph = _build_graph(specs, retry).compile(checkpointer=InMemorySaver())
    case_id = application.get("case_id")
    thread_id = f"{case_id}:{run_id}"
    config = {"configurable": {"thread_id": thread_id}}
    with tracing.case_span(case_id, run_id, application):
        state = graph.invoke({"case_id": case_id, "application": application}, config)
    history = reversed(list(graph.get_state_history(config)))
    # Step -1 is LangGraph's empty input checkpoint; step 0 is the initial record.
    snapshots = [snapshot.values for snapshot in history if snapshot.metadata["step"] >= 0]
    return CaseRun(state=state, snapshots=snapshots, thread_id=thread_id)


def _check_order(specs: Sequence[NodeSpec]) -> None:
    """Every section has one writer, and no step reads a section before a step writes it.

    Steps may only write sections ``CaseState`` declares: LangGraph silently drops any other.
    """
    written = set(INITIAL_SECTIONS)
    for spec in specs:
        unwritten = [section for section in spec.reads if section not in written]
        if unwritten:
            raise ValueError(f"{spec.name} reads {', '.join(unwritten)} before any step writes it")
        if spec.writes not in CaseState.__annotations__:
            raise ValueError(f"{spec.name} writes {spec.writes}, which CaseState does not declare")
        if spec.writes in written:
            raise ValueError(f"{spec.name} writes {spec.writes}, which already has a writer")
        written.add(spec.writes)


def _build_graph(specs: Sequence[NodeSpec], retry: RetryPolicy) -> StateGraph:
    """The steps in order. After each one, a step that wrote ``escalation`` goes to the
    escalation step instead of the next agent."""
    escalation = NodeSpec(
        ESCALATION_STEP, reads=("escalation",), writes="recommendation", run=_escalate
    )
    graph = StateGraph(CaseState)
    for spec in [*specs, escalation]:
        graph.add_node(spec.name, _as_node(spec, retry))
    graph.add_edge(START, specs[0].name)
    following = [spec.name for spec in specs[1:]] + [END]
    for spec, next_step in zip(specs, following, strict=True):
        graph.add_conditional_edges(spec.name, _next_step(next_step), [next_step, ESCALATION_STEP])
    graph.add_edge(ESCALATION_STEP, END)
    return graph


def _next_step(next_step: str) -> Callable[[CaseState], str]:
    def route(state: CaseState) -> str:
        return ESCALATION_STEP if "escalation" in state else next_step

    return route


def _as_node(spec: NodeSpec, retry: RetryPolicy) -> Callable[[CaseState], dict]:
    """The single-writer wrapper: each attempt of the agent gets fresh copies of its declared
    reads only, and its result is written to its own section only. A step that gives up writes
    ``escalation`` instead. Its span records exactly those reads and that write."""

    def node(state: CaseState) -> dict:
        reads = {section: state[section] for section in spec.reads}  # the span records them now

        def attempt() -> dict:
            return spec.run(*copy.deepcopy(list(reads.values())))

        try:
            with tracing.agent_span(spec.name, state["case_id"], reads) as span:
                output = call_with_retry(attempt, retry)
                tracing.record_output(span, {spec.writes: output})
        except StepFailed as failure:
            return {"escalation": _escalation(spec.name, failure)}
        return {spec.writes: output}

    return node


def _escalation(step: str, failure: StepFailed) -> dict:
    return {
        "needs_human_review": True,
        "failed_step": step,
        "reason": failure.reason,
        "attempts": failure.attempts,
        "errors": failure.errors,
    }


def _escalate(escalation: dict) -> dict:
    """The fail-safe decision for a case with a failed step: refer it to a human underwriter.

    Shaped like the recommendation agent's output, so every case ends with the same fields.
    """
    attempts = escalation["attempts"]
    plural = "" if attempts == 1 else "s"
    cause = f"{escalation['failed_step']} failed after {attempts} attempt{plural}"
    tracing.add_event("escalated", f"refer, needs_human_review = true ({cause})")
    return {
        "decision": "refer",
        "allowed_decisions": ["refer"],
        "rules_triggered": [f"refer: {cause}"],
        "rationale": (
            f"The case could not be underwritten automatically: {cause} "
            f"({escalation['reason']}; last error {escalation['errors'][-1]}). "
            "A human underwriter must review it."
        ),
        "needs_human_review": True,
        "decided_by": "escalation",
    }
