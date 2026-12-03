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
- **Traced.** Each run is one trace: a case span, with one agent span per step recording the
  sections the step read and the section it wrote (``tracing.py``).
"""

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from underwriting import tracing
from underwriting.agents.enrichment import enrichment_agent
from underwriting.agents.intake import intake_agent
from underwriting.agents.recommendation import recommendation_agent
from underwriting.agents.risk_scoring import risk_scoring_agent
from underwriting.llm import LLM
from underwriting.repositories import DriverRecordRepository


class CaseState(TypedDict, total=False):
    """The case record. Each section has exactly one writer (DESIGN.md section 5)."""

    case_id: str | None
    application: dict
    intake: dict
    enrichment: dict
    risk: dict
    recommendation: dict


INITIAL_SECTIONS = ("case_id", "application")  # written by run_case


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


def node_specs(llm: LLM, records: DriverRecordRepository) -> list[NodeSpec]:
    """The underwriting steps in pipeline order, bound to their dependencies."""
    return [
        NodeSpec(
            "intake_agent",
            reads=("application",),
            writes="intake",
            run=lambda application: intake_agent(application, llm),
        ),
        NodeSpec(
            "enrichment_agent",
            reads=("intake",),
            writes="enrichment",
            run=lambda intake: enrichment_agent(intake, records, llm),
        ),
        NodeSpec(
            "risk_scoring_agent",
            reads=("intake", "enrichment"),
            writes="risk",
            run=lambda intake, enrichment: risk_scoring_agent(intake, enrichment, llm),
        ),
        NodeSpec(
            "recommendation_agent",
            reads=("intake", "enrichment", "risk"),
            writes="recommendation",
            run=lambda intake, enrichment, risk: recommendation_agent(
                intake, enrichment, risk, llm
            ),
        ),
    ]


def run_case(application: dict, specs: Sequence[NodeSpec], *, run_id: str) -> CaseRun:
    """Run one application through the steps, on a fresh graph and checkpointer.

    The application is validated by the intake agent, not here, so the case ID may be missing.
    """
    _check_order(specs)
    graph = _build_graph(specs).compile(checkpointer=InMemorySaver())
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


def _build_graph(specs: Sequence[NodeSpec]) -> StateGraph:
    graph = StateGraph(CaseState)
    previous = START
    for spec in specs:
        graph.add_node(spec.name, _as_node(spec))
        graph.add_edge(previous, spec.name)
        previous = spec.name
    graph.add_edge(previous, END)
    return graph


def _as_node(spec: NodeSpec) -> Callable[[CaseState], dict]:
    """The single-writer wrapper: the agent gets copies of its declared reads only, and its
    result is written to its own section only. Its span records exactly those reads and that
    write."""

    def node(state: CaseState) -> dict:
        inputs = {section: copy.deepcopy(state[section]) for section in spec.reads}
        with tracing.agent_span(spec.name, state["case_id"], inputs) as span:
            output = spec.run(*inputs.values())
            tracing.record_output(span, {spec.writes: output})
        return {spec.writes: output}

    return node
