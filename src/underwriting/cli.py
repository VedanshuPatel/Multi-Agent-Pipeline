"""The command line.

- ``python -m underwriting run`` underwrites every application from the applications
  repository, one case at a time.
- ``python -m underwriting demo-failure --mode recover|fallback|exhaust [--case APP-1001]`` is
  the SCOPE Part 5 failure simulation: it injects timeouts into the risk scoring agent's LLM
  and underwrites one case.

Each case's trace prints the moment the case finishes, followed by its result line.
"""

import argparse
import os
import sys
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from typing import TextIO

from dotenv import load_dotenv
from opentelemetry import trace

from underwriting import faults
from underwriting.bootstrap import (
    build_applications,
    build_driver_records,
    build_llm,
    build_retry_policy,
    build_tracer_provider,
)
from underwriting.config import Settings
from underwriting.pipeline import DEFAULT_RETRY, CaseState, NodeSpec, node_specs, run_case
from underwriting.retry import RetryPolicy

DEMO_STEP = "risk_scoring_agent"  # SCOPE's own example of a failing agent
# Normally approved, so the demo shows the case most at risk of a wrong approval being referred.
DEFAULT_DEMO_CASE = "APP-1001"


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command, wire everything from the environment (and `.env`), and run it."""
    parser = _parser()
    args = parser.parse_args(argv)
    load_dotenv()
    settings = Settings.from_env(os.environ)
    applications = build_applications(settings).list()
    step_llms = None
    if args.command == "demo-failure":
        try:
            applications = [select_case(applications, args.case)]
        except ValueError as error:
            parser.error(str(error))  # exits with status 2
    provider = build_tracer_provider(settings)
    trace.set_tracer_provider(provider)
    try:
        llm = build_llm(settings)
        if args.command == "demo-failure":
            step_llms = {DEMO_STEP: faults.faulty_llm(args.mode, llm)}
        specs = node_specs(llm, build_driver_records(settings), step_llms=step_llms)
        retry = build_retry_policy(settings)
        underwrite_all(applications, specs, run_id=_run_id(), stream=sys.stdout, retry=retry)
    finally:
        provider.shutdown()  # sends any spans still queued for Phoenix
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return _parser().parse_args(argv)


def underwrite_all(
    applications: Iterable[dict],
    specs: Sequence[NodeSpec],
    *,
    run_id: str,
    stream: TextIO,
    retry: RetryPolicy = DEFAULT_RETRY,
) -> None:
    """Underwrite each application in turn, printing its result line after its trace."""
    for application in applications:
        state = run_case(application, specs, run_id=run_id, retry=retry).state
        stream.write(result_line(state) + "\n\n")


def result_line(state: CaseState) -> str:
    """The outcome of one case on one line: decision, risk, human review and the rules behind
    the decision. A case escalated before risk scoring has no score."""
    recommendation = state["recommendation"]
    risk = state.get("risk")
    score = f"{risk['risk_score']} ({risk['risk_level']})" if risk else "-"
    rules = "; ".join(recommendation["rules_triggered"]) or "none"
    review = str(recommendation["needs_human_review"]).lower()
    return (
        f"result {state['case_id']}  decision {recommendation['decision']}  "
        f"risk_score {score}  needs_human_review {review}  rules_triggered {rules}"
    )


def select_case(applications: Sequence[dict], case_id: str) -> dict:
    """The application with this case ID."""
    for application in applications:
        if application.get("case_id") == case_id:
            return application
    known = ", ".join(str(application.get("case_id")) for application in applications)
    raise ValueError(f"unknown case {case_id}; known cases: {known}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m underwriting",
        description="Multi-agent personal auto underwriting pipeline.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("run", help="underwrite every application, printing each case's trace")
    demo = commands.add_parser(
        "demo-failure", help="simulate a failing risk scoring agent on one case (SCOPE Part 5)"
    )
    demo.add_argument(
        "--mode",
        required=True,
        choices=faults.FAILURE_MODES,
        help="recover: the first attempt fails and the retry succeeds; "
        "fallback: Azure fails and OVH answers; "
        "exhaust: every attempt fails and the case is referred to a human",
    )
    demo.add_argument(
        "--case", default=DEFAULT_DEMO_CASE, help="the case to underwrite (default: %(default)s)"
    )
    return parser


def _run_id() -> str:
    """One ID per invocation, readable in traces; with the case ID it makes each thread unique."""
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
