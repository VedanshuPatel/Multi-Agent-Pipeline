"""The command line: ``python -m underwriting run``.

``run`` underwrites every application from the applications repository, one case at a time.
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

from underwriting.bootstrap import (
    build_applications,
    build_driver_records,
    build_llm,
    build_tracer_provider,
)
from underwriting.config import Settings
from underwriting.pipeline import CaseState, NodeSpec, node_specs, run_case


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command, wire everything from the environment (and `.env`), and run it."""
    _parser().parse_args(argv)
    load_dotenv()
    settings = Settings.from_env(os.environ)
    provider = build_tracer_provider(settings)
    trace.set_tracer_provider(provider)
    try:
        specs = node_specs(build_llm(settings), build_driver_records(settings))
        underwrite_all(
            build_applications(settings).list(), specs, run_id=_run_id(), stream=sys.stdout
        )
    finally:
        provider.shutdown()  # sends any spans still queued for Phoenix
    return 0


def underwrite_all(
    applications: Iterable[dict], specs: Sequence[NodeSpec], *, run_id: str, stream: TextIO
) -> None:
    """Underwrite each application in turn, printing its result line after its trace."""
    for application in applications:
        state = run_case(application, specs, run_id=run_id).state
        stream.write(result_line(state) + "\n\n")


def result_line(state: CaseState) -> str:
    """The outcome of one case on one line: decision, risk, human review and the rules behind
    the decision."""
    recommendation = state["recommendation"]
    risk = state["risk"]
    rules = "; ".join(recommendation["rules_triggered"]) or "none"
    review = str(recommendation["needs_human_review"]).lower()
    return (
        f"result {state['case_id']}  decision {recommendation['decision']}  "
        f"risk_score {risk['risk_score']} ({risk['risk_level']})  "
        f"needs_human_review {review}  rules_triggered {rules}"
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m underwriting",
        description="Multi-agent personal auto underwriting pipeline.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("run", help="underwrite every application, printing each case's trace")
    return parser


def _run_id() -> str:
    """One ID per invocation, readable in traces; with the case ID it makes each thread unique."""
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
