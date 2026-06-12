"""Command-line interface for the deep research agent."""

import argparse
import sys

from deep_research.agent.parallel_research import parallel_research
from deep_research.agent.research_agent import run_research


def _cmd_research(args: argparse.Namespace) -> None:
    print(run_research(args.question, model=args.model, verbose=args.verbose))


def _cmd_parallel(args: argparse.Namespace) -> None:
    answers = parallel_research(args.question, n=args.runs, model=args.model)
    for i, answer in enumerate(answers, start=1):
        preview = answer[:400] + ("…" if len(answer) > 400 else "")
        print(f"[Run {i}] {preview}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deep-research",
        description="A ReAct deep-research agent (Groq + web search)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("research", help="Run the deep research agent")
    p.add_argument("question")
    p.add_argument("--model", default=None, help="Override the Groq model")
    p.add_argument("-v", "--verbose", action="store_true", help="Print the full ReAct trace")
    p.set_defaults(func=_cmd_research)

    p = sub.add_parser("parallel", help="Run several independent research agents in parallel")
    p.add_argument("question")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--model", default=None, help="Override the Groq model")
    p.set_defaults(func=_cmd_parallel)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
