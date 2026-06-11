"""Command-line interface for running demos and the deep research agent."""

import argparse
import sys

from deep_research.agent.parallel_research import parallel_research
from deep_research.agent.research_agent import run_research
from deep_research.inference.few_shot_cot import few_shot_cot
from deep_research.inference.self_consistency import self_consistent_answer
from deep_research.inference.sequential_revision import sequential_revision
from deep_research.inference.tree_of_thoughts import (
    generic_tree_of_thoughts,
    word_ladder_tree_of_thought,
)
from deep_research.inference.zero_shot_cot import zero_shot_cot


def _cmd_few_shot(args: argparse.Namespace) -> None:
    print(few_shot_cot(args.question))


def _cmd_zero_shot(args: argparse.Namespace) -> None:
    print(zero_shot_cot(args.question))


def _cmd_self_consistency(args: argparse.Namespace) -> None:
    winner, counter = self_consistent_answer(args.question, n=args.samples)
    print("Votes:", counter)
    print("Chosen answer:", winner)


def _cmd_revision(args: argparse.Namespace) -> None:
    print(sequential_revision(args.question, max_steps=args.steps, verbose=True))


def _cmd_word_ladder(args: argparse.Namespace) -> None:
    vocab = set(args.vocab.split(","))
    path = word_ladder_tree_of_thought(args.start, args.goal, vocab)
    print(path)


def _cmd_tot(args: argparse.Namespace) -> None:
    solution, score = generic_tree_of_thoughts(args.question, depth=args.depth, width=args.width)
    print(f"Best solution (score {score}):\n{solution}")


def _cmd_research(args: argparse.Namespace) -> None:
    print(run_research(args.question, verbose=args.verbose))


def _cmd_parallel(args: argparse.Namespace) -> None:
    answers = parallel_research(args.question, n=args.runs)
    for i, answer in enumerate(answers, start=1):
        preview = answer[:300] + ("…" if len(answer) > 300 else "")
        print(f"[Run {i}] {preview}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deep-research",
        description="Inference-time reasoning demos and deep research agent",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("few-shot", help="Few-shot Chain-of-Thought")
    p.add_argument("question")
    p.set_defaults(func=_cmd_few_shot)

    p = sub.add_parser("zero-shot", help="Zero-shot Chain-of-Thought")
    p.add_argument("question")
    p.set_defaults(func=_cmd_zero_shot)

    p = sub.add_parser("self-consistency", help="Self-consistency majority vote")
    p.add_argument("question")
    p.add_argument("--samples", type=int, default=5)
    p.set_defaults(func=_cmd_self_consistency)

    p = sub.add_parser("revision", help="Sequential answer revision")
    p.add_argument("question")
    p.add_argument("--steps", type=int, default=3)
    p.set_defaults(func=_cmd_revision)

    p = sub.add_parser("word-ladder", help="Word-ladder Tree-of-Thoughts (no LLM)")
    p.add_argument("start")
    p.add_argument("goal")
    p.add_argument("--vocab", default="hit,dot,cog,log,dog,lot,lit,hot")
    p.set_defaults(func=_cmd_word_ladder)

    p = sub.add_parser("tot", help="LLM Tree-of-Thoughts search")
    p.add_argument("question")
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--width", type=int, default=2)
    p.set_defaults(func=_cmd_tot)

    p = sub.add_parser("research", help="Deep research agent with web search")
    p.add_argument("question")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=_cmd_research)

    p = sub.add_parser("parallel", help="Parallel multi-run research")
    p.add_argument("question")
    p.add_argument("--runs", type=int, default=3)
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
