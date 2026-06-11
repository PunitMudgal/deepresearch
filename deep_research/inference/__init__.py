"""Inference-time scaling: CoT, self-consistency, revision, and tree search."""

from deep_research.inference.few_shot_cot import few_shot_cot
from deep_research.inference.self_consistency import self_consistent_answer
from deep_research.inference.sequential_revision import sequential_revision
from deep_research.inference.tree_of_thoughts import (
    generic_tree_of_thoughts,
    word_ladder_tree_of_thought,
)
from deep_research.inference.zero_shot_cot import zero_shot_cot

__all__ = [
    "few_shot_cot",
    "zero_shot_cot",
    "self_consistent_answer",
    "sequential_revision",
    "word_ladder_tree_of_thought",
    "generic_tree_of_thoughts",
]
