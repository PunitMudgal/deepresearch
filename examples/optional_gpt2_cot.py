"""
Optional demo: few-shot CoT on GPT-2 (non-chat base model).

Requires optional dependencies:
    uv sync --extra gpt2
    # or: pip install -e ".[gpt2]"

GPT-2 continues text rather than following instructions; this shows why
instruction-tuned chat models work better for CoT prompting.
"""

import os

import torch
from transformers import pipeline

FEW_SHOT = """Q: If it is 3 PM in London (UTC+0), what time is it in New York (UTC-5)?
A: London is 5 hours ahead, so we subtract 5. The final answer is 10 AM.

Q: A tank holds 60 L of water. It leaks 3 L per hour and is filled at 5 L per hour. How much water after 4 h?
A: Net fill = 5-3 = 2 L/h. 2x4 = 8 L. The final answer is 68 L.
"""

QUESTION = "A rectangle has perimeter 40 cm and width 5 cm. What is its length?"


def main() -> None:
    if torch.cuda.is_available():
        device = 0
    elif torch.backends.mps.is_available():
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        device = "mps"
    else:
        device = -1

    generator = pipeline(
        task="text-generation",
        model="openai-community/gpt2",
        dtype=torch.float16 if device != -1 else torch.float32,
        device=device,
    )

    prompt = f"{FEW_SHOT}Q: {QUESTION}\nA:"

    greedy = generator(prompt, max_new_tokens=128, do_sample=False, use_cache=False)[0][
        "generated_text"
    ]
    sampled = generator(
        prompt,
        max_new_tokens=128,
        do_sample=True,
        top_p=0.9,
        temperature=0.8,
        use_cache=False,
    )[0]["generated_text"]

    print("Greedy decoding:\n", greedy)
    print("\nSampled decoding:\n", sampled)


if __name__ == "__main__":
    main()
