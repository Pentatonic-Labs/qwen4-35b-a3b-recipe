#!/usr/bin/env python3
"""Time to first token on short chat prompts, streaming, thinking off.

    python3 ttft.py OUT.json

One warm-up, then 5 rounds of 2 prompts; reports the median.
"""
import json
import statistics
import sys
import time

from common import post

PROMPTS = ["What is the capital of France? Answer in one sentence.", "Write a Python function that reverses a string."]


def first_token_seconds(prompt):
    start = time.time()
    stream = post("/chat/completions", {"messages": [{"role": "user", "content": prompt}], "max_tokens": 200,
                                        "temperature": 0, "top_k": 1, "stream": True, "reasoning_effort": "none"})
    first = None
    for line in stream:
        line = line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        choices = json.loads(line[5:]).get("choices")
        if first is None and choices and choices[0]["delta"].get("content"):
            first = time.time() - start
    return first


def main():
    first_token_seconds(PROMPTS[0])
    times = [first_token_seconds(p) for _ in range(5) for p in PROMPTS]
    result = {"median_s": round(statistics.median(times), 3), "all_s": [round(t, 3) for t in times]}
    print(result["median_s"], "s")
    with open(sys.argv[1], "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
