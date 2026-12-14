#!/usr/bin/env python3
"""Decode speed: aggregate generated tokens per second at 1, 4, 8 and 16 streams, code and prose prompts.

    python3 decode.py OUT.json [streams ...]

Greedy, 256 tokens per request, median of 3 rounds. Start the server with PARALLEL at least as large as
the largest stream count.
"""
import concurrent.futures as cf
import json
import statistics
import sys
import time

from common import completion

PROMPTS = {
    "code": [
        "Write a Python function that merges two sorted lists into one sorted list, with a docstring and tests.\n\ndef merge_sorted(a, b):",
        "Implement an LRU cache class in Python with get and put in O(1), then show a usage example.\n\nclass LRUCache:",
        "Write a Rust function that parses a CSV line into fields, handling quoted commas, with unit tests.\n\nfn parse_line(",
        "Write a TypeScript debounce function with generics and explain its types.\n\nfunction debounce",
    ],
    "prose": [
        "The history of the printing press began in the fifteenth century, when Johannes Gutenberg",
        "In the early hours of the morning the old lighthouse keeper climbed the spiral stairs, as he had every day for forty years, and",
        "The causes of the French Revolution were many and tangled. First among them was",
        "A good cup of tea depends on three things: the water, the leaf, and the patience of the person who",
    ],
}


def main():
    out, streams = sys.argv[1], [int(k) for k in sys.argv[2:]] or [1, 4, 8, 16]
    result = {}
    for kind, prompts in PROMPTS.items():
        completion(prompts[0], 256)  # warm up
        for k in streams:
            rates, drafted, accepted = [], 0, 0
            for _ in range(3):
                start = time.time()
                with cf.ThreadPoolExecutor(k) as pool:
                    replies = list(pool.map(lambda i: completion(prompts[i % len(prompts)], 256), range(k)))
                rates.append(sum(r["usage"]["completion_tokens"] for r in replies) / (time.time() - start))
                for r in replies:
                    spec = r.get("speculative") or {}
                    drafted += spec.get("drafted", 0)
                    accepted += spec.get("accepted", 0)
            row = {"tok_s": round(statistics.median(rates), 1), "rounds": [round(r, 1) for r in rates],
                   "draft_accept": round(accepted / drafted, 3) if drafted else None}
            result[f"{kind}_{k}"] = row
            print(f"{kind} {k} streams: {row['tok_s']} tok/s", flush=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
