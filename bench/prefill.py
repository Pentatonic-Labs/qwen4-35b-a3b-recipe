#!/usr/bin/env python3
"""Prompt processing speed at about 2k, 8k and 32k prompt tokens.

    python3 prefill.py OUT.json [tokens ...]

max_tokens 1; one warm-up then the median of 3. Each request starts with a different prefix, so the
prompt cache cannot answer it. The text is generated, not taken from anywhere.
"""
import json
import statistics
import sys
import time

from common import completion


def main():
    out, sizes = sys.argv[1], [int(x) for x in sys.argv[2:]] or [2048, 8192, 32768]
    result = {}
    for target in sizes:
        words = " ".join(f"Section {i}: item {i * 7 % 101} weighs {50 + i * 13 % 900} grams and ships on day {i % 28}."
                         for i in range(target // 4 + 100))
        text = words[:int(target / 0.4)]  # about 0.4 tokens per character of this text
        rates = []
        for rep in range(4):
            start = time.time()
            usage = completion(f"R{target}-{rep}. {text}", 1)["usage"]
            rates.append(usage["prompt_tokens"] / (time.time() - start))
        row = {"prompt_tokens": usage["prompt_tokens"], "tok_s": round(statistics.median(rates[1:]))}
        result[str(target)] = row
        print(row, flush=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
