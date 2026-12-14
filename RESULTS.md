# Results

> **Pending.** The measurement of this exact build is running. Every cell marked _pending_ is filled from it, and nothing from any other build is used.

## The build measured

| | |
|---|---|
| engine | upstream TensorFold `1ce28b9630b8a76c5a218bcc0b10d3fe15d7537e`, built with `-Dflashnext-qwen4-moe` |
| weights | Pentatonic-Labs/Qwen4-35B-A3B-NVFP4 (hashes in its `SHA256SUMS`) |
| settings | as `serve.sh`: bf16 KV, MTP drafts, vision on, reasoning effort low, `TF_FLASHNEXT_PREFILL_MTP_LEAN=1`, cores 5-9 and 15-19 |
| machine | one NVIDIA DGX Spark (GB10) |

## Speed

**Decode**, aggregate generated tokens per second. Greedy, 256 tokens per request, median of 3 rounds (`bench/decode.py`).

| streams | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| code prompts | _pending_ | _pending_ | _pending_ | _pending_ |
| prose prompts | _pending_ | _pending_ | _pending_ | _pending_ |

**Prompt processing**, tokens per second, one output token, median of 3 (`bench/prefill.py`).

| prompt | 2k | 8k | 32k |
|---|---|---|---|
| tokens per second | _pending_ | _pending_ | _pending_ |

**Time to first token**, short chat prompt, thinking off, median of 10 (`bench/ttft.py`): _pending_.

**GPU process memory** (`bench/memory.sh`): idle _pending_, peak at 8 streams _pending_.

## Exactness

Method (`exactness/run.sh`): three servers, one after another, on the same build and weights.

| check | method | result |
|---|---|---|
| drafted equals undrafted, greedy | same prompts with and without drafting: short, long (about 10k tokens, cold and cached) and multi-turn; generated text compared | _pending_ |
| drafted equals undrafted, seeded sampling | temperature 1.0, top-p 0.95, top-k 20; 16 seeds x 4 prompts x 256 tokens | _pending_ (of 64) |
| drafted equals undrafted, with penalties | presence 0.5 and frequency 0.3, greedy, 4 prompts | _pending_ |
| concurrent equals alone | each prompt alone, then 8 requests at once | _pending_ |
| vision on equals vision off, for text | every text reply above, `--vision` on and off | _pending_ |
| images, drafted equals undrafted | six public pictures | _pending_ |

## Capacity

What starts on one box, with an explicit prompt cache. "Filled" means every conversation slot was then filled to its context with no errors.

| context per conversation | prompt cache | most conversations that start | filled |
|---|---|---|---|
| 131,072 | 8 GiB | _pending_ | _pending_ |
| 131,072 | 24 GiB | _pending_ | _pending_ |
| 262,144 | 8 GiB | _pending_ | _pending_ |
| 262,144 | 24 GiB | _pending_ | _pending_ |

## SeesaBench

[SeesaBench](https://bench.seesa.ai) scores models on office tasks, some of which can only be done by reading page images. We ran the recipe against the leaderboard's task suite and scored it with the leaderboard's own scoring code and weights. It is our own run, not an entry on the board.

Scores are out of 100. "600 s limit" counts an attempt that took longer than the board's time limit as a failure; our client allowed longer.

| | score | score, 600 s limit | place among the board's models |
|---|---|---|---|
| this recipe, effort low | _pending_ | _pending_ | _pending_ |
| this recipe, default effort | _pending_ | _pending_ | _pending_ |
| Qwen4-35B-A3B, cloud API (the board's entry) | _pending_ | - | _pending_ |

By category: _pending_.

Read small differences with care: the suite is small, and the gap to the cloud entry has to be read with its uncertainty range (_pending_).
