# Results

Every number here was measured on the build and weights this recipe pins, on one NVIDIA DGX Spark (GB10). Nothing from any other build is used.

## The build measured

| | |
|---|---|
| engine | upstream TensorFold `1ce28b9630b8a76c5a218bcc0b10d3fe15d7537e`, built with `-Dflashnext-qwen4-moe` |
| weights | PentatonicLabs/Qwen4-35B-A3B-NVFP4 (hashes in its `SHA256SUMS`) |
| settings | as `serve.sh`: bf16 KV, MTP drafts, vision on, reasoning effort low, `TF_FLASHNEXT_PREFILL_MTP_LEAN=1`, cores 5-9 and 15-19 |
| machine | one NVIDIA DGX Spark (GB10) |

## Speed

**Decode**, aggregate generated tokens per second. Greedy, 256 tokens per request, median of 3 rounds (`bench/decode.py`). 65,536-token context, 16 streams maximum, 8 GiB prompt cache. Two server starts; each figure is their mean, and the two agree within 1%.

| streams | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| code prompts | 94 | 195 | 331 | 510 |
| prose prompts | 79 | 167 | 285 | 438 |

**Prompt processing**, tokens per second, one output token, median of 3 (`bench/prefill.py`).

| prompt | 2k | 8k | 32k |
|---|---|---|---|
| tokens per second | 4,250 | 4,210 | 4,090 |

**Time to first token**, short chat prompt, thinking off, median of 10 (`bench/ttft.py`): 0.04 s.

**GPU process memory** (`bench/memory.sh`): 26.0 GiB idle, 30.6 GiB peak during the speed run (up to 16 streams).

## Exactness

Method (`exactness/run.sh`): three servers, one after another, on the same build and weights.

| check | method | result |
|---|---|---|
| drafted equals undrafted, greedy | same prompts with and without drafting: short, long (about 10k tokens, cold and cached) and multi-turn; generated text compared | identical, with vision off and on |
| drafted equals undrafted, seeded sampling | temperature 1.0, top-p 0.95, top-k 20; 16 seeds x 4 prompts x 256 tokens | 64 / 64 identical |
| drafted equals undrafted, with penalties | presence 0.5 and frequency 0.3, greedy, 4 prompts | identical |
| concurrent equals alone | each prompt alone, then 8 requests at once | 8 / 8 match |
| vision on equals vision off, for text | every text reply above, `--vision` on and off | identical |
| images, drafted equals undrafted | six public pictures | 6 / 6 identical |

A wider image check (29 cases: single images, several images, long text around an image, follow-up turns, with the prompt cache off) also matched 29 / 29.

## Capacity

What starts on one box, with an explicit prompt cache.

| context per conversation | prompt cache | most conversations that start | memory per stream |
|---|---|---|---|
| 131,072 | 8 GiB | 22 (23 is refused) | 3.44 GiB |
| 131,072 | 24 GiB | 22 | 3.44 GiB |
| 262,144 | 8 GiB | 11 (12 is refused) | 6.62 GiB |
| 262,144 | 24 GiB | 11 | 6.62 GiB |

At the maximum the server trims the prompt cache (to about 1 GiB at 22 streams, 3.8 GiB at 11).

Filling every slot at the maximum was not run. What was run: 16 conversations at 131,072, each filled with a prompt of about 128,000 tokens at once, twice — 32 / 32 completed with at least 16 GiB of memory left.

## SeesaBench

[SeesaBench](https://bench.seesa.ai) scores models on office tasks, some of which can only be done by reading page images. We ran the recipe against the leaderboard's own scorer and difficulty weights (suite `1ae90b84dbb8`, 35 models on the board). 64 tasks x 3 repeats, temperature 0, 32,000 tokens maximum.

Scores are out of 100. "600 s limit" counts an attempt that took longer than the board's time limit as a failure; our client allowed 3,600 s.

| | score | score, 600 s limit | place among the board's models |
|---|---|---|---|
| this recipe, effort low | 65.0 | 61.5 | 10th (13th with the limit) |
| this recipe, default effort | 61.0 | 57.3 | 14th (15th with the limit) |
| Qwen4-35B-A3B, cloud API (the board's entry) | 65.5 | – | 9th |

Latency, median / 90th percentile: 84 s / 424 s at low effort, 130 s / 704 s at default effort, against 31 s / 135 s for the cloud entry.

Read small differences with care. The suite is small, and against the cloud entry the paired 95% range is -12.2 to +10.6 points at low effort and -13.9 to +4.5 at default effort: neither differs clearly from it. The board does not record the cloud entry's provider or precision.

**These scores were measured with `--context 340000 --parallel 8`**, so that the board's longest tasks fit. The recipe's default window is 131,072 tokens; see the note below before raising it.

By category: _to be filled from the run's category tables._

## A fault at very long context

At `--context 340000 --parallel 8` with drafting on, a prompt of about 300,000 tokens arriving while the other streams are generating faulted the server (`CUDA_ERROR_ILLEGAL_ADDRESS`, GPU MMU fault) in 3 of 5 runs. Every in-flight reply failed and the process exited.

| settings | long prompt | faulted |
|---|---|---|
| 340,000 context, 8 streams, drafts on | ~300k | 3 of 5 |
| the same, lean prefill off | ~300k | 4 of 5 |
| the same, `--no-drafts` | ~300k | 0 of 5 |
| 131,072 context, 16 streams | 122k–130k | 0 of 9 |
| 262,144 context, 11 streams | 251k–256k | 0 of 6 |

It needs drafting on, as far as five runs show, and it is not the lean-prefill setting. The shorter-context rows are not proof that those sizes are safe: in several of the 131k runs the long prompt was refused for exceeding the window, and the same error was seen once on an older engine commit after a 134k prompt at a 340k window.

The recipe's defaults (131,072 tokens, 8 conversations) are below the configuration that faulted. If you raise `CONTEXT` towards 340,000, either keep `PARALLEL` low or run with `DRAFTS=0`.
