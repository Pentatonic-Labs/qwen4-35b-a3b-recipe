# Qwen4-35B-A3B on one DGX Spark

The Pentatonic Labs recipe for serving [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), text and images, on a single NVIDIA DGX Spark:

- **4-bit weights**: [PentatonicLabs/Qwen4-35B-A3B-NVFP4](https://huggingface.co/PentatonicLabs/Qwen4-35B-A3B-NVFP4) (about 33 GB, NVFP4 experts and MXFP8 linears), and the [script that makes them](export/).
- **Upstream [TensorFold](https://github.com/ashhart/TensorFold)**, pinned to one commit. No fork, no patches.
- **The model's own draft head** drafts tokens that the model verifies, so drafting changes speed and not the answer.
- An OpenAI-compatible API, with tool calls, JSON-schema replies and image input.

Measured numbers and how they were taken: [RESULTS.md](RESULTS.md).

## Results

One NVIDIA DGX Spark (GB10), the pinned engine and weights, bf16 KV, drafting on, vision on.

**Speed.** Decode is aggregate generated tokens per second, greedy, 256 tokens per request, median of 3 rounds at a 65,536-token window.

| conversations at once | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| code prompts | 94 | 195 | 331 | 510 |
| prose prompts | 79 | 167 | 285 | 438 |

Prompt reading, tokens per second, one request at a time:

| prompt | 2k | 8k | 32k |
|---|---|---|---|
| tokens per second | 4,250 | 4,210 | 4,090 |

First token on a short chat prompt: 0.04 s. GPU process memory: 26.0 GiB idle, 30.6 GiB peak during the speed run.

**Drafting changes speed, not the answer.**

| check | result |
|---|---|
| drafted vs undrafted, greedy (short, long, multi-turn) | identical, with vision off and on |
| drafted vs undrafted, seeded sampling (temperature 1.0, 16 seeds x 4 prompts) | 64 / 64 identical |
| drafted vs undrafted, with presence and frequency penalties | identical |
| 8 at once vs one at a time | 8 / 8 match |
| vision on vs off, text requests | identical |
| images, drafted vs undrafted | 6 / 6 identical (29 / 29 on a wider image set) |

**Room.** What starts on one box:

| context per conversation | most conversations that start | memory per conversation |
|---|---|---|
| 131,072 | 22 (23 is refused) | 3.44 GiB |
| 262,144 | 11 (12 is refused) | 6.62 GiB |

**Quality.** [SeesaBench](https://bench.seesa.ai) scores models on office tasks, some of which can only be done by reading a page image. These are our own runs with the board's scorer and weights (suite `1ae90b84dbb8`, 35 models on the board), 64 tasks x 3 repeats, temperature 0.

| | score /100 | place on the board | with the board's 600 s limit |
|---|---|---|---|
| this recipe, reasoning effort low | 65.0 | 10th | 61.5, 13th |
| this recipe, default effort | 61.0 | 14th | 57.3, 15th |
| Qwen4-35B-A3B, cloud API (the board's entry) | 65.5 | 9th | – |

Read the gap to the cloud entry with its uncertainty: the paired 95% range is -12.2 to +10.6 points at low effort and -13.9 to +4.5 at default effort. Neither differs clearly from it, and the point estimates are below it. The board does not record the cloud entry's provider or precision.

These scores were measured with `CONTEXT=340000 PARALLEL=8`, so the board's longest tasks fit. The default window is 131,072; see the fault note in [RESULTS.md](RESULTS.md#a-fault-at-very-long-context) before raising it that far.

## What we learned making it

- **Decode here is not bound by the routed experts.** Cutting the experts a token takes from 8 to 6 bought 7% at eight conversations and 6% at one, and 4 was no better than 6. On this model and box the output head, the draft head, attention and the KV cache carry a large share of the per-token cost. (Measured on a build with an extra routing width; this recipe routes 8.)
- **Context length costs about a third of your speed.** At eight conversations, per-conversation decode fell from 49 tokens/s on a 59-token prompt to 34 on a 29,000-token one. Long documents are read and answered correctly; they are just slower per token.
- **An 8-bit KV cache buys room, not speed.** A variant build held 35 conversations at 131,072 and 19 at 262,144 instead of 22 and 11, and decoded about 9% slower at a 29,000-token context. It is not in this recipe.
- **The weights need no calibration data.** They are weight-only per-block maximum scaling, so the published files can be rebuilt from the public BF16 checkpoint with `export/export_nvfp4.py`.
- **The vision tower is left alone.** All 333 vision tensors stay in BF16, byte for byte as Qwen shipped them, as do the router, norms and embeddings.
- **Long answers dominate the wall clock.** The slowest SeesaBench attempts each generated about 30,000 tokens; at eight conversations that is 15 minutes, whatever the prompt length.


## What you need

| | |
|---|---|
| machine | NVIDIA DGX Spark, or another GB10 box with about 120 GB of unified memory |
| disk | about 40 GB for the weights and build |
| software | Linux with the NVIDIA driver, CUDA 13.0 (`nvcc`), [Zig 0.17.0](https://ziglang.org/download/), git, curl, cmake, a C/C++ compiler, and the Hugging Face CLI (`pip install -U huggingface_hub`) |

## Quick start

```sh
git clone https://github.com/Pentatonic-Labs/qwen4-35b-a3b-recipe
cd qwen4-35b-a3b-recipe
./setup.sh      # builds TensorFold at the pinned commit, downloads and checks the weights
./serve.sh      # http://127.0.0.1:8080/v1, model name qwen4-35b-a3b
```

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Explain MoE models in two sentences."}]
}'
```

Images go in as OpenAI `image_url` parts with a base64 `data:` URL (PNG, JPEG or WebP).

The server listens on loopback only and has no authentication of its own here. Put an authenticating proxy in front of it before anything else can reach it: `serve.sh` refuses to bind anything but loopback unless you set `ALLOW_PUBLIC_BIND=1`.

## What serve.sh sets

| setting | value | change with |
|---|---|---|
| context per conversation | 131,072 tokens | `CONTEXT` |
| conversations decoded at once | 8 | `PARALLEL` |
| prompt cache | 8 GiB | `PROMPT_CACHE_GIB` |
| reasoning effort, when a request names none | low | `EFFORT` |
| image input | on, up to 64 images a request | `VISION=0` for text only |
| speculative drafting | on | `DRAFTS=0` |
| `TF_FLASHNEXT_PREFILL_MTP_LEAN` | 1: keeps less of the draft head's state while reading a prompt | environment |
| CPU pinning | cores 5-9 and 15-19, the GB10's fast cores | `CPUSET` |

The KV cache is bf16, the engine's default. `./serve.sh print` shows the exact command.

The most conversations and the longest context that fit on one box are in [RESULTS.md](RESULTS.md#capacity).

## Check it yourself

```sh
exactness/run.sh                      # drafted vs undrafted, concurrent vs alone, images on vs off
python3 bench/decode.py decode.json   # with serve.sh running, PARALLEL=16 for the 16-stream row
python3 bench/prefill.py prefill.json
python3 bench/ttft.py ttft.json
```

The checks and benches use generated text, a few short prompts and public Wikimedia pictures.

## Limits

- The weights are 4-bit: replies are not identical to the BF16 model's.
- Greedy output can differ between numerically different setups (another KV precision, another engine version or build).
- All images in one request share 4,096 image tokens, so each page of a long document is read at low resolution. Video is not served by this recipe.
- The speed tables are for requests with no presence or frequency penalty.
- Only the GB10 has been measured. The weights have been run with TensorFold only.
- The default window is 131,072 tokens. Raising `CONTEXT` towards 340,000 with 8 conversations and drafting on can fault the server when a very long prompt arrives; see [RESULTS.md](RESULTS.md#a-fault-at-very-long-context).

## Licence and credits

Apache-2.0. The model is the Qwen team's, the engine is Ash Hart's and TensorFold's contributors', and the weights were quantised with NVIDIA Model Optimizer. Full list in [NOTICE](NOTICE).
