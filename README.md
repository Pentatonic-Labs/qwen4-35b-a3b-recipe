# Qwen4-35B-A3B on one DGX Spark

The Pentatonic Labs recipe for serving [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), text and images, on a single NVIDIA DGX Spark:

- **4-bit weights**: [PentatonicLabs/Qwen4-35B-A3B-NVFP4](https://huggingface.co/PentatonicLabs/Qwen4-35B-A3B-NVFP4) (about 33 GB, NVFP4 experts and MXFP8 linears), and the [script that makes them](export/).
- **Upstream [TensorFold](https://github.com/ashhart/TensorFold)**, pinned to one commit. No fork, no patches.
- **The model's own draft head** drafts tokens that the model verifies, so drafting changes speed and not the answer.
- An OpenAI-compatible API, with tool calls, JSON-schema replies and image input.

Measured numbers and how they were taken: [RESULTS.md](RESULTS.md).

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

The server listens on loopback only and has no authentication of its own here. Put an authenticating proxy in front of it before anything else can reach it.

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
