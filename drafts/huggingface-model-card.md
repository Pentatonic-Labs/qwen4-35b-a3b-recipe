---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
  - qwen4
  - qwen4_moe
  - moe
  - nvfp4
  - mxfp8
  - modelopt
  - tensorfold
  - dgx-spark
---

# Qwen4-35B-A3B-NVFP4 (Pentatonic Labs)

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) quantised to 4 bits so that it serves, with image input, on a single NVIDIA DGX Spark. About 33 GB, against about 114 GB for the BF16 original.

**How to serve it:** [the Pentatonic Labs recipe](https://github.com/Pentatonic-Labs/qwen4-35b-a3b-recipe): upstream TensorFold, one setup script, one serve script.

## Format

NVIDIA Model Optimizer `MIXED_PRECISION`, in the same FP4-Local layout as NVIDIA's `Qwen3.8-Flash-Next-FP4-Local`:

| tensors | format |
|---|---|
| routed experts | NVFP4, 16-wide blocks |
| attention, gated-DeltaNet and shared-expert linears | MXFP8, 32-wide blocks |
| n-gram embedding | NVFP4 |
| draft (MTP) head experts | NVFP4 weights, 16-wide blocks |
| vision tower | BF16, unchanged |
| router, norms, token embeddings, output head | BF16, unchanged |

`SHA256SUMS` lists the hash of every model file.

## How it was made

From `Qwen/Qwen4-35B-A3B` revision `849378c8`, with nvidia-modelopt 0.48. The quantisation is weight-only with per-block maximum scaling: **no calibration data was used**. The script is in `export/` here and in the recipe repository.

## Intended use

General chat, tool use, structured output and reading images and documents, served on hardware you control. It has the uses and the restrictions of the base model; see the [Qwen4-35B-A3B card](https://huggingface.co/Qwen/Qwen4-35B-A3B).

## Measured results

All on one DGX Spark with the recipe's pinned build. Method and full tables: [RESULTS.md](https://github.com/Pentatonic-Labs/qwen4-35b-a3b-recipe/blob/main/RESULTS.md).

| | |
|---|---|
| decode, 1 / 8 streams, code prompts | 94 / 331 tokens/s |
| decode, 1 / 8 streams, prose prompts | 79 / 285 tokens/s |
| prompt processing, 32k prompt | 4,090 tokens/s |
| longest context x conversations | 22 at 131,072 tokens, or 11 at 262,144 |
| SeesaBench, effort low / default | 65.0 / 61.0 out of 100 (cloud API entry: 65.5) |

## Limitations

- 4-bit weights are not the BF16 model. Outputs differ, and errors can differ.
- The limitations of the base model apply, including wrong or invented statements.
- Tested with TensorFold on the GB10 only. Loading in Transformers, vLLM or SGLang has not been tested. The NVFP4 block scales are stored plain, not in the CSF-compressed form.
- With the recipe's server, all images in a request share 4,096 image tokens; video is not served.
- The recipe's default window is 131,072 tokens. At a 340,000-token window with 8 conversations and drafting on, a prompt of about 300,000 tokens arriving while the other conversations generate faulted the server in 3 of 5 runs. Keep `PARALLEL` low or run with `DRAFTS=0` if you raise the window that far.

## Credits and licence

Apache-2.0, as the base model.

- **Qwen team, Alibaba Cloud**: the model.
- **NVIDIA**: Model Optimizer and the FP4-Local layout.
- **Ash Hart and TensorFold contributors**: the engine that serves it.
