# Making the weights

The published weights are `Qwen/Qwen4-35B-A3B` (BF16, revision `849378c8`) quantised by `export_nvfp4.py`.
The quantisation is weight-only with per-block maximum scaling, so no calibration data is involved.

```sh
python3 -m venv venv && . venv/bin/activate
pip install -r requirements.txt
hf download Qwen/Qwen4-35B-A3B --revision 849378c8db0d4537b7c6731738147378729d8920 --local-dir Qwen4-35B-A3B
python3 export_nvfp4.py --src Qwen4-35B-A3B --out Qwen4-35B-A3B-NVFP4        # --device cpu works without a GPU
```

| tensors | format |
|---|---|
| routed experts (40 layers, 256 experts each) | NVFP4, 16-wide blocks |
| attention, gated-DeltaNet and shared-expert linears | MXFP8, 32-wide blocks |
| n-gram embedding | NVFP4, one global scale, 128 shards |
| draft (MTP) head experts | NVFP4 weights (`W4A16_NVFP4`), 16-wide blocks |
| vision tower, router, norms, token embeddings, output head, everything else | BF16, byte for byte as published by Qwen |

Needs about 200 GB of memory and about 100 GB of free disk beside the BF16 checkpoint.

**Reproducibility.** The published files were made with step 1 on GPU. A rerun with `--device cpu` gives the same tensor names and shapes and the same bytes for every tensor except the NVFP4 experts, where rounding differs slightly; their error against the BF16 weights is the same (relative RMS 0.095 for the layers compared). `SHA256SUMS` in the weights repository describes the published files.
