#!/usr/bin/env python3
"""Make the NVFP4 / MXFP8 export of Qwen/Qwen4-35B-A3B from its BF16 checkpoint.

    python3 export_nvfp4.py --src <BF16 checkpoint dir> --out <output dir> [--device cuda|cpu]

Weight-only quantisation with per-block maximum scaling: no calibration data is read.

  step 1  nvidia-modelopt: routed experts to NVFP4 (block 16); shared-expert, attention and
          gated-DeltaNet linears to MXFP8 (block 32); everything else stays BF16
  step 2  config.json: the original model config plus modelopt's quantization_config
  step 3  n-gram embedding to NVFP4 (one global scale) and MTP experts to NVFP4, one tensor set per expert

Needs about 200 GB of memory (GPU plus host) and, beside the BF16 checkpoint, about 100 GB of free disk:
step 1 writes an intermediate export to <out>.stage1, which can be deleted afterwards.
"""
import argparse
import glob
import json
import os
import shutil

NVFP4 = {"num_bits": (2, 1), "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)}}
MXFP8 = {"num_bits": (4, 3), "block_sizes": {-1: 32, "type": "dynamic", "scale_bits": (8, 0)}}
QUANT_CFG = {
    "quant_cfg": [
        {"quantizer_name": "*", "enable": False},
        {"quantizer_name": "*.experts.*weight_quantizer", "cfg": NVFP4},
        {"quantizer_name": "*mlp.shared_expert.*weight_quantizer", "cfg": MXFP8},
        {"quantizer_name": "*self_attn*weight_quantizer", "cfg": MXFP8},
        {"quantizer_name": "*linear_attn*weight_quantizer", "cfg": MXFP8},
        {"quantizer_name": "*conv1d*", "enable": False},
        {"quantizer_name": "*lm_head*", "enable": False},
        {"quantizer_name": "*router*", "enable": False},
        {"quantizer_name": "*shared_expert_gate*", "enable": False},
        {"quantizer_name": "*hyper_connection*", "enable": False},
        {"quantizer_name": "*visual*", "enable": False},
        {"quantizer_name": "*mtp*", "enable": False},
        {"quantizer_name": "*embed*", "enable": False},
    ],
    "algorithm": "max",
}
NGRAM = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
MTP_EXPERTS = "mtp.layers.0.mlp.experts"
NGRAM_PARTS = 128
SHARD_BYTES = 8 * 1024**3


def quantize(src, stage1, device):
    """Step 1: modelopt post-training quantisation of the experts and the linears."""
    import torch
    import modelopt.torch.quantization as mtq
    from modelopt.torch.export import export_hf_checkpoint
    from transformers import Qwen4MoeForConditionalGeneration

    where = {"device_map": "cpu"}
    if device == "cuda":
        limits = {i: int(torch.cuda.get_device_properties(i).total_memory * 0.7)
                  for i in range(torch.cuda.device_count())}
        where = {"device_map": "auto", "max_memory": {**limits, "cpu": "200GiB"}}
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        src, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, **where)
    mtq.quantize(model, QUANT_CFG, forward_loop=None)
    export_hf_checkpoint(model, export_dir=stage1, dtype=torch.bfloat16, max_shard_size="8GB")


def finalize_config(src, stage1):
    """Step 2: keep the model's own config (modelopt's export renames some of its fields)."""
    base = json.load(open(f"{src}/config.json"))
    exported = json.load(open(f"{stage1}/config.json"))["quantization_config"]
    layers = exported["quantized_layers"]
    for name, spec in layers.items():
        if spec.get("quant_algo") == "W4A16_NVFP4" and ".mlp.experts" in name:
            spec["quant_algo"] = "NVFP4"
    base["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": layers,
        "ignore": exported.get("ignore", []),
    }
    with open(f"{stage1}/config.json", "w") as f:
        json.dump(base, f, indent=2)


def quantize_embedding_and_mtp(stage1, out):
    """Step 3: the two large tensors modelopt leaves in BF16."""
    import torch
    from modelopt.torch.quantization.qtensor import NVFP4QTensor
    from modelopt.torch.quantization.utils.numeric_utils import E2M1_MAX, E4M3_MAX
    from safetensors.torch import load_file, save_file

    def nvfp4(w, scale2=None):
        kw = {} if scale2 is None else {"weights_scaling_factor_2": torch.tensor(scale2, dtype=torch.float32)}
        packed, scale, s2 = NVFP4QTensor.quantize(w.float(), block_size=16, **kw)
        return packed._quantized_data, scale, s2.item()

    index = json.load(open(f"{stage1}/model.safetensors.index.json"))
    state = {}
    for shard in sorted(set(index["weight_map"].values())):
        state.update(load_file(f"{stage1}/{shard}"))

    # n-gram embedding: one global second-level scale, split into 128 row shards
    table = state.pop(f"{NGRAM}.weight")
    amax = 0.0
    for i in range(0, table.shape[0], 2_000_000):
        amax = max(amax, table[i:i + 2_000_000].float().abs().amax().item())
    scale2 = amax / (E2M1_MAX * E4M3_MAX)
    assert table.shape[0] % NGRAM_PARTS == 0
    rows = table.shape[0] // NGRAM_PARTS
    for p in range(NGRAM_PARTS):
        w, scale, _ = nvfp4(table[p * rows:(p + 1) * rows], scale2)
        state[f"{NGRAM}.shard_{p}.weight"] = w
        state[f"{NGRAM}.shard_{p}.weight_scale"] = scale
    state[f"{NGRAM}.weight_scale_2"] = torch.tensor(scale2, dtype=torch.float32)
    del table

    # MTP (draft head) experts: split per expert, weights NVFP4
    gate_up = state.pop(f"{MTP_EXPERTS}.gate_up_proj")
    down = state.pop(f"{MTP_EXPERTS}.down_proj")
    half = gate_up.shape[1] // 2
    for e in range(gate_up.shape[0]):
        for proj, w in (("gate_proj", gate_up[e, :half, :].contiguous()),
                        ("up_proj", gate_up[e, half:, :].contiguous()),
                        ("down_proj", down[e].contiguous())):
            q, scale, s2 = nvfp4(w)
            state[f"{MTP_EXPERTS}.{e}.{proj}.weight"] = q
            state[f"{MTP_EXPERTS}.{e}.{proj}.weight_scale"] = scale
            state[f"{MTP_EXPERTS}.{e}.{proj}.weight_scale_2"] = torch.tensor(s2, dtype=torch.float32)
    del gate_up, down

    # shards of at most 8 GiB, tensors in name order
    shards, cur, size = [], {}, 0
    for name in sorted(state):
        nbytes = state[name].numel() * state[name].element_size()
        if cur and size + nbytes > SHARD_BYTES:
            shards.append(cur)
            cur, size = {}, 0
        cur[name] = state[name]
        size += nbytes
    shards.append(cur)
    weight_map = {}
    for i, shard in enumerate(shards, 1):
        fn = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        save_file(shard, f"{out}/{fn}")
        weight_map.update({name: fn for name in shard})
    total = sum(v.numel() * v.element_size() for v in state.values())
    with open(f"{out}/model.safetensors.index.json", "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f)

    for entry in os.listdir(stage1):
        path = os.path.join(stage1, entry)
        if entry.endswith(".safetensors") or entry == "model.safetensors.index.json":
            continue
        if os.path.isdir(path):
            shutil.copytree(path, f"{out}/{entry}", dirs_exist_ok=True)
        else:
            shutil.copy2(path, f"{out}/{entry}")
    config = json.load(open(f"{out}/config.json"))
    layers = config["quantization_config"]["quantized_layers"]
    layers[NGRAM] = {"quant_algo": "NVFP4", "group_size": 16}
    layers[MTP_EXPERTS] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    with open(f"{out}/config.json", "w") as f:
        json.dump(config, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="BF16 checkpoint of Qwen/Qwen4-35B-A3B")
    ap.add_argument("--out", required=True, help="output directory (must not hold shards already)")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="where step 1 runs")
    a = ap.parse_args()
    out = a.out.rstrip("/")
    stage1 = out + ".stage1"
    if glob.glob(f"{out}/*.safetensors"):
        ap.error(f"{out} already holds safetensors files")
    os.makedirs(out, exist_ok=True)
    print("step 1: quantise experts and linears", flush=True)
    quantize(a.src, stage1, a.device)
    print("step 2: config.json", flush=True)
    finalize_config(a.src, stage1)
    print("step 3: n-gram embedding and MTP experts", flush=True)
    quantize_embedding_and_mtp(stage1, out)
    print(f"done: {out} (the intermediate {stage1} can be deleted)")


if __name__ == "__main__":
    main()
