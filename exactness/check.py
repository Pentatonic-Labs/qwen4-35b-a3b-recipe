#!/usr/bin/env python3
"""Record a server's replies, then compare recordings token for token (by generated text).

    python3 check.py record OUT.json [--images DIR --inputs inputs.json]
    python3 check.py compare A.json B.json [--only PREFIX]

record also checks, on the server it is pointed at, that each prompt answered among 8 concurrent
requests equals the same prompt answered alone.
BASE_URL and MODEL name the server (see ../bench/common.py).
"""
import argparse
import base64
import concurrent.futures as cf
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench"))
from common import post  # noqa: E402

PROMPTS = {
    "code": "Write a Python function that merges two sorted lists into one sorted list, with a docstring and tests.\n\ndef merge_sorted(a, b):",
    "prose": "The history of the printing press began in the fifteenth century, when Johannes Gutenberg",
    "qa": "Question: Explain, step by step, why the sky is blue and why sunsets are red.\nAnswer:",
    "json": "Return a JSON object describing three fictional employees with name, role, and start_date fields:\n{",
}
# generated text, so the checks need no dataset
LONG_DOC = " ".join(
    f"Section {i}. The committee reviewed procurement records, invoices and delivery notes for supplier {i * 7 % 23} "
    f"and found that payment terms were net {30 + i % 3 * 15} days with a {i % 5} percent discount."
    for i in range(260))
QUESTIONS = ["Which suppliers get a 4 percent discount?", "How many sections mention net 60 days?",
             "Which suppliers get a 4 percent discount?"]


PENALTIES = {"presence_penalty": 0.5, "frequency_penalty": 0.3}


def raw(prompt, n=256, temperature=0.0, seed=None, **extra):
    body = {"prompt": prompt, "max_tokens": n, "temperature": temperature, "ignore_eos": True, **extra}
    body.update({"top_k": 1} if temperature == 0 else {"top_k": 20, "top_p": 0.95, "seed": seed})
    return json.load(post("/completions", body))["choices"][0]["text"]


def chat(messages, effort="none", n=300):
    body = {"messages": messages, "max_tokens": n, "temperature": 0, "top_k": 1, "reasoning_effort": effort}
    m = json.load(post("/chat/completions", body))["choices"][0]["message"]
    return (m.get("reasoning_content") or m.get("reasoning") or "") + "||" + (m.get("content") or "")


def record(args):
    out, bad = {}, []
    for k, p in PROMPTS.items():
        out[f"text:alone:{k}"] = raw(p, 384)
    keys = list(PROMPTS)
    with cf.ThreadPoolExecutor(8) as pool:
        together = list(pool.map(lambda i: raw(PROMPTS[keys[i % 4]], 384), range(8)))
    for i, text in enumerate(together):
        out[f"text:together:{i}"] = text
        if text != out[f"text:alone:{keys[i % 4]}"]:
            bad.append(f"text:together:{i}")
    for rep in ("cold", "warm"):
        out[f"text:long:{rep}"] = raw(LONG_DOC + "\n\nSummarize the key payment terms above in three bullet points:\n-")
    system = {"role": "system", "content": "You are a contracts analyst. Reference:\n" + LONG_DOC[:12000]}
    for effort in ("low", "none"):
        for i, q in enumerate(QUESTIONS):
            out[f"text:chat:{effort}:{i}"] = chat([system, {"role": "user", "content": q}], effort)
    jobs = [(k, seed) for seed in range(16) for k in PROMPTS]
    with cf.ThreadPoolExecutor(4) as pool:
        for (k, seed), text in zip(jobs, pool.map(lambda j: raw(PROMPTS[j[0]], 256, 1.0, j[1]), jobs)):
            out[f"text:seeded:{k}:{seed}"] = text
    for k, p in PROMPTS.items():
        out[f"text:penalty:{k}"] = raw(p, **PENALTIES)
    if args.images:
        for x in json.load(open(args.inputs)):
            if x.get("kind") != "picture":
                continue
            ext = x["file"].rsplit(".", 1)[1].replace("jpg", "jpeg")
            with open(os.path.join(args.images, x["file"]), "rb") as f:
                url = f"data:image/{ext};base64," + base64.b64encode(f.read()).decode()
            content = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "Describe this picture in detail."}]
            out[f"image:{x['file']}"] = chat([{"role": "user", "content": content}], n=128)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"recorded {len(out)} replies; concurrent vs alone: {'IDENTICAL' if not bad else 'DIFFERENT ' + str(bad)}")
    return 1 if bad or not all(out.values()) else 0


def compare(args):
    a, b = json.load(open(args.a)), json.load(open(args.b))
    keys = [k for k in a if k.startswith(args.only)]
    other = [k for k in b if k.startswith(args.only)]
    diff = [k for k in keys if a[k] != b.get(k)]
    ok = keys and not diff and len(keys) == len(other)
    print(f"{os.path.basename(args.a)} vs {os.path.basename(args.b)}: {len(keys)} replies,",
          "IDENTICAL" if ok else f"DIFFERENT {diff}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("out")
    r.add_argument("--images")
    r.add_argument("--inputs")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--only", default="")
    args = ap.parse_args()
    sys.exit(record(args) if args.cmd == "record" else compare(args))


if __name__ == "__main__":
    main()
