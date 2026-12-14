#!/usr/bin/env python3
"""Download the public test pictures listed in TensorFold's Qwen4 vision receipt, checking their hashes.

    python3 fetch_images.py <TensorFold>/docs/receipts/qwen4-35b-vision/inputs.json DIR
"""
import hashlib
import json
import os
import sys
import urllib.request

os.makedirs(sys.argv[2], exist_ok=True)
for item in json.load(open(sys.argv[1])):
    if item.get("kind") != "picture":
        continue
    path = os.path.join(sys.argv[2], os.path.basename(item["file"]))
    if os.path.exists(path):
        with open(path, "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() == item["sha256"]:
                continue
    req = urllib.request.Request(item["source_url"], headers={"User-Agent": "exactness-check/1.0"})
    data = urllib.request.urlopen(req, timeout=120).read()
    if hashlib.sha256(data).hexdigest() != item["sha256"]:
        sys.exit(f"{item['file']}: hash mismatch")
    with open(path, "wb") as f:
        f.write(data)
    print(item["file"], item.get("licence", ""))
