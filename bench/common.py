"""Shared client for the bench scripts. Standard library only.

BASE_URL (default http://127.0.0.1:8080/v1) and MODEL (default qwen4-35b-a3b) name the server.
"""
import json
import os
import urllib.request

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8080/v1")
MODEL = os.environ.get("MODEL", "qwen4-35b-a3b")


def post(path, body, timeout=3600):
    req = urllib.request.Request(BASE_URL + path, json.dumps({"model": MODEL, **body}).encode(),
                                 {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def completion(prompt, max_tokens):
    """One greedy raw completion that runs to max_tokens."""
    return json.load(post("/completions", {"prompt": prompt, "max_tokens": max_tokens, "temperature": 0,
                                           "top_k": 1, "ignore_eos": True}))
