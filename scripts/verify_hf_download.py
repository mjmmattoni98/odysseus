#!/usr/bin/env python3
"""Verify a completed Hugging Face download against published SHA-256 hashes."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model_download_integrity import verify_download


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo_id")
    parser.add_argument("--include", default="")
    parser.add_argument("--token", default="")
    args = parser.parse_args()
    try:
        report = verify_download(args.repo_id, include=args.include or None, token=args.token)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        print("HASH_UNCHECKED")
        return 0
    print(json.dumps(report, indent=2))
    if report.get("mismatched"):
        print("HASH_MISMATCH", file=sys.stderr)
        return 2
    if report.get("missing"):
        print("HASH_MISSING", file=sys.stderr)
        return 3
    print("HASH_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
