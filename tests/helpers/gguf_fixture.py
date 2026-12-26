"""Minimal GGUF header writer for inspection tests."""
from __future__ import annotations

import struct
from pathlib import Path


def _string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path: Path, metadata: dict[str, object], *, version: int = 3) -> Path:
    body = bytearray()
    body += b"GGUF"
    body += struct.pack("<I", version)
    body += struct.pack("<Q", 0)  # tensor count
    body += struct.pack("<Q", len(metadata))
    for key, value in metadata.items():
        body += _string(key)
        if isinstance(value, str):
            body += struct.pack("<I", 8)
            body += _string(value)
        elif isinstance(value, int):
            body += struct.pack("<I", 4)
            body += struct.pack("<I", int(value))
        else:
            raise TypeError(f"unsupported fixture value for {key}")
    path.write_bytes(bytes(body))
    return path
