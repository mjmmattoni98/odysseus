"""Bounded GGUF header inspection.

Reads architecture, context length, quantization and file role from the GGUF
header instead of trusting the filename. The reader never loads tensor data.
"""
from __future__ import annotations

import os
import struct
from typing import Any, BinaryIO, Optional

GGUF_MAGIC = b"GGUF"
_MAX_HEADER_BYTES = 8 * 1024 * 1024
_MAX_STRING = 4096
_MAX_KV = 4096
_MAX_ARRAY = 256

# GGUF metadata value types.
_UINT8, _INT8, _UINT16, _INT16 = 0, 1, 2, 3
_UINT32, _INT32, _FLOAT32, _BOOL = 4, 5, 6, 7
_STRING, _ARRAY, _UINT64, _INT64, _FLOAT64 = 8, 9, 10, 11, 12

_INTERESTING_SUFFIXES = (
    "general.architecture",
    "general.name",
    "general.file_type",
    "general.quantization_version",
    "general.size_label",
    "tokenizer.ggml.model",
)
_INTERESTING_TAILS = (
    ".context_length",
    ".block_count",
    ".embedding_length",
    ".expert_count",
    ".expert_used_count",
)


class GgufInspectError(ValueError):
    """The file is not a readable GGUF header."""


def _read_exact(fh: BinaryIO, n: int, remaining: list[int]) -> bytes:
    if n < 0 or n > remaining[0]:
        raise GgufInspectError("GGUF header exceeds the inspection budget")
    data = fh.read(n)
    if len(data) != n:
        raise GgufInspectError("truncated GGUF header")
    remaining[0] -= n
    return data


def _read_u32(fh: BinaryIO, remaining: list[int]) -> int:
    return struct.unpack("<I", _read_exact(fh, 4, remaining))[0]


def _read_u64(fh: BinaryIO, remaining: list[int]) -> int:
    return struct.unpack("<Q", _read_exact(fh, 8, remaining))[0]


def _read_string(fh: BinaryIO, remaining: list[int]) -> str:
    length = _read_u64(fh, remaining)
    if length > _MAX_STRING:
        raise GgufInspectError("GGUF string is too long")
    raw = _read_exact(fh, int(length), remaining)
    return raw.decode("utf-8", errors="replace")


def _skip_value(fh: BinaryIO, remaining: list[int], value_type: int, *, depth: int = 0) -> Any:
    if value_type == _UINT8:
        return _read_exact(fh, 1, remaining)[0]
    if value_type == _INT8:
        return struct.unpack("<b", _read_exact(fh, 1, remaining))[0]
    if value_type == _UINT16:
        return struct.unpack("<H", _read_exact(fh, 2, remaining))[0]
    if value_type == _INT16:
        return struct.unpack("<h", _read_exact(fh, 2, remaining))[0]
    if value_type == _UINT32:
        return _read_u32(fh, remaining)
    if value_type == _INT32:
        return struct.unpack("<i", _read_exact(fh, 4, remaining))[0]
    if value_type == _FLOAT32:
        return struct.unpack("<f", _read_exact(fh, 4, remaining))[0]
    if value_type == _BOOL:
        return bool(_read_exact(fh, 1, remaining)[0])
    if value_type == _STRING:
        return _read_string(fh, remaining)
    if value_type == _UINT64:
        return _read_u64(fh, remaining)
    if value_type == _INT64:
        return struct.unpack("<q", _read_exact(fh, 8, remaining))[0]
    if value_type == _FLOAT64:
        return struct.unpack("<d", _read_exact(fh, 8, remaining))[0]
    if value_type == _ARRAY:
        if depth > 1:
            raise GgufInspectError("nested GGUF arrays are not inspected")
        item_type = _read_u32(fh, remaining)
        count = _read_u64(fh, remaining)
        keep = min(int(count), _MAX_ARRAY)
        values = []
        for index in range(int(count)):
            item = _skip_value(fh, remaining, item_type, depth=depth + 1)
            if index < keep:
                values.append(item)
        return values
    raise GgufInspectError(f"unknown GGUF value type {value_type}")


def _wanted_key(key: str) -> bool:
    if key in _INTERESTING_SUFFIXES:
        return True
    return any(key.endswith(tail) for tail in _INTERESTING_TAILS)


def inspect_gguf_header(path: str) -> dict[str, Any]:
    """Return a bounded header report for one GGUF file.

    ``ok`` is False when the file is missing, truncated, or not GGUF. The
    report never claims the tensors themselves are intact.
    """
    report: dict[str, Any] = {
        "ok": False,
        "path": path,
        "role": "unknown",
        "architecture": "",
        "name": "",
        "quant": "",
        "context_length": None,
        "block_count": None,
        "expert_count": None,
        "expert_used_count": None,
        "version": None,
        "error": "",
    }
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        report["error"] = str(exc)
        return report
    report["size_bytes"] = size
    try:
        with open(path, "rb") as fh:
            remaining = [_MAX_HEADER_BYTES]
            magic = _read_exact(fh, 4, remaining)
            if magic != GGUF_MAGIC:
                report["error"] = "not a GGUF file"
                return report
            version = _read_u32(fh, remaining)
            tensor_count = _read_u64(fh, remaining)
            kv_count = _read_u64(fh, remaining)
            if kv_count > _MAX_KV:
                raise GgufInspectError("too many GGUF metadata keys")
            meta: dict[str, Any] = {}
            for _ in range(int(kv_count)):
                key = _read_string(fh, remaining)
                value_type = _read_u32(fh, remaining)
                value = _skip_value(fh, remaining, value_type)
                if _wanted_key(key):
                    meta[key] = value
    except (OSError, GgufInspectError, struct.error) as exc:
        report["error"] = str(exc)
        return report

    architecture = str(meta.get("general.architecture") or "")
    name = str(meta.get("general.name") or "")
    report.update(
        {
            "ok": True,
            "version": version,
            "tensor_count": int(tensor_count),
            "architecture": architecture,
            "name": name,
            "quant": _quant_label(meta.get("general.file_type"), path),
            "context_length": _arch_int(meta, architecture, "context_length"),
            "block_count": _arch_int(meta, architecture, "block_count"),
            "expert_count": _arch_int(meta, architecture, "expert_count"),
            "expert_used_count": _arch_int(meta, architecture, "expert_used_count"),
            "role": classify_gguf_role(path, architecture, name),
        }
    )
    return report


def _arch_int(meta: dict[str, Any], architecture: str, tail: str) -> Optional[int]:
    keys = []
    if architecture:
        keys.append(f"{architecture}.{tail}")
    keys.extend(key for key in meta if key.endswith("." + tail))
    for key in keys:
        value = meta.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and value > 0:
            return int(value)
    return None


_FILE_TYPE_QUANT = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "IQ2_XXS",
    16: "IQ2_XS",
    17: "IQ3_XXS",
    18: "IQ1_S",
    19: "IQ4_NL",
    20: "IQ3_S",
    21: "IQ2_S",
    22: "IQ4_XS",
    23: "IQ1_M",
    24: "BF16",
}


def _quant_label(file_type: Any, path: str) -> str:
    if isinstance(file_type, int) and file_type in _FILE_TYPE_QUANT:
        return _FILE_TYPE_QUANT[file_type]
    base = os.path.basename(path)
    return base


def classify_gguf_role(path: str, architecture: str = "", name: str = "") -> str:
    haystack = " ".join(
        part.lower() for part in (os.path.basename(path), architecture, name) if part
    )
    if "mmproj" in haystack or "clip" in architecture.lower():
        return "projector"
    if any(token in haystack for token in ("draft", "mtp", "eagle", "dflash")):
        return "drafter"
    return "model"


def inspect_gguf_files(paths: list[str]) -> list[dict[str, Any]]:
    return [inspect_gguf_header(path) for path in paths]
