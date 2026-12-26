from pathlib import Path

from src.gguf_inspect import classify_gguf_role, inspect_gguf_header
from tests.helpers.gguf_fixture import write_gguf


def test_inspect_reads_architecture_and_context(tmp_path: Path):
    path = write_gguf(
        tmp_path / "model.gguf",
        {
            "general.architecture": "qwen3moe",
            "general.name": "Qwen MoE",
            "general.file_type": 12,
            "qwen3moe.context_length": 32768,
            "qwen3moe.block_count": 48,
            "qwen3moe.expert_count": 128,
            "qwen3moe.expert_used_count": 8,
        },
    )
    report = inspect_gguf_header(str(path))
    assert report["ok"] is True
    assert report["architecture"] == "qwen3moe"
    assert report["context_length"] == 32768
    assert report["expert_count"] == 128
    assert report["role"] == "model"
    assert report["quant"] == "Q4_K"


def test_projector_role_from_header_not_only_filename(tmp_path: Path):
    path = write_gguf(
        tmp_path / "weights.gguf",
        {"general.architecture": "clip", "general.name": "mmproj vision"},
    )
    report = inspect_gguf_header(str(path))
    assert report["ok"] is True
    assert report["role"] == "projector"


def test_non_gguf_is_rejected(tmp_path: Path):
    path = tmp_path / "notes.txt"
    path.write_text("hello", encoding="utf-8")
    report = inspect_gguf_header(str(path))
    assert report["ok"] is False
    assert "not a GGUF" in report["error"]


def test_classify_drafter_from_name():
    assert classify_gguf_role("dflash-drafter.gguf") == "drafter"
