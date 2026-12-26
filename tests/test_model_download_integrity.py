from pathlib import Path

from src.model_download_integrity import filter_files, sha256_file, verify_download


def test_filter_files_honors_include_glob():
    files = [
        {"path": "model-Q4_K_M.gguf", "size_bytes": 10, "sha256": "aa"},
        {"path": "mmproj-BF16.gguf", "size_bytes": 2, "sha256": "bb"},
        {"path": "README.md", "size_bytes": 1, "sha256": ""},
    ]
    selected = filter_files(files, "*Q4_K_M*")
    assert [item["path"] for item in selected] == ["model-Q4_K_M.gguf"]


def test_verify_download_detects_mismatch(tmp_path: Path, monkeypatch):
    repo = "org/model"
    snap = tmp_path / "models--org--model" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    target = snap / "model.gguf"
    target.write_bytes(b"weights")
    digest = sha256_file(str(target))

    monkeypatch.setattr(
        "src.model_download_integrity.find_cached_file",
        lambda repo_id, rel_path, cache_dir=None: str(target),
    )
    ok = verify_download(repo, expected=[{"path": "model.gguf", "sha256": digest}])
    assert ok["ok"] is True

    bad = verify_download(repo, expected=[{"path": "model.gguf", "sha256": "0" * 64}])
    assert bad["ok"] is False
    assert bad["mismatched"] == ["model.gguf"]
