"""Download planning and SHA-256 verification for Hugging Face model files."""
from __future__ import annotations

import fnmatch
import hashlib
import logging
import os
import shutil
from typing import Any, Optional

import httpx

logger = logging.getLogger(__name__)

_HASH_CHUNK = 1024 * 1024


def _hf_headers(token: str = "") -> dict[str, str]:
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def fetch_repo_files(repo_id: str, *, token: str = "", timeout: float = 20.0) -> list[dict[str, Any]]:
    url = f"https://huggingface.co/api/models/{repo_id}?blobs=true"
    with httpx.Client(timeout=timeout, follow_redirects=True, headers=_hf_headers(token)) as client:
        response = client.get(url)
        response.raise_for_status()
        data = response.json()
    files = []
    for sibling in data.get("siblings") or []:
        if not isinstance(sibling, dict):
            continue
        name = str(sibling.get("rfilename") or "")
        if not name:
            continue
        lfs = sibling.get("lfs") if isinstance(sibling.get("lfs"), dict) else {}
        sha256 = str(lfs.get("sha256") or sibling.get("sha256") or "")
        size = sibling.get("size")
        if size is None:
            size = lfs.get("size")
        try:
            size_n = int(size) if size is not None else 0
        except (TypeError, ValueError):
            size_n = 0
        files.append({"path": name, "size_bytes": size_n, "sha256": sha256.lower()})
    return files


def filter_files(files: list[dict[str, Any]], include: str | None) -> list[dict[str, Any]]:
    if not include:
        return list(files)
    patterns = [part.strip() for part in include.split(",") if part.strip()]
    if not patterns:
        return list(files)
    selected = []
    for item in files:
        path = item.get("path") or ""
        if any(fnmatch.fnmatch(path, pattern) or fnmatch.fnmatch(os.path.basename(path), pattern) for pattern in patterns):
            selected.append(item)
    return selected


def disk_free_bytes(path: str | None) -> Optional[int]:
    target = path or os.path.expanduser("~/.cache/huggingface")
    try:
        os.makedirs(target, exist_ok=True)
    except OSError:
        target = os.path.expanduser("~")
    try:
        return int(shutil.disk_usage(target).free)
    except OSError:
        return None


def plan_download(
    repo_id: str,
    *,
    include: str | None = None,
    local_dir: str | None = None,
    token: str = "",
    required_ram_gb: float | None = None,
    required_vram_gb: float | None = None,
    available_ram_gb: float | None = None,
    available_vram_gb: float | None = None,
) -> dict[str, Any]:
    files = filter_files(fetch_repo_files(repo_id, token=token), include)
    total = sum(int(item.get("size_bytes") or 0) for item in files)
    free = disk_free_bytes(local_dir)
    hashed = sum(1 for item in files if item.get("sha256"))
    fit = "unknown"
    if required_vram_gb and available_vram_gb is not None:
        if available_vram_gb >= required_vram_gb * 1.1:
            fit = "fits"
        elif available_ram_gb is not None and (available_vram_gb + available_ram_gb) >= required_vram_gb:
            fit = "tight"
        else:
            fit = "does_not_fit"
    disk_ok = free is None or free >= int(total * 1.05)
    return {
        "ok": True,
        "repo_id": repo_id,
        "include": include or "",
        "files": files,
        "file_count": len(files),
        "download_bytes": total,
        "download_gb": round(total / (1024 ** 3), 2) if total else 0,
        "disk_free_bytes": free,
        "disk_ok": disk_ok,
        "hashed_files": hashed,
        "fit": fit,
        "required_ram_gb": required_ram_gb,
        "required_vram_gb": required_vram_gb,
        "sidecars": [
            item["path"]
            for item in files
            if any(token in os.path.basename(item["path"]).lower() for token in ("mmproj", "draft", "mtp"))
        ],
    }


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def find_cached_file(repo_id: str, rel_path: str, *, cache_dir: str | None = None) -> Optional[str]:
    roots = []
    if cache_dir:
        roots.append(cache_dir)
    for env_name in ("HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE"):
        value = os.environ.get(env_name)
        if value:
            roots.append(value)
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        roots.append(os.path.join(hf_home, "hub"))
    roots.append(os.path.expanduser("~/.cache/huggingface/hub"))
    roots.append("/app/.cache/huggingface/hub")
    folder = "models--" + repo_id.replace("/", "--")
    seen = set()
    for root in roots:
        root = os.path.expanduser(root)
        if root in seen or not os.path.isdir(root):
            continue
        seen.add(root)
        snap = os.path.join(root, folder, "snapshots")
        if not os.path.isdir(snap):
            continue
        for name in os.listdir(snap):
            candidate = os.path.join(snap, name, rel_path)
            if os.path.isfile(candidate):
                return candidate
    return None


def verify_download(
    repo_id: str,
    *,
    include: str | None = None,
    token: str = "",
    cache_dir: str | None = None,
    expected: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    files = expected if expected is not None else filter_files(fetch_repo_files(repo_id, token=token), include)
    results = []
    missing = []
    mismatched = []
    unchecked = []
    for item in files:
        rel = item.get("path") or ""
        expected_hash = str(item.get("sha256") or "").lower()
        path = find_cached_file(repo_id, rel, cache_dir=cache_dir)
        if not path:
            missing.append(rel)
            results.append({"path": rel, "status": "missing"})
            continue
        if not expected_hash:
            unchecked.append(rel)
            results.append({"path": rel, "status": "unchecked", "local_path": path})
            continue
        actual = sha256_file(path)
        if actual != expected_hash:
            mismatched.append(rel)
            results.append({"path": rel, "status": "mismatch", "expected": expected_hash, "actual": actual})
        else:
            results.append({"path": rel, "status": "ok", "sha256": actual})
    ok = not missing and not mismatched
    return {
        "ok": ok,
        "repo_id": repo_id,
        "checked": len(results),
        "missing": missing,
        "mismatched": mismatched,
        "unchecked": unchecked,
        "files": results,
    }
