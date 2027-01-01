"""Cookbook detects hardware and offers bundled Ajax models without a Rescan.

The compatible variants depend on the machine. Ranking and the fallback
for a genuinely empty catalog are covered by unit tests.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.constants import DATA_DIR

SYSTEM_PATH = "/api/hwfit/system"
MODELS_PATH = "/api/hwfit/models"
STATE_PATH = "/api/cookbook/state"
GPUS_PATH = "/api/cookbook/gpus"

STATE_MARKER = "odysseusSmokeMarker"

# Dynamic catalog sources include the user catalog and the
# two caches a Rescan writes, all under the instance's data dir.
CATALOG_FILES = ("hf_models.json", "hf_collection_models.json", "mlx_community_models.json")


def test_hardware_is_detected(client):
    response = client.get(SYSTEM_PATH)
    assert response.status_code == 200, response.text
    system = response.json()
    assert (system.get("total_ram_gb") or 0) > 0, system
    assert (system.get("cpu_cores") or 0) > 0, system
    assert system.get("cpu_name"), system

    gpus = client.get(GPUS_PATH)
    assert gpus.status_code == 200, gpus.text
    assert gpus.json().get("ok") is True, gpus.text


def test_fresh_install_offers_bundled_ajax_models_offline(client):
    catalog_dir = Path(DATA_DIR) / "hwfit"
    present = [name for name in CATALOG_FILES if (catalog_dir / name).exists()]
    if present:
        pytest.skip(f"not a fresh install: {catalog_dir} already holds {present}")

    response = client.get(MODELS_PATH)
    assert response.status_code == 200, response.text
    body = response.json()
    system = body.get("system") or {}
    assert system.get("cpu_name"), body
    assert not body.get("error"), body
    models = body.get("models") or []
    assert models and all(row["name"].startswith("pewdsiepie/Ajax-9B") for row in models), body
    # A plain request never refreshes, so nothing was fetched behind our back.
    assert "catalog_refresh" not in body, body
    assert not any((catalog_dir / name).exists() for name in CATALOG_FILES)


def test_cookbook_state_persists(client):
    written = client.post(STATE_PATH, json={STATE_MARKER: "ody-95"})
    assert written.status_code == 200, written.text
    assert written.json().get("ok") is True, written.text

    read = client.get(STATE_PATH)
    assert read.status_code == 200, read.text
    assert read.json().get(STATE_MARKER) == "ody-95", read.text

    client.post(STATE_PATH, json={})
