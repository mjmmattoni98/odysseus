from src.strata_runtime import (
    build_strata_launch_cmd,
    infer_strata_family,
    looks_like_strata_health,
    looks_like_strata_status,
)


def test_health_detects_strata_loaded_flag():
    assert looks_like_strata_health({"status": "ok", "loaded": True, "model": "qwen"})
    assert not looks_like_strata_health({"status": "ok"})


def test_status_detects_auto_load():
    assert looks_like_strata_status({"loaded": False, "auto_load": True})


def test_family_inference_from_model_name():
    assert infer_strata_family("ISTA-DASLab/Qwen3.8-Flash-Next-GGUF")[0] == "qwen"
    assert infer_strata_family("Qwen3.6-35B-A3B")[0] == "qwen36"


def test_launch_command_uses_family_and_port():
    cmd = build_strata_launch_cmd(model_name="Qwen3.8-Flash-Next", port=8080, context="64k")
    assert cmd.startswith("strata launch ")
    assert "--family qwen" in cmd
    assert "--port 8080" in cmd
    assert "--yes" in cmd
    assert "--n-cpu-moe" not in cmd
