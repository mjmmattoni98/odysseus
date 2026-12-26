from services.hwfit.fit import analyze_model


def _moe():
    return {
        "name": "Qwen3.6-35B-A3B",
        "parameter_count": "35B",
        "parameters_raw": 35_000_000_000,
        "active_parameters": 3_000_000_000,
        "is_moe": True,
        "is_gguf": True,
        "gguf_sources": [{"repo": "unsloth/Qwen3.6-35B-A3B-GGUF"}],
        "context_length": 8192,
        "quantization": "Q4_K_M",
    }


def test_moe_hybrid_requires_vram_for_active_path_and_ram_for_experts():
    system = {
        "has_gpu": True,
        "gpu_vram_gb": 12,
        "gpu_count": 1,
        "available_ram_gb": 64,
        "total_ram_gb": 64,
        "backend": "cuda",
        "gpu_name": "RTX 4070",
    }
    row = analyze_model(_moe(), system, target_quant="Q4_K_M", target_context=8192)
    assert row is not None
    assert row["run_mode"] in {"cpu_offload", "moe_hybrid"}
    split = row.get("memory_split") or {}
    assert split.get("ram_gb", 0) > 0
    assert split.get("vram_gb", 0) > 0


def test_moe_does_not_fit_when_ram_cannot_hold_experts():
    system = {
        "has_gpu": True,
        "gpu_vram_gb": 12,
        "gpu_count": 1,
        "available_ram_gb": 8,
        "total_ram_gb": 8,
        "backend": "cuda",
        "gpu_name": "RTX 4070",
    }
    row = analyze_model(_moe(), system, target_quant="Q4_K_M", target_context=8192)
    assert row is not None
    assert row["fit_level"] == "too_tight" or row["run_mode"] == "no_fit"
