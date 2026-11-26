"""Resource caps and noisy shared-GPU benchmark decisions."""

import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def benchmark(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location(
        "native_batch_benchmark", scripts / "benchmark_native_batches.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_budget_leaves_room_for_non_allocator_vram_and_other_users(benchmark):
    policy = {
        "per_gpu_project_vram_caps_bytes": {"server": 24_000_000_000},
        "free_memory_reserve_bytes": 2 * 1024**3,
        "non_pytorch_headroom_bytes": 1024**3,
    }
    result = benchmark.memory_budget(policy, "server", {"free_mib": 18000, "total_mib": 46068})
    assert result["process_budget_bytes"] == (18000 - 2048) * 1024**2
    assert result["allocator_budget_bytes"] + 1024**3 == result["process_budget_bytes"]
    result = benchmark.memory_budget(policy, "server", {"free_mib": 40000, "total_mib": 46068})
    assert result["process_budget_bytes"] == 24_000_000_000
    with pytest.raises(ValueError, match="Insufficient VRAM"):
        benchmark.memory_budget(policy, "server", {"free_mib": 8000, "total_mib": 46068})


def test_all_candidates_keep_effective_batch_16(benchmark):
    assert all(batch * accumulation == 16 for _, batch, accumulation in benchmark.PROFILES)


@pytest.mark.parametrize(
    "after,expected",
    [(10.0, "candidate_for_separate_matched_protocol"), (18.0, "no_reliable_speedup_selected")],
)
def test_no_speed_claim_when_reference_drift_is_large(benchmark, after, expected):
    rows = [
        {
            "profile": label,
            "batch_size": batch,
            "grad_accum_steps": accumulation,
            "images_per_second": speed,
            "peak_reserved_bytes": 1,
        }
        for (label, batch, accumulation), speed in zip(benchmark.PROFILES, [10, 12, 14, after])
    ]
    result = benchmark.summarize(rows)
    assert result["decision"] == expected
    assert result["main_study_batch_changed"] is False
