from types import SimpleNamespace

from scripts import vram_monitor


def test_gpu_info_parses_driver_supported_cuda_compatibility(monkeypatch):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if command == ["nvidia-smi"]:
            return SimpleNamespace(
                stdout="NVIDIA-SMI 580.97  Driver Version: 580.97  CUDA Version: 12.9\n"
            )
        return SimpleNamespace(stdout="NVIDIA GeForce RTX 4090, 580.97, 24564 MiB\n")

    monkeypatch.setattr(vram_monitor.subprocess, "run", fake_run)

    assert vram_monitor.query_gpu_info() == {
        "gpu_name": "NVIDIA GeForce RTX 4090",
        "driver_version": "580.97",
        "vram_total": "24564 MiB",
        "cuda_compatibility": "12.9",
    }
    assert calls == [
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        ["nvidia-smi"],
    ]


def test_monitor_exposes_sampling_errors_instead_of_false_zero(monkeypatch):
    monitor = vram_monitor.VramMonitor(interval=0.2)

    def fail_once():
        monitor._stop.set()
        raise RuntimeError("sampling failed")

    monkeypatch.setattr(vram_monitor, "query_vram_mb", fail_once)
    monitor._loop()

    assert monitor.successful_samples == 0
    assert len(monitor.errors) == 1
    assert str(monitor.errors[0]) == "sampling failed"
