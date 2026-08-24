"""VRAM 峰值監控：Windows 側 nvidia-smi 輪詢。

WSL2 內的 nvidia-smi 對記憶體/行程查詢支援不完整（NVIDIA 官方文件），
一律從 Windows 側量整卡 memory.used。
"""
from __future__ import annotations

import re
import subprocess
import threading


def query_vram_mb() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10,
    )
    return int(out.stdout.strip().splitlines()[0])


def query_gpu_info() -> dict:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
         "--format=csv,noheader"],
        capture_output=True, text=True, timeout=10,
    )
    name, driver, total = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
    full = subprocess.run(
        ["nvidia-smi"], capture_output=True, text=True, timeout=10,
    )
    match = re.search(r"CUDA Version:\s*([0-9]+(?:\.[0-9]+)*)", full.stdout)
    if match is None:
        raise ValueError("nvidia-smi output does not contain CUDA Version")
    return {
        "gpu_name": name,
        "driver_version": driver,
        "vram_total": total,
        "cuda_compatibility": match.group(1),
    }


class VramMonitor:
    """背景執行緒每 interval 秒輪詢一次，記錄峰值。"""

    def __init__(self, interval: float = 1.0):
        self.interval = interval
        self.peak_mb = 0
        self.successful_samples = 0
        self.errors: list[BaseException] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self):
        while not self._stop.is_set():
            try:
                used = query_vram_mb()
                self.successful_samples += 1
                if used > self.peak_mb:
                    self.peak_mb = used
            except Exception as error:
                self.errors.append(error)
            self._stop.wait(self.interval)

    def start(self):
        self.peak_mb = 0
        self.successful_samples = 0
        self.errors = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> int:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        return self.peak_mb
