"""下載 configs/models.yaml 定義的 GGUF 到 WSL 側 models_dir，並記錄 SHA256。

用法（Windows 側執行）：
    python scripts/download_models.py                 # 下載全部缺少的
    python scripts/download_models.py qwen3-8b-q4km   # 指定 key

hash 記錄寫入 docs/model-hashes.txt（LM Studio 用的 Windows 側拷貝以同 hash 驗證）。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def wsl(distro: str, cmd: str, **kw):
    return subprocess.run(["wsl.exe", "-d", distro, "-e", "bash", "-lc", cmd],
                          text=True, **kw)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))
    distro = cfg["wsl"]["distro"]
    mdir = cfg["wsl"]["models_dir"]
    keys = sys.argv[1:] or list(cfg["models"].keys())

    wsl(distro, f"mkdir -p {mdir}")
    for key in keys:
        m = cfg["models"][key]
        url = f"https://huggingface.co/{m['hf']}/resolve/main/{m['file']}"
        dest = f"{mdir}/{m['file']}"
        exists = wsl(distro, f"test -f {dest}", capture_output=True).returncode == 0
        if exists:
            print(f"[skip] {key}: {m['file']} 已存在")
            continue
        print(f"[get ] {key}: {url}")
        r = wsl(distro, f"wget -c -nv -O {dest} '{url}'")
        if r.returncode != 0:
            raise SystemExit(f"download failed: {key}")

    print("計算 SHA256（大檔需數分鐘）...")
    out = wsl(distro, f"cd {mdir} && sha256sum *.gguf", capture_output=True)
    hash_file = ROOT / "docs" / "model-hashes.txt"
    hash_file.write_text(out.stdout, encoding="utf-8")
    print(out.stdout)
    print(f"-> {hash_file}")


if __name__ == "__main__":
    main()
