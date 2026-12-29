"""Record hardware, Python, PyTorch, and CUDA environment metadata for reproducibility."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path


def collect_env_info() -> dict[str, object]:
    info: dict[str, object] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
            info["cuda_vram_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / (1024**3), 2
            )
    except ImportError:
        info["torch_version"] = None
        info["cuda_available"] = False
    return info


if __name__ == "__main__":
    out_path = Path("results/env_info.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = collect_env_info()
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps(data, indent=2))
