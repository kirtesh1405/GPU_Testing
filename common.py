"""Shared helpers: logging, device check, retries, GPU stats, MNIST loading."""
import logging
import subprocess
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
DATA, OUT, LOGS = ROOT / "data", ROOT / "outputs", ROOT / "logs"
for _d in (DATA, OUT, LOGS):
    _d.mkdir(exist_ok=True)


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(LOGS / f"{name}.log", encoding="utf-8")],
    )
    return logging.getLogger(name)


def get_device() -> torch.device:
    """Fail loudly instead of silently training on the CPU."""
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available. Activate .venv and install the cu126 build (README step 2).")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    return torch.device("cuda")


def retry(fn, attempts: int = 3, wait: float = 5.0, log=logging):
    for i in range(1, attempts + 1):
        try:
            return fn()
        except Exception as e:  # network hiccups during downloads
            log.warning("Attempt %d/%d failed: %s", i, attempts, e)
            if i == attempts:
                raise
            time.sleep(wait * i)


def gpu_stats() -> dict:
    """Utilisation %, memory MiB, temperature C, power W from nvidia-smi."""
    q = "utilization.gpu,memory.used,temperature.gpu,power.draw"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
            text=True, timeout=5).strip().splitlines()[0]
    except Exception:
        return {}

    def num(v):
        try:
            return float(v)
        except ValueError:  # some laptops report [N/A] for power
            return None

    return dict(zip(("util", "mem_mib", "temp_c", "power_w"), map(num, out.split(","))))


def peak_vram_mb() -> float:
    return torch.cuda.max_memory_allocated() / 1024**2


def mnist_tensors(train: bool, device: torch.device, log=logging):
    """Whole MNIST as normalised (N,1,28,28) tensors on the GPU (under 250 MB)."""
    from torchvision import datasets
    ds = retry(lambda: datasets.MNIST(str(DATA), train=train, download=True), log=log)
    x = ds.data.unsqueeze(1).float().div_(255.0).to(device)
    y = ds.targets.to(device)
    assert x.shape[1:] == (1, 28, 28) and len(x) == len(y), "Unexpected MNIST shape"
    return x, y
