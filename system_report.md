# System Report

Generated 2026-12-13. Read-only check; nothing was installed or changed.

## Summary

| Item | Value |
|---|---|
| Laptop | ASUS TUF Gaming A15 (FA506ICB) |
| OS | Windows 11 Home Single Language, build 10.0.26300, 64-bit |
| CPU | AMD Ryzen 7 4800H, 8 cores / 16 threads, ~2.9 GHz base |
| RAM | 15.4 GB |
| Free disk | C: 49.1 GB free of 225.9 GB; D: 179.2 GB free of 226.8 GB |
| GPU 1 (integrated) | AMD Radeon Graphics, ~0.5 GB reserved memory, driver 31.0.12014.6 |
| GPU 2 (dedicated) | NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB VRAM (4096 MiB), driver 576.02 |
| CUDA version (nvidia-smi) | 12.9 |
| Python installed | 3.14 (py launcher), 3.11.4, Anaconda Python 3.13 |

## What each item means

- **OS**: Windows 11, 64-bit. PyTorch supports it.
- **CPU**: 8 real cores (16 threads). It is a strong mid-range chip for a laptop. It handles data loading and preprocessing well.
- **RAM**: 15.4 GB is the computer's normal memory. It is fine for learning and small and medium projects. Large datasets may feel tight.
- **Free disk**: C: has 49 GB free, which is enough for Python, PyTorch (about 3 to 5 GB with CUDA) and some datasets. D: has 179 GB free, so put big datasets and checkpoints there.
- **Integrated GPU (AMD Radeon Graphics)**: This is a small graphics unit inside the CPU. It shares system RAM and handles everyday display work. PyTorch on Windows cannot use it for training in practice.
- **Dedicated GPU (RTX 3050 Laptop)**: This is the real graphics card for training. It is NVIDIA, so it supports CUDA, which PyTorch uses.
- **VRAM (4 GB)**: This is the card's own fast memory. Models, data batches and training state must fit in it. 4 GB is small. It limits model size and batch size.
- **Driver version (576.02)**: This is the software that lets Windows talk to the NVIDIA card. It is recent and supports CUDA 12.x.
- **CUDA version 12.9 (from nvidia-smi)**: This is the highest CUDA version the driver supports. It is not a CUDA toolkit install. PyTorch ships its own CUDA runtime, so you only need a PyTorch build whose CUDA version is 12.9 or lower (such as cu126 or cu128). You don't need to install the CUDA toolkit separately.
- **Python versions**:
  - 3.14 (python.org install via the `py` launcher). It is very new, and some ML packages may not support it yet.
  - 3.11.4 (python.org). It is the safest choice for PyTorch.
  - Anaconda's Python 3.13. It is OK, but 3.11 or 3.12 gives better package support.
  - The `python.exe` entries in WindowsApps are just Microsoft Store shortcuts, not real installs.

## Can this laptop train with PyTorch on the GPU?

**Yes.** The RTX 3050 is CUDA-capable, the driver is current, and nothing is blocking it. I did not check whether PyTorch is installed, because that was outside this read-only scope.

What to expect with 4 GB of VRAM:

- **Works well**: learning projects, MNIST/CIFAR-10 classifiers, small CNNs, small transformers, fine-tuning small models (such as ResNet18 or DistilBERT) with small batches.
- **Needs tricks**: medium models. Use mixed precision (`torch.autocast`), small batch sizes, gradient accumulation and gradient checkpointing.
- **Not realistic**: training large models from scratch, or fine-tuning big LLMs or large image models, unless you use heavy quantization (such as QLoRA on very small models).
- **Note**: the display and Windows also use some VRAM. `nvidia-smi` showed 0 MiB used at the time of the check, so the full 4 GB was free.

## Suggested next steps (not done)

1. Use Python 3.11 in a fresh virtual environment.
2. Install a CUDA build of PyTorch from pytorch.org, choosing the cu126 or cu128 option.
3. Verify with `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`. It should print `True` and the RTX 3050 name.
