# GPU_Testing: project guide for Claude

Learning project: find out what an RTX 3050 Laptop (4 GB) can do with PyTorch, step by step.
Details of every step are in [README.md](README.md). History and results are in [docs/PROJECT_LOG.md](docs/PROJECT_LOG.md).
Next steps are in [docs/ROADMAP.md](docs/ROADMAP.md). Machine facts are in [system_report.md](system_report.md).

## Rules (follow these every session)
- Always run Python with `.venv\Scripts\python.exe` (Windows, PowerShell). Never the system Python.
- Run scripts from this folder. `HF_HOME` is `D:\hf_cache` (already set permanently; set it in the session too if a model download is needed).
- Stop and report if any step fails. Do not retry blindly or work around it.
- Do not install, upgrade or remove packages without asking. The installed set is torch 2.14.0+cu126, torchvision 0.29.0+cu126, numpy, transformers (see `requirements.txt`).
- Do not edit the numbered scripts (`00` to `05`) to make an experiment work. Put variants in new files (see `06`, `07`) or in the scratchpad.
- Throwaway scripts and raw output go in the Claude scratchpad, not in the project. Keep results worth keeping in `docs/`.
- After any experiment, record it in `docs/PROJECT_LOG.md` and `docs/results.csv` (use the `log-results` skill).
- Report honestly: say when a result looks suspicious or a step was skipped.

## Machine
- ASUS TUF Gaming A15 (FA506ICB), Windows 11 Home, AMD Ryzen 7 4800H (8 cores / 16 threads), 15.4 GB RAM.
- GPU: NVIDIA GeForce RTX 3050 Laptop, 4 GB VRAM, power cap 75 W, driver 576.02 (supports up to CUDA 12.9).
  Also an AMD Radeon integrated GPU (not usable for PyTorch training here).
- About 3 GB of VRAM is usable in practice (3057 MiB used in the full-VRAM test; Windows and apps hold about 800 MiB).
- Disk: C: about 49 GB free, D: about 179 GB free. Put big downloads on D:.
- CUDA Toolkit 12.9 is installed (old 11.8 and 12.5 folders also exist). The PyTorch wheels bring their own CUDA 12.6, so the toolkit is not used.
- Python installs: 3.11.4 (used for `.venv`), 3.14, Anaconda 3.13. Anaconda has matplotlib (used for plots, run with `-I`).

## Scripts
| File | What it does |
|---|---|
| `common.py` | Shared helpers: logging to `logs/`, CUDA check (`get_device`), retry, GPU stats via nvidia-smi, MNIST on GPU |
| `00_check_gpu.py` | Verifies PyTorch sees the GPU (not yet run through the script) |
| `01_benchmark_stress.py` | CPU vs GPU TFLOPS, then a timed stress loop with a 90 C guard (`--seconds`, `--size`) |
| `02_cnn_mnist.py` | CNN on MNIST with mixed precision (`--epochs`, `--batch-size`, `--no-amp`); saves `outputs/cnn_mnist.pt` |
| `03_autoencoder_mnist.py` | Conv autoencoder (`--latent`, `--epochs`); saves `outputs/reconstruction.png` and `autoencoder.pt` |
| `04_llm_chat.py` | Chat with a small Hugging Face model, prints tok/s (not yet run) |
| `05_train_tiny_llm.py` | Tiny character-level GPT on Tiny Shakespeare (not yet run) |
| `06_cpu_vs_gpu.py` | Same CNN timed on `--mode cpu`, `gpu_fp32` or `gpu_amp` |
| `07_autoencoder_cpu_vs_gpu.py` | Same autoencoder on cpu / gpu_fp32 / gpu_amp, saves `outputs/reconstruction_<mode>_latent<N>.png` |

Folders: `data/` datasets, `logs/` one log per script (appended, not overwritten), `outputs/` models, images and plots,
`docs/` project tracking, `.claude/skills/` project skills.

## Key results so far (details in the log)
- GPU is about 15 to 21x faster than the CPU on the CNN per epoch, same accuracy. CNN 10 epochs: CPU 318 s, GPU FP32 22 s, GPU mixed 28 s.
- Mixed precision helps the CNN per epoch but its first epoch has a big cuDNN warm-up; for the tiny autoencoder FP32 is faster than mixed precision.
- Best CNN batch size is 512 (about 40k img/s, 99% accuracy). VRAM peak 1.1 to 1.4 GB.
- Power-capped at 75 W under load, 100% utilisation. Temperature reads a flat 50 to 51 C (suspicious, unverified).
- Autoencoder latent 2 collapses to all-zero output on CPU and GPU (test MSE stuck at 0.11396). Latent 32 gives about 0.005 and 128 about 0.0021.

## Conventions
- New experiment scripts: numbered `NN_name.py`, use `common.py`, `argparse`, `get_logger("NN_name")`, and finish with a `RESULT ...` log line.
- Time GPU code with `torch.cuda.synchronize()` before and after. Ignore epoch 1 for steady-state speed.
- Run each device or mode in its own process so warm-up does not leak between runs.
- Keep file names ASCII and plots in `outputs/`.
