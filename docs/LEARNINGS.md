# What I learned: RTX 3050 Laptop (4 GB) with PyTorch

Summary of the GPU_Testing project. All numbers come from real runs in this project (see `PROJECT_LOG.md` and `results.csv` for details). Date of last run: 2026-12-13.

## 1. The machine
- ASUS TUF A15, Ryzen 7 4800H, 15.4 GB RAM, RTX 3050 Laptop with 4 GB VRAM, power cap 75 W.
- About 3 GB of VRAM is usable in practice. Windows and apps hold about 800 MiB.
- The PyTorch wheels (torch 2.14.0+cu126) bring their own CUDA, so the installed CUDA Toolkit is not needed.
- The Radeon integrated GPU cannot be used for PyTorch here.
- Put big downloads (models, datasets) on D:. `HF_HOME` is `D:\hf_cache`.

## 2. What was done
| Step | Script | Result |
|---|---|---|
| GPU stress / TFLOPS | `01` | 100% utilisation, power-capped at 75 W |
| CNN on MNIST | `02`, `06` | about 99% accuracy; 15 to 21x faster on GPU than CPU |
| Autoencoder | `03`, `07` | latent 32: MSE about 0.005; latent 128: about 0.0021; latent 2 collapses |
| Small pretrained LLM chat | `04` | Qwen2.5-0.5B-Instruct in fp16 (written, run by hand; results not logged in this project) |
| Tiny GPT from scratch | `05` | 10.8 M parameters, about 110k tok/s, 1.6 GB VRAM, overfits after step 2000 |

Not done: `00_check_gpu.py` through the script, Nsight Systems profiling, the temperature cross-check.

## 3. Main findings

### The GPU is far faster than the CPU
- CNN, 10 epochs, batch 512: CPU 318 s, GPU FP32 22 s, GPU mixed precision 28 s.
- Per steady epoch: CPU about 31 s, GPU FP32 2.1 s, GPU mixed 1.5 s.
- Autoencoder: GPU FP32 is 14 to 16x faster per epoch.
- Accuracy is the same on CPU and GPU. The small differences are noise.

### Mixed precision is not always faster
- CNN: faster per epoch (about 40k img/s vs 28.5k), but epoch 1 pays a big cuDNN warm-up (14.7 s). Over 10 epochs FP32 wins in total. It pays off after about 20 epochs.
- Tiny autoencoder: FP32 is faster, because the model is too small for the fp16 overhead to pay off.
- Lesson: measure, do not assume.

### Batch size
- Best CNN batch size was 512 (about 40k img/s, 99% accuracy). VRAM peak 1.1 to 1.4 GB.
- Batch 2048 was run too and overwrote `cnn_mnist.pt`.

### Models that fit in 4 GB
- A 0.5B LLM in fp16 fits easily (well under 1 GB).
- A 10.8 M parameter GPT trained with batch 64 x 256 tokens peaks at 1602 MB.
- A 1.5B model in fp16 is about 3 GB, so it is at the limit.

### Bugs and failure modes seen
- **Autoencoder latent 2 collapse:** the output goes all-black and test MSE is stuck at 0.11396 on CPU and GPU, with and without mixed precision. So precision is not the cause. Suspected cause (unverified): learning rate 2e-3 with a 2-number bottleneck.
- **Overfitting in the tiny GPT:** val loss was best at step 2000 (1.525), then rose to 1.612 by step 3000 while train loss kept falling (1.023). The data is only about 1 MB. The script saves the last checkpoint, not the best.
- **Suspicious temperature:** it reads a flat 50 to 51 C under full load. Unverified; cross-check with HWiNFO or Armoury Crate.
- **CPU epoch 10 slowdown:** 37.7 s vs about 31 s, cause unknown.

## 4. Habits that worked
- Always run with `.venv\Scripts\python.exe`, never the system Python.
- Run each device or mode in its own process so warm-up does not leak between runs.
- Call `torch.cuda.synchronize()` before and after timing GPU code. Ignore epoch 1 for steady-state speed.
- Run a short smoke test (`--steps 200`) before a long run.
- Do not edit the numbered scripts to make an experiment work. Put variants in new files.
- Log every experiment to `PROJECT_LOG.md` and `results.csv`, and say when a result looks suspicious.
- Note when a run overwrites an output file.

## 5. Open questions (see `ROADMAP.md`)
- Why does latent 2 collapse, and does a lower learning rate fix it?
- Is the 50 to 51 C temperature real?
- Tiny GPT: save the best checkpoint, add dropout or use a smaller model.
- LLM tok/s on CPU vs GPU for the 0.5B model.
- Try `torch.compile`, channels_last, BF16, gradient checkpointing, and QLoRA on a very small model.
- Profile with Nsight Systems (needs an Administrator PowerShell).
