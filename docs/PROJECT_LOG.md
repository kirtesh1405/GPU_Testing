# Project log

Newest entries go at the bottom. Machine-readable results are in [results.csv](results.csv).
Setup: Ryzen 7 4800H, RTX 3050 Laptop 4 GB (75 W), Windows 11, Python 3.11.4 venv, torch 2.14.0+cu126.

## 2026-12-13 Setup
- System checked (read-only): see [../system_report.md](../system_report.md).
- CUDA Toolkit 12.9 confirmed (`nvcc` 12.9.41, `CUDA_PATH` set). Not needed by the pip wheels.
- README steps 1 and 2 done: `.venv` (Python 3.11.4), torch 2.14.0+cu126, torchvision 0.29.0+cu126, transformers 5.27.1, numpy 2.4.6.
- `HF_HOME=D:\hf_cache` set for the session and permanently (user environment).
- `00_check_gpu.py` has not been run as a script, but every later script confirmed CUDA works.

## 2026-12-13 Stress tests (script 01 and a scratchpad VRAM test)
| Test | GPU FP32 | GPU FP16 | CPU FP32 | Util | Temp | Power | VRAM used |
|---|---|---|---|---|---|---|---|
| 60 s, size 4096 | 7.21 TFLOPS | 15.36 | 0.27 | 100% | 50 C | 74 W (69.8 to 75.2) | 297 MiB |
| 180 s, size 8192 | 7.69 TFLOPS | 15.25 | 0.26 | 99.5% avg | 51 C | 73.3 W avg | 873 MiB |
| 300 s, about 3 GB ballast + matmul | n/a | n/a | n/a | 99.9% avg | 51 C | 73.8 W avg | 3057 MiB |
- GPU sits on its 75 W cap, so compute cannot be pushed harder. No throttling, no crashes.
- Temperature never moved from 50 to 51 C. That is unusually flat; verify with HWiNFO or Armoury Crate before trusting it.
- Plots: `outputs/stress_hard.png`, `outputs/stress_vram.png`. The VRAM test script was not kept (scratchpad only).
- Only about 3 GB of the 4 GB could be used (3303 MiB free at start, 300 MiB margin kept).

## 2026-12-13 CNN on MNIST (script 02), batch size comparison, 5 epochs, mixed precision
| Batch | img/s (epochs 2 to 5) | Peak VRAM | Final test acc |
|---|---|---|---|
| 64 | about 12,500 | 1,096 MB | 99.28% |
| 512 | about 40,300 | 1,096 MB | 99.03% |
| 2048 | about 43,600 | 1,413 MB | 98.91% |
- Small batches leave the GPU idle between steps; 512 is the sweet spot. Peak VRAM for 64 and 512 is set by the test pass and the dataset on the GPU (about 220 MB), not the batch.
- `outputs/cnn_mnist.pt` currently holds the batch 2048 model (last run overwrote the others).

## 2026-12-13 CPU vs GPU on the CNN (script 06), batch 512, 10 epochs
| Setup | Total | Steady epoch | img/s | Speedup (total) | Final acc |
|---|---|---|---|---|---|
| CPU FP32 | 317.9 s | about 31.0 s | about 1,900 | 1x | 98.88% |
| GPU FP32 | 21.9 s | 2.11 s | about 28,500 | 14.5x | 99.30% |
| GPU mixed precision | 28.1 s | 1.49 s | about 40,300 | 11.3x | 99.10% |
- Mixed precision epoch 1 took 14.7 s (cuDNN search), so over 10 epochs FP32 wins in total; it pays off after about 20 epochs.
- Accuracy differences are noise. CPU epoch 10 was slower (37.7 s), cause unknown.

## 2026-12-13 Autoencoder (scripts 03 and 07), 10 epochs, batch 512
Test MSE (final epoch):
| Latent | GPU `03` (mixed) | GPU mixed (07) | GPU FP32 | CPU FP32 |
|---|---|---|---|---|
| 2 | 0.11396 | 0.11396 | 0.11396 | 0.11396 |
| 32 | 0.00498 | 0.00530 | 0.00510 | 0.00512 |
| 128 | 0.00213 | 0.00222 | 0.00212 | 0.00214 |

Time per steady epoch (CPU / GPU FP32 / GPU mixed): latent 2: 11.0 / 0.76 / 1.17 s; latent 32: 11.4 / 0.77 / 1.17 s; latent 128: 13.7 / 0.85 / 1.18 s.
- GPU FP32 is 14 to 16x faster than the CPU per epoch. Mixed precision is about 50% slower than FP32 here (model too small).
- **Open issue:** latent 2 collapses to an all-black output on every device (MSE identical every epoch). Not caused by mixed precision. Likely cause (unverified): learning rate 2e-3 with a 2-number bottleneck drives the decoder to an all-zero state.
- Images: `outputs/reconstruction_gpu_latent{2,32,128}.png` (from `03`) and `outputs/reconstruction_{cpu,gpu_fp32,gpu_amp}_latent{2,32,128}.png` (from `07`).

## Files added by Claude in this project
`06_cpu_vs_gpu.py`, `07_autoencoder_cpu_vs_gpu.py`, `system_report.md`, `CLAUDE.md`, `docs/`, `.claude/skills/`. README got section 10 (CPU vs GPU CNN timing).
README has not yet been updated for the autoencoder comparison (script 07).

## 2026-12-13 Tiny character-level GPT (script 05), Tiny Shakespeare, mixed precision, batch 64 x 256 tokens
Model: 10.8 M parameters, 6 layers, d=384. Smoke test `--steps 200` passed (exit 0, finite loss). Then `--steps 3000`:
| Step | Train loss | Val loss | tok/s | Peak VRAM |
|---|---|---|---|---|
| 200 (smoke) | 2.369 | 2.378 | 108,311 | 1602 MB |
| 250 | 2.276 | 2.296 | 109,767 | 1602 MB |
| 500 | 1.794 | 1.929 | 110,153 | 1602 MB |
| 1000 | 1.498 | 1.650 | 109,967 | 1602 MB |
| 1500 | 1.327 | 1.564 | 109,960 | 1602 MB |
| 2000 | 1.188 | **1.525** (best) | 109,950 | 1602 MB |
| 2500 | 1.143 | 1.571 | 109,793 | 1602 MB |
| 3000 | 1.023 | 1.612 | 109,700 | 1602 MB |
- Speed is flat at about 110k tokens/s; the full 3000 steps took about 7.5 minutes.
- **Overfitting:** val loss is lowest at step 2000 and rises after, while train loss keeps falling. Tiny Shakespeare is only about 1 MB and the model has 10.8 M parameters, so it memorises. More steps will not help; more dropout, a smaller model or more data would.
- Samples: after 200 steps mostly nonsense words; after 3000 steps it has play-style speaker names and line structure, with many invented words and some repeated words ("of of").
- The checkpoint is saved every 250 steps, so `outputs/tiny_gpt.pt` holds the step 3000 weights (the overfit ones), not the best step 2000 ones.
- Output files: `outputs/tiny_gpt.pt` and `outputs/sample.txt`. The 3000-step run overwrote both files from the smoke test. `data/shakespeare.txt` was downloaded (about 1.1 MB).
