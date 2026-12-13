# GPU_Testing: learn your RTX 3050 (4 GB) step by step

Run everything in the VS Code terminal (PowerShell), inside this folder.
Plug in the charger and set Armoury Crate to Performance or Turbo.

## 1. Virtual environment (Python 3.11)
    py -3.11 -m venv .venv
    Set-ExecutionPolicy -Scope Process RemoteSigned
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
Check: `python --version` shows 3.11.x. In VS Code: Ctrl+Shift+P > Python: Select Interpreter > .venv

## 2. Install PyTorch (CUDA 12.6 build)
    pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
    pip install -r requirements.txt

Why cu126: your driver (576.02) supports up to CUDA 12.9. cu130 and newer need a newer driver.
PyTorch 2.14 is the last release with CUDA 12 builds, and cu128 stopped at an older version (2.11).
The CUDA Toolkit 12.9 you installed is not used by these wheels. It does no harm.

Keep model downloads off C: (run before step 7):

    setx HF_HOME D:\hf_cache
Then close and reopen VS Code and activate .venv again.

## 3. Verify the GPU
    python 00_check_gpu.py
Expect `PASS: GPU is ready` and the RTX 3050 name.

## 4. Make the GPU work hard
Second terminal (live monitor):

    nvidia-smi -l 1
First terminal:

    python 01_benchmark_stress.py --seconds 60
Look at: CPU vs GPU TFLOPS, FP32 vs FP16, utilisation, temperature. The script stops at 90 C.

## 5. CNN on MNIST
    python 02_cnn_mnist.py --epochs 5
Expect about 99% test accuracy. Then experiment and note img/s and VRAM:

    python 02_cnn_mnist.py --no-amp
    python 02_cnn_mnist.py --batch-size 64
    python 02_cnn_mnist.py --batch-size 2048
Small models often leave the GPU under-used. A bigger batch usually raises throughput.

## 6. Autoencoder
    python 03_autoencoder_mnist.py --epochs 10
Open `outputs/reconstruction.png`. Then try `--latent 2` and `--latent 128` and compare blur.

## 7. Run a pre-trained LLM
    python 04_llm_chat.py
First run downloads about 1 GB. Watch tok/s and VRAM. Then try a bigger one (about 3 GB download):

    python 04_llm_chat.py --model Qwen/Qwen2.5-1.5B-Instruct
It is tight on 4 GB, so close other GPU apps.

## 8. Train your own tiny LLM
    python 05_train_tiny_llm.py --steps 200      # quick smoke test
    python 05_train_tiny_llm.py --steps 3000     # real run
Loss should fall and the sample should start to look like a play. It will not answer questions:
it only learns character patterns. If you run out of memory use `--batch-size 32`.

## 9. Profile with Nsight Systems 2026.6.1
On Windows the `nsys` CLI needs Administrator rights: open PowerShell as Administrator,
`cd` to this folder, then activate .venv.

    $nsys = "C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.6.1\target-windows-x64\nsys.exe"
    & $nsys profile --trace=cuda,nvtx,cublas --gpu-metrics-devices=all -o outputs\cnn_profile python 02_cnn_mnist.py --epochs 1

If the path differs, search for nsys.exe under `C:\Program Files\NVIDIA Corporation`.
If GPU metrics fail on your card, remove `--gpu-metrics-devices=all` and run again.
Open `outputs\cnn_profile.nsys-rep` in the Nsight Systems app.

What to read:
- CUDA HW row: solid blocks mean the GPU is busy, gaps mean it is waiting.
- NVTX row: time spent in forward, backward and optimizer.
- GPU Metrics: SM activity and memory bandwidth.

For the tiny LLM: same command ending in `python 05_train_tiny_llm.py --steps 50`.

## 10. CPU vs GPU timing (same CNN)
Run each mode in its own process so the timing is fair (the CPU run takes about 5 minutes):

    python 06_cpu_vs_gpu.py --mode gpu_amp  --epochs 10
    python 06_cpu_vs_gpu.py --mode gpu_fp32 --epochs 10
    python 06_cpu_vs_gpu.py --mode cpu      --epochs 10
Each run ends with a `RESULT` line (total time, steady time per epoch, img/s, accuracy) in `logs/06_cpu_vs_gpu.log`.

My results (batch 512, 10 epochs, Ryzen 7 4800H vs RTX 3050 Laptop):

| Setup | Total | Per epoch (steady) | img/s | Speedup (total) | Final accuracy |
|---|---|---|---|---|---|
| CPU FP32 | 317.9 s | ~31.0 s | ~1,900 | 1x | 98.88% |
| GPU FP32 | 21.9 s | 2.11 s | ~28,500 | 14.5x | 99.30% |
| GPU mixed precision | 28.1 s | 1.49 s | ~40,300 | 11.3x | 99.10% |

How to read it:
- The GPU is about 15x (FP32) to 21x (mixed precision) faster per epoch, with the same accuracy.
- Epoch 1 on the GPU is slower: cuDNN tests algorithms once (14.7 s with mixed precision, 2.9 s in FP32).
  That is why mixed precision loses over 10 epochs but wins per epoch. It pays off after about 20 epochs.
- Accuracy differences of a few tenths of a percent are run-to-run noise, not a CPU/GPU effect.

Batch size matters too (`02_cnn_mnist.py`, 5 epochs): batch 64 gave about 12,500 img/s, 512 gave about 40,300 and
2048 gave about 43,600. Peak VRAM was 1,096 MB (64 and 512) and 1,413 MB (2048). Batch 512 is the sweet spot.

## Troubleshooting
| Problem | Fix |
|---|---|
| CUDA not available | Wrong environment or CPU wheel. Check `pip show torch` shows `+cu126`, else uninstall and repeat step 2 |
| Out of memory | Lower `--batch-size`, close browsers and games |
| Very slow | Charger unplugged or silent mode |
| Activate.ps1 blocked | Run the Set-ExecutionPolicy line from step 1 |

## Using Claude Code in this folder
- "Read README.md and run step 1 to 3. Stop if anything fails."
- "Explain 02_cnn_mnist.py line by line, in simple words."
- "Run step 5 with batch sizes 64, 512, 2048 and make a table of img/s, VRAM and accuracy."
- "Run step 10 for 10 epochs in all three modes and compare the total time."

## Where logs and results go
`logs/` has one log file per script. `outputs/` has models, images and profiles. `data/` has datasets.
