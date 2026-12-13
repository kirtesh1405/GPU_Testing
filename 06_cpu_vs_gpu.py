"""Time the same CNN training loop on CPU, GPU FP32 and GPU mixed precision (AMP).

Reuses the model from 02_cnn_mnist.py and the MNIST loader from common.py.
Run once per mode so each gets a fresh process (fair timing, no shared warm-up):
    python 06_cpu_vs_gpu.py --mode cpu --epochs 10
    python 06_cpu_vs_gpu.py --mode gpu_fp32 --epochs 10
    python 06_cpu_vs_gpu.py --mode gpu_amp --epochs 10
"""
import argparse
import importlib
import time
import torch
from torch import nn
from common import get_logger, mnist_tensors

build_model = importlib.import_module("02_cnn_mnist").build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cpu", "gpu_fp32", "gpu_amp"], required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=512)
    args = ap.parse_args()
    log = get_logger("06_cpu_vs_gpu")

    on_gpu = args.mode != "cpu"
    amp = args.mode == "gpu_amp"
    if on_gpu and not torch.cuda.is_available():
        raise SystemExit("CUDA not available. Activate .venv and install the cu126 build (README step 2).")
    device = torch.device("cuda" if on_gpu else "cpu")
    if on_gpu:
        torch.backends.cudnn.benchmark = True

    torch.manual_seed(42)
    xtr, ytr = mnist_tensors(True, device, log)
    xte, yte = mnist_tensors(False, device, log)
    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_fn = nn.CrossEntropyLoss()
    log.info("mode=%s device=%s cpu_threads=%d batch=%d", args.mode, device, torch.get_num_threads(), args.batch_size)

    times = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        if on_gpu:
            torch.cuda.synchronize()  # GPU calls are async: sync before and after timing
        t = time.perf_counter()
        for idx in torch.randperm(len(xtr), device=device).split(args.batch_size):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp):
                loss = loss_fn(model(xtr[idx]), ytr[idx])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        if on_gpu:
            torch.cuda.synchronize()
        secs = time.perf_counter() - t
        times.append(secs)

        model.eval()
        with torch.inference_mode():
            pred = torch.cat([model(b).argmax(1) for b in xte.split(1000)])
        acc = (pred == yte).float().mean().item()
        log.info("epoch %d time=%.2fs %.0f img/s test_acc=%.4f", epoch, secs, len(xtr) / secs, acc)

    steady = times[1:] or times  # epoch 1 includes one-off warm-up
    log.info("RESULT mode=%s total=%.1fs steady_epoch=%.2fs steady_img/s=%.0f final_acc=%.4f",
             args.mode, sum(times), sum(steady) / len(steady), len(xtr) * len(steady) / sum(steady), acc)


if __name__ == "__main__":
    main()
