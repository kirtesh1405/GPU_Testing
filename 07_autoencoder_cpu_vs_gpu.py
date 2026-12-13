"""Autoencoder on CPU or GPU with the same model/seed as 03_autoencoder_mnist.py, timing every epoch.

    python 07_autoencoder_cpu_vs_gpu.py --mode cpu      --latent 32
    python 07_autoencoder_cpu_vs_gpu.py --mode gpu_fp32 --latent 32
    python 07_autoencoder_cpu_vs_gpu.py --mode gpu_amp  --latent 32   (same maths as 03)
Saves outputs/reconstruction_<mode>_latent<N>.png (top row original, bottom row rebuilt).
"""
import argparse
import importlib
import time
import torch
from torch import nn
from torchvision.utils import save_image
from common import OUT, get_logger, mnist_tensors

AutoEncoder = importlib.import_module("03_autoencoder_mnist").AutoEncoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cpu", "gpu_fp32", "gpu_amp"], required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--latent", type=int, default=32)
    args = ap.parse_args()
    log = get_logger("07_ae_cpu_vs_gpu")

    on_gpu = args.mode != "cpu"
    amp = args.mode == "gpu_amp"
    if on_gpu and not torch.cuda.is_available():
        raise SystemExit("CUDA not available. Activate .venv and install the cu126 build (README step 2).")
    device = torch.device("cuda" if on_gpu else "cpu")

    torch.manual_seed(42)
    xtr, _ = mnist_tensors(True, device, log)
    xte, _ = mnist_tensors(False, device, log)
    model = AutoEncoder(args.latent).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    log.info("mode=%s latent=%d device=%s", args.mode, args.latent, device)

    times = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        if on_gpu:
            torch.cuda.synchronize()
        t = time.perf_counter()
        for idx in torch.randperm(len(xtr), device=device).split(args.batch_size):
            x = xtr[idx]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp):
                loss = nn.functional.mse_loss(model(x), x)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        if on_gpu:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
        model.eval()
        with torch.inference_mode():
            mse = nn.functional.mse_loss(model(xte), xte).item()
        log.info("epoch %d time=%.2fs test_mse=%.5f", epoch, times[-1], mse)

    with torch.inference_mode():
        sample = xte[:10]
        save_image(torch.cat([sample, model(sample)]).cpu(), OUT / f"reconstruction_{args.mode}_latent{args.latent}.png", nrow=10)
    steady = times[1:] or times
    log.info("RESULT mode=%s latent=%d total=%.1fs steady_epoch=%.2fs final_test_mse=%.5f",
             args.mode, args.latent, sum(times), sum(steady) / len(steady), mse)


if __name__ == "__main__":
    main()
