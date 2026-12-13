"""CNN digit classifier with mixed precision and NVTX ranges for Nsight Systems."""
import argparse
import time
import torch
from torch import nn
from torch.cuda import nvtx
from common import OUT, get_device, get_logger, mnist_tensors, peak_vram_mb


def build_model():
    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(block(1, 32), block(32, 64), block(64, 128), nn.Flatten(),
                         nn.Dropout(0.25), nn.Linear(128 * 3 * 3, 10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision to compare")
    args = ap.parse_args()
    log = get_logger("02_cnn")
    torch.manual_seed(42)
    device = get_device()
    xtr, ytr = mnist_tensors(True, device, log)
    xte, yte = mnist_tensors(False, device, log)

    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=not args.no_amp)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        t = time.perf_counter()
        perm = torch.randperm(len(xtr), device=device)
        with nvtx.range(f"epoch_{epoch}"):
            for idx in perm.split(args.batch_size):
                opt.zero_grad(set_to_none=True)
                with nvtx.range("forward"), torch.amp.autocast("cuda", enabled=not args.no_amp):
                    loss = loss_fn(model(xtr[idx]), ytr[idx])
                with nvtx.range("backward"):
                    scaler.scale(loss).backward()
                with nvtx.range("optimizer"):
                    scaler.step(opt)
                    scaler.update()
        torch.cuda.synchronize()
        secs = time.perf_counter() - t

        model.eval()
        with torch.inference_mode():
            pred = torch.cat([model(b).argmax(1) for b in xte.split(1000)])
        acc = (pred == yte).float().mean().item()
        log.info("epoch %d loss=%.4f test_acc=%.4f %.0f img/s peak_vram=%.0f MB",
                 epoch, loss.item(), acc, len(xtr) / secs, peak_vram_mb())
    torch.save(model.state_dict(), OUT / "cnn_mnist.pt")
    log.info("Saved outputs/cnn_mnist.pt")


if __name__ == "__main__":
    main()
