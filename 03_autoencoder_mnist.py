"""Convolutional autoencoder: compress 784 pixels to a small vector and rebuild the digit."""
import argparse
import torch
from torch import nn
from common import OUT, get_device, get_logger, mnist_tensors, peak_vram_mb


class AutoEncoder(nn.Module):
    def __init__(self, latent=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, 2, 1), nn.ReLU(),   # 14x14
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),  # 7x7
            nn.Flatten(), nn.Linear(64 * 7 * 7, latent))
        self.decoder = nn.Sequential(
            nn.Linear(latent, 64 * 7 * 7), nn.ReLU(), nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Sigmoid())

    def forward(self, x):
        return self.decoder(self.encoder(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--latent", type=int, default=32)
    args = ap.parse_args()
    log = get_logger("03_autoencoder")
    torch.manual_seed(42)
    device = get_device()
    xtr, _ = mnist_tensors(True, device, log)
    xte, _ = mnist_tensors(False, device, log)

    model = AutoEncoder(args.latent).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    scaler = torch.amp.GradScaler("cuda")
    for epoch in range(1, args.epochs + 1):
        model.train()
        for idx in torch.randperm(len(xtr), device=device).split(args.batch_size):
            x = xtr[idx]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                loss = nn.functional.mse_loss(model(x), x)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        model.eval()
        with torch.inference_mode():
            test = nn.functional.mse_loss(model(xte), xte).item()
        log.info("epoch %d test_mse=%.5f peak_vram=%.0f MB", epoch, test, peak_vram_mb())

    from torchvision.utils import save_image
    with torch.inference_mode():
        sample = xte[:10]
        save_image(torch.cat([sample, model(sample)]), OUT / "reconstruction.png", nrow=10)
    torch.save(model.state_dict(), OUT / "autoencoder.pt")
    log.info("Open outputs/reconstruction.png (top: original, bottom: rebuilt)")


if __name__ == "__main__":
    main()
