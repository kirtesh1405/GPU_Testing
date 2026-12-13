"""Train a tiny GPT from scratch (character level) on Tiny Shakespeare."""
import argparse
import math
import time
import urllib.request
import torch
from torch import nn
from torch.cuda import nvtx
from torch.nn import functional as F
from common import DATA, OUT, get_device, get_logger, peak_vram_mb, retry

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(0.1))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.heads, C // self.heads).transpose(1, 2)
                   for t in self.qkv(self.ln1(x)).chunk(3, dim=-1))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # causal = no peeking ahead
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    def __init__(self, vocab, block=256, d=384, heads=6, layers=6):
        super().__init__()
        self.block = block
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(block, d)
        self.blocks = nn.Sequential(*[Block(d, heads) for _ in range(layers)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, vocab)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        return self.head(self.ln(self.blocks(x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()
    log = get_logger("05_tiny_llm")
    torch.manual_seed(42)
    device = get_device()

    path = DATA / "shakespeare.txt"
    if not path.exists():
        retry(lambda: urllib.request.urlretrieve(URL, path), log=log)
    text = path.read_text(encoding="utf-8")
    assert len(text) > 1_000_000, "Download looks incomplete: delete data/shakespeare.txt and rerun"

    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], device=device)
    split = int(0.9 * len(data))
    train, val = data[:split], data[split:]

    model = TinyGPT(len(chars)).to(device)
    L = model.block
    log.info("Parameters: %.1f M", sum(p.numel() for p in model.parameters()) / 1e6)

    def batch(d):
        ix = torch.randint(len(d) - L - 1, (args.batch_size,), device=device)
        offs = ix[:, None] + torch.arange(L, device=device)
        return d[offs], d[offs + 1]

    def loss_of(d):
        x, y = batch(d)
        with torch.amp.autocast("cuda"):
            logits = model(x)
            return F.cross_entropy(logits.flatten(0, 1), y.flatten())

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    t, last = time.perf_counter(), 0
    for step in range(1, args.steps + 1):
        with nvtx.range("train_step"):
            opt.zero_grad(set_to_none=True)
            loss = loss_of(train)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        if step % 250 == 0 or step == args.steps:
            model.eval()
            with torch.inference_mode():
                v = sum(loss_of(val).item() for _ in range(20)) / 20
            model.train()
            assert math.isfinite(v), "Loss is NaN/Inf"
            rate = (step - last) * args.batch_size * L / (time.perf_counter() - t)
            log.info("step %d train=%.3f val=%.3f %.0f tok/s vram=%.0f MB",
                     step, loss.item(), v, rate, peak_vram_mb())
            torch.save({"model": model.state_dict(), "chars": chars}, OUT / "tiny_gpt.pt")
            t, last = time.perf_counter(), step

    model.eval()
    idx = torch.tensor([[stoi["\n"]]], device=device)
    with torch.inference_mode():
        for _ in range(500):
            probs = F.softmax(model(idx[:, -L:])[:, -1] / 0.8, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
    sample = "".join(chars[i] for i in idx[0].tolist())
    (OUT / "sample.txt").write_text(sample, encoding="utf-8")
    log.info("Generated text:\n%s", sample)


if __name__ == "__main__":
    main()
