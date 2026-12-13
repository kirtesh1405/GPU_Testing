"""Load the trained tiny GPT (outputs/tiny_gpt.pt) and generate text from a prompt."""
import argparse
import importlib
import torch
from torch.nn import functional as F
from common import OUT, get_device

ap = argparse.ArgumentParser()
ap.add_argument("--prompt", default="\n")
ap.add_argument("--tokens", type=int, default=500)
ap.add_argument("--temp", type=float, default=0.8)
args = ap.parse_args()

device = get_device()
ckpt = torch.load(OUT / "tiny_gpt.pt", map_location=device)
chars = ckpt["chars"]
stoi = {c: i for i, c in enumerate(chars)}
TinyGPT = importlib.import_module("05_train_tiny_llm").TinyGPT  # file name starts with a digit

model = TinyGPT(len(chars)).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

idx = torch.tensor([[stoi[c] for c in args.prompt]], device=device)
with torch.inference_mode():
    for _ in range(args.tokens):
        probs = F.softmax(model(idx[:, -model.block:])[:, -1] / args.temp, dim=-1)
        idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
print("".join(chars[i] for i in idx[0].tolist()))
