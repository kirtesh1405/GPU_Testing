"""Run a small open LLM locally and measure tokens/sec."""
import argparse
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
from common import get_device, get_logger, peak_vram_mb, retry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    args = ap.parse_args()
    log = get_logger("04_llm")
    device = get_device()
    tok = retry(lambda: AutoTokenizer.from_pretrained(args.model), log=log)
    model = retry(lambda: AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16), log=log)
    model.to(device).eval()
    log.info("Loaded %s | %.0f MB VRAM", args.model, peak_vram_mb())
    streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)

    while True:
        q = input("\nYou (or 'exit'): ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        if not q:
            continue
        inputs = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                         return_tensors="pt", return_dict=True).to(device)
        t = time.perf_counter()
        try:
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                     do_sample=True, temperature=0.7, streamer=streamer)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            log.error("Out of VRAM. Use a smaller model or fewer tokens.")
            continue
        n = out.shape[1] - inputs["input_ids"].shape[1]
        log.info("%d tokens, %.1f tok/s, peak VRAM %.0f MB", n, n / (time.perf_counter() - t), peak_vram_mb())


if __name__ == "__main__":
    main()
