"""CPU vs GPU speed test, then a time-limited stress loop with a temperature guard."""
import argparse
import time
import torch
from common import get_device, get_logger, gpu_stats, peak_vram_mb


def tflops(device, n, dtype, reps):
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)
    a @ b  # warm-up
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        a @ b
    if device.type == "cuda":
        torch.cuda.synchronize()  # GPU calls are async: sync before timing
    return 2 * n**3 * reps / (time.perf_counter() - t) / 1e12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--size", type=int, default=4096)
    ap.add_argument("--max-temp", type=int, default=90)
    args = ap.parse_args()
    log = get_logger("01_stress")
    gpu = get_device()

    log.info("CPU FP32: %.2f TFLOPS", tflops(torch.device("cpu"), 2048, torch.float32, 3))
    log.info("GPU FP32: %.2f TFLOPS", tflops(gpu, args.size, torch.float32, 20))
    log.info("GPU FP16: %.2f TFLOPS", tflops(gpu, args.size, torch.float16, 20))

    log.info("Stress for %d s (Ctrl+C to stop)", args.seconds)
    a = torch.randn(args.size, args.size, device=gpu, dtype=torch.float16)
    b = torch.randn_like(a)
    end, last = time.time() + args.seconds, 0.0
    while time.time() < end:
        for _ in range(20):
            a @ b
        torch.cuda.synchronize()
        if time.time() - last >= 2:
            last, s = time.time(), gpu_stats()
            log.info("util=%s%% mem=%s MiB temp=%s C power=%s W",
                     s.get("util"), s.get("mem_mib"), s.get("temp_c"), s.get("power_w"))
            if (s.get("temp_c") or 0) >= args.max_temp:
                log.warning("Temperature limit reached, stopping")
                break
    log.info("Done. Peak VRAM %.0f MB", peak_vram_mb())


if __name__ == "__main__":
    main()
