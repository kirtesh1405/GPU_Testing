"""Verify PyTorch can see and use the GPU."""
import sys
import torch
from common import get_device, get_logger, gpu_stats

log = get_logger("00_check")
log.info("Python %s", sys.version.split()[0])
log.info("PyTorch %s | built with CUDA %s", torch.__version__, torch.version.cuda)
device = get_device()
p = torch.cuda.get_device_properties(0)
log.info("GPU: %s | %.1f GB VRAM | %d compute units", p.name, p.total_memory / 1024**3, p.multi_processor_count)
log.info("cuDNN %s | BF16 supported: %s", torch.backends.cudnn.version(), torch.cuda.is_bf16_supported())
a = torch.randn(1000, 1000, device=device)
assert torch.isfinite(a @ a).all(), "GPU math returned NaN/Inf"
log.info("nvidia-smi: %s", gpu_stats())
log.info("PASS: GPU is ready")
