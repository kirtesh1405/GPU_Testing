# Roadmap

Status: [x] done, [ ] to do. Update this file when something is finished or a new idea comes up.

## Original README steps
- [x] 1. Virtual environment (Python 3.11)
- [x] 2. Install PyTorch cu126 + requirements, `HF_HOME` on D:
- [ ] 3. Run `00_check_gpu.py` and keep the PASS line in the log (CUDA already proven by later scripts)
- [x] 4. Stress test (`01`): 60 s, 180 s and a 5-minute full-VRAM run
- [x] 5. CNN on MNIST (`02`): batch sizes 64, 512, 2048
- [x] 6. Autoencoder (`03`) with latent 2, 32, 128 (latent 2 collapsed, see below)
- [ ] 7. Run a pre-trained LLM (`04_llm_chat.py`): default Qwen2.5-0.5B-Instruct, then Qwen2.5-1.5B-Instruct (tight on 4 GB). Record tok/s and VRAM
- [x] 8. Train the tiny LLM (`05_train_tiny_llm.py`): `--steps 200` smoke test, then `--steps 3000`
- [ ] 9. Profile with Nsight Systems (needs an Administrator PowerShell). Check the `nsys.exe` path first

## Open questions and issues
- [ ] Autoencoder latent 2 collapse: try a lower learning rate (for example 3e-4 to 1e-3), a different seed, a LeakyReLU/linear last encoder layer, or a longer warm-up. Confirm the cause before claiming it.
- [ ] Temperature always reads 50 to 51 C under full load. Cross-check with HWiNFO or Armoury Crate (Turbo mode, charger plugged in).
- [ ] `cnn_mnist.pt` was overwritten by the batch 2048 run. Retrain with batch 512 if a good model is wanted.
- [ ] CPU epoch 10 of the CNN run took 37.7 s versus about 31 s before. Check for background load.
- [ ] README section for the autoencoder CPU vs GPU comparison (script 07) is missing.

## Ideas for later
- [ ] Tiny LLM overfits after step 2000 (val 1.525 -> 1.612). Try keeping the best checkpoint (save on lowest val), higher dropout, or a smaller model.
- [ ] Compare CPU/GPU for the LLM work (`04`): tok/s on CPU vs GPU for the 0.5B model.
- [ ] Add a `--compile` (torch.compile) test and a channels_last test on the CNN and measure the gain.
- [ ] Try BF16 vs FP16 autocast (RTX 30 series supports BF16).
- [ ] Gradient checkpointing and gradient accumulation to fit larger models in 4 GB.
- [ ] Fine-tune a small pretrained model (for example DistilBERT or ResNet18) and record the largest batch that fits.
- [ ] QLoRA on a very small LLM to see the limit of 4 GB.
- [ ] A single `run_all.ps1` or Python driver that runs a chosen set of experiments and fills `docs/results.csv`.
- [ ] Plot helper kept in the project (`plot_log.py`) for stress logs, instead of a scratchpad script.
- [ ] Put the project under git once the layout is stable.
