---
name: run-experiment
description: Run one of the GPU_Testing scripts (00 to 07) safely with the project venv, check it succeeded, and summarise the numbers. Use when the user asks to run a script, a README step, or a benchmark or training experiment in this project.
---

# Run an experiment

1. Read `CLAUDE.md` rules if not already loaded. Work from the project folder.
2. Confirm the script and arguments (see the table in `CLAUDE.md` or the README step). If the script would download something large (LLM models, datasets), say how big it is first.
3. Run with the venv interpreter only: `.\.venv\Scripts\python.exe <script>.py <args>`.
   - Long runs (more than 2 minutes): run in the background and wait for the result; do not poll in a loop.
   - PowerShell shows script log lines as a red `NativeCommandError` when stderr is redirected. That is normal if the exit code is 0.
   - For stress tests, the 90 C guard in `01_benchmark_stress.py` must stay on.
4. Check the exit code and the last `RESULT` or `epoch` lines. If it failed, stop and report the real error. Do not install packages or edit numbered scripts to work around it.
5. Summarise as a table (time, img/s or tok/s, peak VRAM, accuracy/loss) and say what is odd or suspicious.
6. Record the run with the `log-results` skill.
