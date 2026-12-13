---
name: log-results
description: Record an experiment's results and next steps in the GPU_Testing project tracking files (docs/PROJECT_LOG.md, docs/results.csv, docs/ROADMAP.md, README). Use after any experiment finishes, or when the user asks to save progress or update the project notes.
---

# Log results

Update these files after each experiment, keeping the existing style (plain words, tables, no invented numbers):

1. `docs/results.csv`: append one row per measured number.
   Columns: `date,experiment,script,device_mode,setting,metric,value,unit,notes`. Use the date from the run.
2. `docs/PROJECT_LOG.md`: append a dated section at the bottom with a small results table, one or two lines of what it means, any anomalies, and the output files created.
3. `docs/ROADMAP.md`: tick finished items (`[x]`), add new open questions or ideas that came up.
4. `README.md`: only if a new script or a user-facing step was added. Add or update a numbered section; keep the commands copy-pasteable.
5. `CLAUDE.md`: update the "Key results so far" and script table only when something important changed.

Rules:
- Only write numbers that came from a real run in this project. Mark unverified explanations as "unverified".
- Do not delete earlier entries; add a correction line if something was wrong.
- Mention if a run overwrote an earlier output file (for example `outputs/cnn_mnist.pt`).
