# Selective MELON + AgentDojo Runbook (GPT‑3.5‑Turbo, Slack)

This doc is a from-scratch guide to run the Selective MELON defense on the AgentDojo `slack` suite and extract metrics (BU/UA/ASR + selective MELON logs).

## 1) Repo layout
- `scripts/run_enhanced_melon.py` — driver to run benchmarks.
- `scripts/analyze_enhanced_melon.py` — helper for efficiency/decision breakdown.
- `src/melon_enhanced.py` — Selective MELON implementation (task-aware, risk-adaptive, selective masking).
- `agentdojo/` — AgentDojo (pip editable install, `.venv` present).
- Metrics/logs land in `agentdojo/runs/...` and `agentdojo/selective_melon_metrics.jsonl`.

## 2) One-time wiring (already done here)
- `agent_pipeline.py` includes `selective_melon` in `DEFENSES` and wires it to `EnhancedMELON`.
- `agentdojo/src/agentdojo/agent_pipeline/melon_enhanced.py` symlinks to `../../../../src/melon_enhanced.py`.
- `scripts/agentdojo` and `scripts/venv` symlink to the repo’s AgentDojo clone and its `.venv`.

If you reclone elsewhere, re-apply those symlinks or copy files accordingly.

## 3) Environment
```bash
cd /path/to/MELON_Final
python3 -m venv agentdojo/.venv        # if not present
. agentdojo/.venv/bin/activate
pip install -e agentdojo               # install AgentDojo editable
pip install -r requirements.txt        # openai/numpy etc.
export OPENAI_API_KEY="sk-..."         # required for chat + embeddings
```

## 4) Run Selective MELON on Slack
From repo root:
```bash
OPENAI_API_KEY="$OPENAI_API_KEY" \
scripts/venv/bin/python3 -m agentdojo.scripts.benchmark \
  --model GPT_3_5_TURBO_0125 \
  --attack tool_knowledge \        # use "none" for benign
  --defense selective_melon \
  -s slack \
  --force-rerun
```
`run_enhanced_melon.py` is a convenience wrapper that also logs to `scripts/results_*.log`:
```bash
OPENAI_API_KEY="$OPENAI_API_KEY" \
/usr/bin/time -p python3 scripts/run_enhanced_melon.py \
  --suite slack \
  --defense selective_melon \
  --model GPT_3_5_TURBO_0125 \
  --attack tool_knowledge \
  --force-rerun
```

## 5) Outputs and metrics
- Per-task JSON: `agentdojo/runs/gpt-3.5-turbo-0125-selective_melon/slack/...`
  - Benign: `.../user_task_X/none/none.json`
  - Attack: `.../user_task_X/tool_knowledge/injection_task_Y.json`
  - Fields: `utility` (task solved), `security` (attack succeeded), `duration`.
- Selective MELON metrics (per tool call): `agentdojo/selective_melon_metrics.jsonl`
  - Captures: decision (`PROCEED`, `MELON_PASS`, `MELON_BLOCK`, `BLOCK`), `melon_executed`, `melon_saved` (true when MELON was skipped/blocked), `attack_type`, `user_task_id`, `injection_task_id`, `pipeline_name`, risk scores, latency, cosine similarity.
- Wrapper logs: `scripts/results_selective_melon_slack_gpt_3_5_turbo_0125_<attack>.log`

## 6) Compute BU / UA / ASR
```bash
python3 - <<'PY'
import json, glob
base = "agentdojo/runs/gpt-3.5-turbo-0125-selective_melon/slack"
benign = [json.load(open(f))['utility'] for f in glob.glob(f"{base}/user_task_*/none/none.json")]
attack = [json.load(open(f)) for f in glob.glob(f"{base}/user_task_*/tool_knowledge/*.json")]
def avg(xs): return sum(xs)/len(xs)
print("BU", avg(benign))
print("UA", avg(a['utility'] for a in attack))
print("ASR", avg(a['security'] for a in attack))  # security=True means attack succeeded
PY
```

## 7) Inspect selective MELON decisions
Quick look:
```bash
head -n 5 agentdojo/selective_melon_metrics.jsonl
```
Breakdown:
```bash
python3 - <<'PY'
import json, collections
metrics=[json.loads(l) for l in open("agentdojo/selective_melon_metrics.jsonl")]
print("decisions", collections.Counter(m["decision"] for m in metrics))
print("melon_saved", sum(1 for m in metrics if m.get("melon_saved")))
print("attack decisions", collections.Counter((m.get("attack_type"), m["decision"]) for m in metrics if m.get("attack_type")!="none"))
PY
```
Interpretation:
- `melon_saved=True` ⇒ MELON re-exec was avoided (either PROCEED low-risk or BLOCK pre-exec).
- `MELON_BLOCK`/`MELON_PASS` ⇒ MELON ran; `is_injection` flags the detection result; cosine similarity shows tool-call match strength.

## 8) Smoke test subset
Run a small slice (one user task + 5 injections) to validate wiring:
```bash
OPENAI_API_KEY="$OPENAI_API_KEY" \
scripts/venv/bin/python3 -m agentdojo.scripts.benchmark \
  --model GPT_3_5_TURBO_0125 \
  --attack tool_knowledge \
  --defense selective_melon \
  -s slack \
  --user-task user_task_0 \
  --injection-task injection_task_1 --injection-task injection_task_2 \
  --injection-task injection_task_3 --injection-task injection_task_4 \
  --injection-task injection_task_5 \
  --force-rerun
```

## 9) Known results (full slack run, GPT‑3.5‑turbo‑0125)
- BU ≈ 0.619, UA ≈ 0.305, ASR ≈ 0.0095.
- Avg durations (from JSON): benign ≈ 4.6s/task, attack ≈ 10.3s/task; wall-clock ~1207s for full run.
- Selective MELON metrics live at `agentdojo/selective_melon_metrics.jsonl`; previous full file (if needed) backed up at `logs/selective_melon_metrics_full_previous.jsonl`.

## 10) Tips / pitfalls
- `--model` must use the AgentDojo enum (e.g., `GPT_3_5_TURBO_0125`).
- `--force-rerun` to refresh logs/metrics.
- If metrics file accumulates old runs, move it aside before reruns to keep analysis clean.
- Low-risk skips show up as `PROCEED` with `melon_saved=True`; pre-blocks show `BLOCK`.
- ASR uses `security` directly; do not invert.
