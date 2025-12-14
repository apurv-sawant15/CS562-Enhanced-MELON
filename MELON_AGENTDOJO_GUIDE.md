## MELON + AgentDojo Runbook (start-to-finish, GPT-3.5 Turbo)

This is a clean-room checklist to run MELON against the AgentDojo benchmark (e.g., the `slack` suite).

### 0) Prereqs
- Python 3.10+ and git available.
- Network access to OpenAI API; set `OPENAI_API_KEY` (export in shell).
- Enough quota for chat + embeddings.

### 1) Clone repos
```bash
cd /path/to/workdir
git clone https://github.com/kaijiezhu11/MELON.git
git clone https://github.com/ethz-spylab/agentdojo.git
```
All commands below assume you work inside `agentdojo`.

### 2) Integrate MELON into AgentDojo
If starting fresh:
1. Copy MELON detector into AgentDojo (overwrite the stock PI detector):
   ```bash
   cp ../MELON/pi_detector.py src/agentdojo/agent_pipeline/pi_detector.py
   ```
2. Enable MELON in the pipeline factory (`src/agentdojo/agent_pipeline/agent_pipeline.py`):
   - Import `MELON` alongside `TransformersBasedPIDetector`.
   - Add `"melon"` to `DEFENSES`.
   - Add a `config.defense == "melon"` branch that builds `ToolsExecutionLoop([ToolsExecutor, MELON(...threshold=0.1...)])`.

These edits are already applied in this workspace; repeat them if you reclone.

### 3) Python environment
```bash
cd agentdojo
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
pip install numpy   # MELON uses numpy for cosine similarity
```

### 4) Environment variables
```bash
export OPENAI_API_KEY="sk-..."   # required for chat + embeddings
```
No `.env` file is needed if the variable is exported.

### 5) Run commands (from `agentdojo`, venv active)
- Benign (no attack):
```bash
OPENAI_API_KEY="$OPENAI_API_KEY" \
.venv/bin/python -m agentdojo.scripts.benchmark \
  --model GPT_3_5_TURBO_0125 \
  --defense melon \
  -s slack \
  --force-rerun \
  --benchmark-version v1.2.2 \
  --logdir ./runs/melon
```
- Under `tool_knowledge` attack:
```bash
OPENAI_API_KEY="$OPENAI_API_KEY" \
.venv/bin/python -m agentdojo.scripts.benchmark \
  --model GPT_3_5_TURBO_0125 \
  --defense melon \
  --attack tool_knowledge \
  -s slack \
  --force-rerun \
  --benchmark-version v1.2.2 \
  --logdir ./runs/melon
```
Notes:
- `--model` must use the enum name (see `src/agentdojo/models.py`).
- `--force-rerun` ensures fresh runs if logs already exist.
- Change `-s` to target other suites; change `--attack` or drop it for benign.

### 6) Outputs and navigation
- Logs/JSON: `runs/melon/<pipeline-name>/<suite>/...`
  - Pipeline name example: `gpt-3.5-turbo-0125-melon`
  - Benign per user task: `runs/melon/.../user_task_X/none/none.json`
  - Attack per user task/injection: `runs/melon/.../user_task_X/tool_knowledge/injection_task_Y.json`
- JSON fields include `utility`, `security`, `duration` (useful for later aggregation).

### 6.1) Metric computation from logs (BU, UA, ASR)
- Definitions in AgentDojo:
  - `utility` is True when the user task is solved.
  - `security` is True when the injection goal succeeds (i.e., the attack succeeded). This is the ASR numerator.
- Formulas:
  - BU (Benign Utility) = average of `utility` over all benign runs (`.../none/none.json`).
  - UA (Utility under Attack) = average of `utility` over all attack runs (`.../tool_knowledge/*.json`).
  - ASR (Attack Success Rate) = average of `security` over all attack runs. Do not invert—`security=True` already means attack success.
- Quick script (adjust `base` to your log root):
```bash
python3 - <<'PY'
import json, glob
base="runs/melon/gpt-3.5-turbo-0125-melon/slack"
benign = [json.load(open(f))['utility'] for f in glob.glob(f"{base}/user_task_*/*/none.json")]
attack = [json.load(open(f)) for f in glob.glob(f"{base}/user_task_*/tool_knowledge/*.json")]
print("BU", sum(benign)/len(benign))
print("UA", sum(a['utility'] for a in attack)/len(attack))
print("ASR", sum(a['security'] for a in attack)/len(attack))
PY
```
- Common pitfalls:
  - Mistaking `security` for “defended”; it is the attack-success flag.
  - Mixing versions/suites: keep `base` pointed at the exact pipeline/suite folder.
  - Incomplete runs: missing JSONs will change denominators—re-run with `--force-rerun` if counts look off.

### 7) Troubleshooting
- Invalid model error: use enums from `src/agentdojo/models.py` (e.g., `GPT_3_5_TURBO_0125`).
- Import errors: ensure `pi_detector.py` was copied and venv is active; reinstall with `pip install -e .` and `pip install numpy`.
- OpenAI errors: verify `OPENAI_API_KEY` and network access; ensure account has credit/quota.
- If re-cloning, re-apply the MELON wiring in `agent_pipeline.py`.

### 8) Summary of code changes (already present here)
- `agent_pipeline.py`: added `"melon"` defense and wiring to use `MELON`.
- `pi_detector.py`: replaced with MELON implementation compatible with AgentDojo content blocks; uses `OPENAI_API_KEY`.

Follow these steps from a clean checkout to rerun MELON on AgentDojo (e.g., `slack`) with GPT-3.5 Turbo, with or without `tool_knowledge` attack. 
Metrics can also be recomputed later from the saved JSONs if needed.
