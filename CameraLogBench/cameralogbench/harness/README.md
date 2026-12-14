# Harbor Agent Harness Evaluation

This module runs multimodal coding agents on **CameraLogBench** inside isolated Docker containers managed by [Harbor](https://github.com/laude-institute/harbor).

## What each container provides

Every task gives the agent lossless 8-bit WebP frames (`/app/frame*.webp`) with all metadata stripped and `/app/reference/camera_log_digest.md` (the vendor white-paper digest). Two tool tiers are supported:

- **`restricted`**: Python 3 + NumPy, Pillow, and OpenCV. The agent measures pixel code values directly and implements vendor curve equations from the digest itself.
- **`open`** (standard leaderboard tier): adds SciPy, scikit-image, Matplotlib, `colour-science`, OpenColorIO, and the `logtool` CLI (`logtool list`, `logtool decode`, `logtool decode-all`, `logtool patch`).

During the agent phase, Harbor enforces `network_mode = "allowlist"` so the container can reach only its own model API endpoint. Grading runs afterwards in a separate `no-network` verifier container (`assets/grade.py`).

## Quick start

```bash
# 1. Install Harbor and ensure Docker is running
pip install harbor

# 2. Build the base Docker images once (restricted and open)
python -m cameralogbench.harness.tasks images

# 3. Generate Harbor tasks from the downloaded Hugging Face dataset
python -m cameralogbench.harness.tasks make \
    --data-root data/CameraLogBench --subset real_chart --out runs/harness/charts --tiers open

# 4. Self-check every task with Harbor's oracle agent (must score 1.00)
python -m cameralogbench.harness.run --work-dir runs/harness/charts --oracle

# 5. Evaluate a model with its native harness
export OPENAI_API_KEY=...
python -m cameralogbench.harness.run \
    --work-dir runs/harness/charts --harness codex --model openai/gpt-6.3-astra --tier open -n 4

# 6. Collect results, audit trajectories, and print the summary table
python -m cameralogbench.harness.collect --work-dir runs/harness/charts
```

## Supported harnesses

| `--harness` | Harbor agent | Default model | Required env vars |
|---|---|---|---|
| `claude-code` | `claude-code` | `anthropic/claude-opus-5-5` | `ANTHROPIC_API_KEY` |
| `codex` | `codex` | `openai/gpt-6.3-astra` | `OPENAI_API_KEY` |
| `antigravity-cli` | `antigravity-cli` | `gemini/gemini-4-carbon` | `GEMINI_API_KEY` |
| `qwen-code` | `qwen-coder` | `openai/qwen4-max` | `QWEN_API_KEY`, `QWEN_BASE_URL` |
| `kimi-code` | `kimi-code` | `openai/kimi-k3.1-pro` | `KIMI_API_KEY`, `KIMI_BASE_URL` |

For `real` footage (407 clips = 330 Log clips + 77 graded negatives), pass `--subset real` to `tasks make`.
