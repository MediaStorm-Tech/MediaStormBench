# Curated Agent Trajectories (CameraLogBench)

This folder contains **17 curated CameraLogBench items (143 open-tier agent runs)** across 9 models and 5 native coding/agent harnesses (Claude Code, Codex, Antigravity, Qwen Code, Kimi Code).

- **Sanitization**: Embedded base64 image blobs and internal container session paths have been stripped (reducing size from 72.21 MB to 11.89 MB). Model reasoning (chain-of-thought), tool calls, Python scripts, truncated tool outputs, and final answers are preserved.
- **Structure**: `index.json` lists all curated items and run summaries; each run is stored at `<clip_id>/<model_id>.json`.
- **Interactive viewer**: Browse side-by-side comparisons on the MediaStormBench website (`trajectories.html`).
