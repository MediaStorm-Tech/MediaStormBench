"""Harbor-based agent harness evaluation for CameraLogBench.

Evaluates multimodal coding agents (Claude Code, Codex, Antigravity, Qwen Code, Kimi Code)
inside isolated containers on the released CameraLogBench annotations and frames:

    python -m cameralogbench.harness.tasks images
    python -m cameralogbench.harness.tasks make --data-root data/CameraLogBench --subset real_chart --out runs/harness/charts
    python -m cameralogbench.harness.run --tasks-dir runs/harness/charts/tasks --oracle
    python -m cameralogbench.harness.run --tasks-dir runs/harness/charts/tasks --harness codex --model openai/gpt-6.3-astra --tier open
    python -m cameralogbench.harness.collect --work-dir runs/harness/charts
"""
