# Base Docker images for CameraLogBench Harbor evaluations (two tool tiers).
# Build context is prepared automatically by `python -m cameralogbench.harness.tasks images`.
#
# Both tiers include `/app/reference/camera_log_digest.md`, the camera manufacturers' white-paper digest.
#   restricted  Python 3 + NumPy / Pillow / OpenCV (the agent implements curve formulas from the digest itself).
#   open        adds scientific / color libraries (SciPy, scikit-image, Matplotlib, colour-science, OpenColorIO)
#               and the `logtool` CLI for decoding frames under candidate camera Log encodings.

FROM python:3.12-slim AS restricted
ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends bash ca-certificates curl git procps unzip xz-utils \
    && rm -rf /var/lib/apt/lists/*

RUN pip install numpy==2.5.5 pillow==13.0.0 opencv-python-headless==5.1.0.95

# Pre-install the supported coding agents so trials do not download installers at runtime.
ARG CLAUDE_CODE_VERSION=2.1.333
ARG CODEX_VERSION=0.172.0
ARG AGY_VERSION=1.5.20
ARG QWEN_CODE_VERSION=0.29.4
ARG KIMI_CODE_VERSION=2.9.0

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN curl -fsSL https://downloads.claude.ai/claude-code-releases/bootstrap.sh | bash -s -- ${CLAUDE_CODE_VERSION} \
    && echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc \
    && "$HOME/.local/bin/claude" --version

RUN curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.2/install.sh | bash \
    && export NVM_DIR="$HOME/.nvm" && . "$NVM_DIR/nvm.sh" \
    && nvm install 22 && nvm alias default 22 \
    && npm install -g @openai/codex@${CODEX_VERSION} \
    && ln -sf "$(which node)" /usr/local/bin/node && ln -sf "$(which codex)" /usr/local/bin/codex \
    && codex --version

RUN case "$(uname -m)" in x86_64) arch=x64 ;; aarch64|arm64) arch=arm64 ;; *) echo "unsupported architecture" >&2; exit 1 ;; esac \
    && tmp="$(mktemp -d)" \
    && curl -fsSL "https://github.com/google-antigravity/antigravity-cli/releases/download/${AGY_VERSION}/agy_cli_linux_${arch}.tar.gz" -o "$tmp/agy.tar.gz" \
    && tar -xzf "$tmp/agy.tar.gz" -C "$tmp" antigravity \
    && install -D -m 755 "$tmp/antigravity" "$HOME/.local/bin/agy" \
    && rm -rf "$tmp" \
    && "$HOME/.local/bin/agy" --version

RUN export NVM_DIR="$HOME/.nvm" && . "$NVM_DIR/nvm.sh" \
    && npm install -g @qwen-code/qwen-code@${QWEN_CODE_VERSION} \
    && mkdir -p "$HOME/.local" \
    && npm install --global --prefix "$HOME/.local" @moonshot-ai/kimi-code@${KIMI_CODE_VERSION} \
    && qwen --version && "$HOME/.local/bin/kimi" --version

WORKDIR /app
COPY reference/ /app/reference/

FROM restricted AS open
RUN pip install scipy==1.18.1 scikit-image==0.26.0 matplotlib==3.11.2 colour-science==0.4.7 opencolorio==2.6.0 \
    ImageIO==2.38.2 contourpy==1.4.0 cycler==0.12.1 fonttools==4.69.1 kiwisolver==1.5.1 lazy-loader==0.6 \
    networkx==3.7 packaging==26.4 pyparsing==3.3.3 python-dateutil==4.0.0 tifffile==2026.11.26 tzdata==2026.6

COPY toolkit/ /opt/logtool/
COPY TOOLS.md /app/TOOLS.md
RUN chmod +x /opt/logtool/logtool.py \
    && ln -s /opt/logtool/logtool.py /usr/local/bin/logtool \
    && logtool list > /dev/null \
    && python -c "import colour, PyOpenColorIO"
