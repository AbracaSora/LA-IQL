#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
DEVICE="${DEVICE:-cuda}"
START_STAGE="${START_STAGE:-1}"
END_STAGE="${END_STAGE:-3}"
# 可通过环境变量覆盖；PyTorch CUDA wheel 仍由 pyproject.toml 的 cu128 源提供。
export UV_INDEX_URL="${UV_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
LOG_DIR="$ROOT_DIR/artifacts/main_method_results/logs"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "未找到 Python 环境：$PYTHON_BIN" >&2
  echo "请先运行：uv venv --python 3.12 .venv && uv sync" >&2
  exit 1
fi

if [[ ! -d "$ROOT_DIR/artifacts/g1_formal/splits/train/data" ]]; then
  echo "缺少训练数据：artifacts/g1_formal/splits/train/data" >&2
  exit 1
fi

if [[ "$START_STAGE" -lt 1 || "$END_STAGE" -gt 3 || "$START_STAGE" -gt "$END_STAGE" ]]; then
  echo "阶段范围必须满足 1 <= START_STAGE <= END_STAGE <= 3" >&2
  exit 1
fi

mkdir -p "$LOG_DIR"
echo "LA-IQL 主方法实验：stage ${START_STAGE}-${END_STAGE}, device=${DEVICE}"
echo "uv 镜像：${UV_INDEX_URL}"
echo "Hugging Face 镜像：${HF_ENDPOINT}"

for ((stage=START_STAGE; stage<=END_STAGE; stage++)); do
  log_file="$LOG_DIR/stage${stage}.log"
  echo "开始 Stage ${stage}，日志：${log_file}"
  "$PYTHON_BIN" -m scripts.run_minimal_main_experiment \
    --stage "$stage" \
    --device "$DEVICE" \
    2>&1 | tee "$log_file"
done

echo "主方法 Stage ${START_STAGE}-${END_STAGE} 已完成。"
