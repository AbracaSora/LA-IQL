"""从 Hugging Face 官方端点下载冻结的 EduChat 1.8B checkpoint。"""

import os

os.environ["HF_ENDPOINT"] = "https://huggingface.co"

from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="ecnu-icalk/educhat-sft-002-1.8b-qwen1.5",
    allow_patterns=["*.json", "*.model", "*.safetensors", "*.py", "tokenizer*", "*.jinja"],
)
