"""LLM 模型：Rationale 切片双头（LM + policy）与 legacy actor-critic 多头。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_outputs import ModelOutput

POLICY_DIM = 31
ACTION_DIM = POLICY_DIM

DEFAULT_MODEL = "sshleifer/tiny-gpt2"


@dataclass
class ActorCriticOutput(ModelOutput):
    action_logits: torch.FloatTensor | None = None
    explanation: torch.FloatTensor | None = None
    gate: torch.FloatTensor | None = None
    reconstructed_action_logits: torch.FloatTensor | None = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    attentions: tuple[torch.FloatTensor, ...] | None = None


def get_backbone_hidden_size(config: Any) -> int:
    """从 backbone config 解析 hidden size（兼容 Qwen3.5 等复合 config）。"""
    if hasattr(config, "get_text_config"):
        config = config.get_text_config()
    if hasattr(config, "hidden_size"):
        return config.hidden_size
    text_config = getattr(config, "text_config", None)
    if text_config is not None and hasattr(text_config, "hidden_size"):
        return text_config.hidden_size
    raise AttributeError(
        f"无法在 {type(config).__name__} 上解析 hidden_size，"
        "请确认模型 config 包含 hidden_size 或 text_config.hidden_size。"
    )


def pool_last_token(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    """取每个序列最后一个非 padding token 的 hidden state（兼容左/右 padding）。"""
    if attention_mask is None:
        return hidden_states[:, -1, :]

    # flip 后找第一个 1，即原始序列最后一个有效 token 的位置
    last_one = attention_mask.long().flip(dims=[1]).argmax(dim=1)
    seq_lengths = attention_mask.size(1) - 1 - last_one
    batch_idx = torch.arange(hidden_states.size(0), device=hidden_states.device)
    return hidden_states[batch_idx, seq_lengths]


def get_causal_lm_encoder(causal_lm: nn.Module) -> nn.Module:
    """从 CausalLM 取出不含 lm_head 的编码器（兼容 GPT-2 / Qwen 等）。"""
    if hasattr(causal_lm, "model") and getattr(causal_lm, "model") is not causal_lm:
        return causal_lm.model
    if hasattr(causal_lm, "transformer"):
        return causal_lm.transformer
    base_model = getattr(causal_lm, "base_model", None)
    if base_model is not None and base_model is not causal_lm:
        return base_model
    raise AttributeError(
        f"无法在 {type(causal_lm).__name__} 上定位编码器，"
        "请确认模型为 AutoModelForCausalLM 实例。"
    )


def get_lm_head_dtype(causal_lm: nn.Module) -> torch.dtype:
    """解析预训练 lm_head 的权重 dtype（含 tied embedding 情形）。"""
    lm_head = causal_lm.lm_head
    # PEFT TrainableTokensWrapper 的 .weight 会临时 materialize 完整词表矩阵；
    # 只取 dtype 时直接访问冻结 base_layer，避免额外复制数亿参数。
    token_adapter = getattr(lm_head, "token_adapter", None)
    if token_adapter is not None and hasattr(token_adapter, "base_layer"):
        return token_adapter.base_layer.weight.dtype
    if hasattr(lm_head, "weight"):
        return lm_head.weight.dtype
    if hasattr(causal_lm, "get_input_embeddings"):
        return causal_lm.get_input_embeddings().weight.dtype
    raise AttributeError(f"无法在 {type(causal_lm).__name__} 上解析 lm_head dtype。")


def get_penultimate_hidden(outputs: Any) -> torch.Tensor:
    """取 backbone 倒数第二层 hidden state（无则回退 last_hidden_state）。"""
    hidden_states = getattr(outputs, "hidden_states", None)
    if hidden_states is not None and len(hidden_states) >= 2:
        return hidden_states[-2]
    return outputs.last_hidden_state


def pool_rationale_tokens(
    hidden_states: torch.Tensor,
    rationale_mask: torch.Tensor,
) -> torch.Tensor:
    """对 <Rationale> 区域内的 token hidden state 做均值池化（备用，policy 默认用交叉注意力池化）。"""
    mask = rationale_mask.unsqueeze(-1).to(dtype=hidden_states.dtype)
    summed = (hidden_states * mask).sum(dim=1)
    counts = rationale_mask.sum(dim=1, keepdim=True).clamp(min=1).to(dtype=hidden_states.dtype)
    return summed / counts


def _default_num_heads(hidden_size: int, preferred: int = 8) -> int:
    """选取能整除 hidden_size 的注意力头数。"""
    for num_heads in (preferred, 4, 2, 1):
        if hidden_size % num_heads == 0:
            return num_heads
    return 1


class RationaleAttentionPooler(nn.Module):
    """
    HybridVLA 风格的交叉注意力池化器。
    使用可学习 Query 从 <Rationale> 区域检索关键 token 特征，供 policy head 使用。
    """

    def __init__(self, hidden_size: int, num_heads: int | None = None):
        super().__init__()
        if num_heads is None:
            num_heads = _default_num_heads(hidden_size)
        self.query = nn.Parameter(torch.randn(1, 1, hidden_size))
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            batch_first=True,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        rationale_mask: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pool_dtype = self.query.dtype
        batch_size = hidden_states.size(0)
        q = self.query.expand(batch_size, -1, -1)
        hidden_states = hidden_states.to(dtype=pool_dtype)

        if rationale_mask is not None:
            has_rationale = rationale_mask.any(dim=1, keepdim=True)
            # 无 <Rationale> 区域时若 mask 掉全部 key，MHA 会输出 NaN
            key_padding_mask = torch.where(
                has_rationale,
                ~rationale_mask.bool(),
                torch.zeros_like(rationale_mask, dtype=torch.bool),
            )
        else:
            key_padding_mask = None

        attn_out, _ = self.attention(
            query=q,
            key=hidden_states,
            value=hidden_states,
            key_padding_mask=key_padding_mask,
        )
        pooled = attn_out.squeeze(1)

        if rationale_mask is not None:
            empty = ~rationale_mask.any(dim=1)
            if empty.any():
                fallback = pool_last_token(hidden_states, attention_mask).to(dtype=pool_dtype)
                pooled = torch.where(empty.unsqueeze(-1), fallback, pooled)

        return pooled


@dataclass
class RationaleDualHeadOutput(ModelOutput):
    """Rationale 切片双头输出：LM logits (L1) + policy logits (L2)。"""

    logits: torch.FloatTensor | None = None
    policy_logits: torch.FloatTensor | None = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    attentions: tuple[torch.FloatTensor, ...] | None = None


class RationaleDualHeadLLM(nn.Module):
    """
    CausalLM 编码器 → 最后一层 hidden → lm_head（L1，先 rationale、后 action）；
    倒数第二层 hidden → 仅 <Rationale> 区域交叉注意力池化 → policy head (L2)。
    """

    def __init__(
        self,
        causal_lm: nn.Module,
        hidden_size: int,
        *,
        policy_dim: int = POLICY_DIM,
        pooler_num_heads: int | None = None,
    ) -> None:
        super().__init__()
        self.causal_lm = causal_lm
        self.encoder = get_causal_lm_encoder(causal_lm)
        self.rationale_pooler = RationaleAttentionPooler(
            hidden_size,
            num_heads=pooler_num_heads,
        )
        self.policy_head = nn.Linear(hidden_size, policy_dim)
        self._backbone_frozen = False

    @property
    def backbone(self) -> nn.Module:
        """与 freeze / 推理代码兼容：指向 CausalLM 编码器。"""
        return self.encoder

    @property
    def lm_head(self) -> nn.Module:
        """预训练 CausalLM 自带的语言生成头。"""
        return self.causal_lm.lm_head

    def train(self, mode: bool = True) -> RationaleDualHeadLLM:
        super().train(mode)
        if self._backbone_frozen:
            self.encoder.eval()
        return self

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        rationale_mask: torch.Tensor | None = None,
        compute_lm_logits: bool = True,
        **kwargs: Any,
    ) -> RationaleDualHeadOutput:
        backbone_kwargs = dict(kwargs)
        backbone_kwargs["output_hidden_states"] = True
        head_dtype = get_lm_head_dtype(self.causal_lm)

        if self._backbone_frozen:
            with torch.no_grad():
                outputs = self.encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    **backbone_kwargs,
                )
            last_hidden = outputs.last_hidden_state.detach().to(dtype=head_dtype)
            penultimate_hidden = get_penultimate_hidden(outputs).detach().to(dtype=head_dtype)
        else:
            outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **backbone_kwargs,
            )
            last_hidden = outputs.last_hidden_state.to(dtype=head_dtype)
            penultimate_hidden = get_penultimate_hidden(outputs).to(dtype=head_dtype)

        # L1：<Rationale> 与后续 <Action> 区域均用完整 hidden 计算 logits（loss 由 labels 掩码）
        lm_logits = self.causal_lm.lm_head(last_hidden) if compute_lm_logits else None

        # L2：仅 <Rationale> 区域参与 policy 池化，后续 <Action> 区域不参与
        policy_input = self.rationale_pooler(
            penultimate_hidden,
            rationale_mask=rationale_mask,
            attention_mask=attention_mask,
        )

        policy_logits = self.policy_head(
            policy_input.to(dtype=self.policy_head.weight.dtype)
        )

        return RationaleDualHeadOutput(
            logits=lm_logits,
            policy_logits=policy_logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


def load_rationale_dual_head(
    model_name_or_path: str = DEFAULT_MODEL,
    *,
    policy_dim: int = POLICY_DIM,
    special_tokens: list[str] | None = None,
    device: str | torch.device | None = None,
    torch_dtype: torch.dtype | None = None,
    trust_remote_code: bool = False,
    **kwargs: Any,
) -> tuple[RationaleDualHeadLLM, Any]:
    """加载预训练 LLM，挂载 Rationale 切片双头（LM + policy）。"""
    tokenizer_kwargs: dict[str, Any] = {}
    model_kwargs: dict[str, Any] = dict(kwargs)

    if trust_remote_code:
        tokenizer_kwargs["trust_remote_code"] = True
        model_kwargs["trust_remote_code"] = True

    if torch_dtype is not None:
        model_kwargs["torch_dtype"] = torch_dtype

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, **tokenizer_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if special_tokens:
        tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})

    causal_lm = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
    if special_tokens:
        causal_lm.resize_token_embeddings(len(tokenizer))

    model = RationaleDualHeadLLM(
        causal_lm,
        get_backbone_hidden_size(causal_lm.config),
        policy_dim=policy_dim,
    )

    if device is not None:
        model = model.to(device)

    return model, tokenizer


def freeze_rationale_backbone(model: RationaleDualHeadLLM) -> None:
    """冻结 CausalLM 编码器；lm_head 与 policy 相关模块仍可训练。"""
    for param in model.encoder.parameters():
        param.requires_grad = False
    model._backbone_frozen = True
    model.encoder.eval()


def save_rationale_checkpoint(
    model: RationaleDualHeadLLM,
    tokenizer: Any,
    output_dir: str | Path,
    *,
    base_model: str,
) -> None:
    """保存 RationaleDualHeadLLM 权重、tokenizer 与元信息。"""
    ckpt_dir = Path(output_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / "rationale_dual_head.pt")
    tokenizer.save_pretrained(ckpt_dir)
    model.causal_lm.config.save_pretrained(ckpt_dir)
    meta = {"base_model": base_model, "policy_dim": model.policy_head.out_features}
    (ckpt_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def load_rationale_checkpoint(
    checkpoint_dir: str | Path,
    *,
    device: str | torch.device | None = None,
    trust_remote_code: bool = False,
    local_files_only: bool = False,
) -> tuple[RationaleDualHeadLLM, Any]:
    """从 save_rationale_checkpoint 目录恢复模型。"""
    ckpt_dir = Path(checkpoint_dir)
    meta_path = ckpt_dir / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"缺少 meta.json: {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    load_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
    if local_files_only:
        load_kwargs["local_files_only"] = True

    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, **load_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    causal_lm = AutoModelForCausalLM.from_pretrained(meta["base_model"], **load_kwargs)
    if causal_lm.get_input_embeddings().num_embeddings != len(tokenizer):
        causal_lm.resize_token_embeddings(len(tokenizer))

    model = RationaleDualHeadLLM(
        causal_lm,
        get_backbone_hidden_size(causal_lm.config),
        policy_dim=int(meta.get("policy_dim", POLICY_DIM)),
    )

    state_path = ckpt_dir / "rationale_dual_head.pt"
    state_dict = torch.load(state_path, map_location=device or "cpu", weights_only=True)
    # Some HF models pad embedding rows beyond len(tokenizer). Reconstruct the
    # exact saved vocabulary shape before loading instead of relying only on
    # tokenizer length, otherwise valid checkpoints fail with a size mismatch.
    saved_embedding = state_dict.get("causal_lm.model.embed_tokens.weight")
    if saved_embedding is None:
        saved_embedding = state_dict.get("causal_lm.transformer.wte.weight")
    if saved_embedding is not None:
        saved_vocab_size = int(saved_embedding.shape[0])
        current_vocab_size = causal_lm.get_input_embeddings().num_embeddings
        if current_vocab_size != saved_vocab_size:
            causal_lm.resize_token_embeddings(saved_vocab_size)
    model.load_state_dict(state_dict)
    if device is not None:
        model = model.to(device)
    model.eval()
    return model, tokenizer


class ActionReconstructor(nn.Module):
    """MLP 重构器：concat(hidden_state, explanation) → 31 维动作 logits。"""

    def __init__(
        self,
        hidden_size: int,
        *,
        action_dim: int = ACTION_DIM,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_dim),
        )

    def forward(
        self,
        hidden_state: torch.Tensor,
        explanation: torch.Tensor,
    ) -> torch.Tensor:
        return self.net(torch.cat([hidden_state, explanation], dim=-1))


class ActorCriticLLM(nn.Module):
    """LLM backbone + action 分类头 / explanation 头 / 动作重构器。"""

    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int,
        *,
        action_dim: int = ACTION_DIM,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.action_head = nn.Linear(2 * hidden_size, action_dim)
        self.explanation_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.reconstructor = ActionReconstructor(hidden_size, action_dim=action_dim)
        self.gate = nn.Sequential(
            nn.Linear(2 * hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.Sigmoid(),
        )
        self._backbone_frozen = False

    def train(self, mode: bool = True) -> ActorCriticLLM:
        super().train(mode)
        if self._backbone_frozen:
            self.backbone.eval()
        return self

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> ActorCriticOutput:
        if self._backbone_frozen:
            with torch.no_grad():
                outputs = self.backbone(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    **kwargs,
                )
            pooled = pool_last_token(outputs.last_hidden_state, attention_mask)
            pooled = pooled.detach().to(dtype=self.action_head.weight.dtype)
        else:
            outputs = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **kwargs,
            )
            pooled = pool_last_token(outputs.last_hidden_state, attention_mask)
            pooled = pooled.to(dtype=self.action_head.weight.dtype)
        # Explanation
        explanation = self.explanation_head(pooled)

        # Gating
        gate_input = torch.cat([pooled, explanation], dim=-1)
        gate = self.gate(gate_input)

        # Fusion state
        fused_state = torch.cat([pooled, gate * explanation], dim=-1)

        # Action
        action_logits = self.action_head(fused_state)

        # Reconstruction
        reconstructed_action_logits = self.reconstructor(pooled, explanation)

        return ActorCriticOutput(
            action_logits=action_logits,
            explanation=explanation,
            gate=gate,
            reconstructed_action_logits=reconstructed_action_logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


def load_actor_critic(
    model_name_or_path: str = DEFAULT_MODEL,
    *,
    action_dim: int = ACTION_DIM,
    device: str | torch.device | None = None,
    torch_dtype: torch.dtype | None = None,
    trust_remote_code: bool = False,
    **kwargs: Any,
) -> tuple[ActorCriticLLM, Any]:
    """
    加载 Hugging Face 预训练 LLM，丢弃原 LM 头，挂载 action / explanation 双头。

    Returns:
        (model, tokenizer)
    """
    tokenizer_kwargs: dict[str, Any] = {}
    model_kwargs: dict[str, Any] = dict(kwargs)

    if trust_remote_code:
        tokenizer_kwargs["trust_remote_code"] = True
        model_kwargs["trust_remote_code"] = True

    if torch_dtype is not None:
        model_kwargs["torch_dtype"] = torch_dtype

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, **tokenizer_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    backbone = AutoModel.from_pretrained(model_name_or_path, **model_kwargs)
    model = ActorCriticLLM(
        backbone,
        get_backbone_hidden_size(backbone.config),
        action_dim=action_dim,
    )

    if device is not None:
        model = model.to(device)

    return model, tokenizer


def freeze_backbone(model: ActorCriticLLM) -> None:
    """冻结 backbone 权重；前向不建图，训练时 backbone 保持 eval（关闭 dropout）。"""
    for param in model.backbone.parameters():
        param.requires_grad = False
    model._backbone_frozen = True
    model.backbone.eval()
