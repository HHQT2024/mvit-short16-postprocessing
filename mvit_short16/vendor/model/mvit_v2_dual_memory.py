"""MViTv2-S with explicit, non-recurrent short/long visual memories.

The neural network deliberately does not own streaming state.  Callers encode
the current clip, ask an external controller to pack detached history, read the
packed memory, and only then classify the fused CLS token.  This separation is
important for activation-checkpointing safety and for reproducible rollout
rebuilds.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.registry import register_model

from model.mvit_v2 import MViTv2SPhaseClassifier


MEMORY_MODES = {"none", "short16", "dual16"}
LONG_LAYOUTS = {"temporal4", "spatial4"}
FUSION_GATES = {"static", "conditional"}


def _logit(probability: float) -> float:
    probability = float(probability)
    return math.log(probability / (1.0 - probability))


class MViTMemoryPooler(nn.Module):
    """Parameter-free v0.10 memory token pooling."""

    embed_dim = 768

    def short(self, visual: torch.Tensor, thw: tuple[int, int, int]) -> torch.Tensor:
        if visual.ndim != 3:
            raise ValueError(f"visual must be [B,N,D], got {tuple(visual.shape)}")
        batch, token_count, dim = visual.shape
        temporal, height, width = (int(value) for value in thw)
        if token_count != temporal * height * width:
            raise ValueError(
                "visual token count does not match thw: "
                f"{token_count} vs {temporal}x{height}x{width}"
            )
        if dim != self.embed_dim:
            raise ValueError(f"expected visual dim {self.embed_dim}, got {dim}")
        grid = visual.reshape(batch, temporal, height, width, dim)
        grid = grid.permute(0, 4, 1, 2, 3)
        pooled = F.adaptive_avg_pool3d(grid, output_size=(4, 2, 2))
        return pooled.permute(0, 2, 3, 4, 1).reshape(batch, 16, dim)

    def long(self, short: torch.Tensor, layout: str = "temporal4") -> torch.Tensor:
        if short.ndim != 3 or short.shape[1:] != (16, self.embed_dim):
            raise ValueError(
                f"short must be [B,16,{self.embed_dim}], got {tuple(short.shape)}"
            )
        layout = str(layout)
        if layout not in LONG_LAYOUTS:
            raise ValueError(f"unknown long memory layout {layout!r}")
        grid = short.reshape(short.shape[0], 4, 2, 2, short.shape[-1])
        if layout == "temporal4":
            return grid.mean(dim=(2, 3))
        return grid.mean(dim=1).reshape(short.shape[0], 4, short.shape[-1])


class ConditionalMemoryGate(nn.Module):
    """Small per-bank gate initialized to the static alpha=0.1 behavior."""

    def __init__(self, embed_dim: int = 768, hidden_dim: int = 64) -> None:
        super().__init__()
        self.norm_cls = nn.LayerNorm(embed_dim, eps=1e-6)
        self.norm_delta = nn.LayerNorm(embed_dim, eps=1e-6)
        self.fc1 = nn.Linear(2 * embed_dim + 3, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.constant_(self.fc2.bias, _logit(0.1))

    def forward(
        self,
        current_cls: torch.Tensor,
        delta: torch.Tensor,
        statistics: torch.Tensor,
    ) -> torch.Tensor:
        if statistics.ndim != 2 or statistics.shape[-1] != 3:
            raise ValueError(
                f"gate statistics must be [B,3], got {tuple(statistics.shape)}"
            )
        features = torch.cat(
            (
                self.norm_cls(current_cls.squeeze(1)),
                self.norm_delta(delta.squeeze(1)),
                statistics.to(dtype=current_cls.dtype),
            ),
            dim=-1,
        )
        return torch.sigmoid(self.fc2(F.gelu(self.fc1(features)))).unsqueeze(1)


class DualMemoryReader(nn.Module):
    """Independent short/long cross-attention readers from the current CLS."""

    def __init__(
        self,
        memory_mode: str = "dual16",
        long_layout: str = "temporal4",
        fusion_gate: str = "static",
        embed_dim: int = 768,
    ) -> None:
        super().__init__()
        if memory_mode not in MEMORY_MODES:
            raise ValueError(f"unknown memory_mode {memory_mode!r}")
        if long_layout not in LONG_LAYOUTS:
            raise ValueError(f"unknown long_layout {long_layout!r}")
        if fusion_gate not in FUSION_GATES:
            raise ValueError(f"unknown fusion_gate {fusion_gate!r}")
        self.memory_mode = str(memory_mode)
        self.long_layout = str(long_layout)
        self.fusion_gate = str(fusion_gate)
        self.embed_dim = int(embed_dim)

        self.norm_q = nn.LayerNorm(embed_dim, eps=1e-6)
        self.norm_s = nn.LayerNorm(embed_dim, eps=1e-6)
        self.norm_l = nn.LayerNorm(embed_dim, eps=1e-6)
        self.attn_s = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=8,
            dropout=0.0,
            batch_first=True,
        )
        self.attn_l = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=8,
            dropout=0.0,
            batch_first=True,
        )
        self.position_time = nn.Parameter(torch.empty(4, embed_dim))
        self.position_row = nn.Parameter(torch.empty(2, embed_dim))
        self.position_col = nn.Parameter(torch.empty(2, embed_dim))
        nn.init.normal_(self.position_time, std=0.02)
        nn.init.normal_(self.position_row, std=0.02)
        nn.init.normal_(self.position_col, std=0.02)
        self.age_encoder = nn.Sequential(
            nn.Linear(1, 64),
            nn.GELU(),
            nn.Linear(64, embed_dim, bias=False),
        )

        if self.fusion_gate == "static":
            initial = _logit(0.1)
            self.g_s = nn.Parameter(torch.tensor(initial, dtype=torch.float32))
            self.g_l = nn.Parameter(torch.tensor(initial, dtype=torch.float32))
            self.gate_s = None
            self.gate_l = None
        else:
            self.register_parameter("g_s", None)
            self.register_parameter("g_l", None)
            self.gate_s = ConditionalMemoryGate(embed_dim)
            self.gate_l = ConditionalMemoryGate(embed_dim)

        self.last_diagnostics: dict[str, torch.Tensor] = {}

    def _short_position(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        values = []
        for time_bin in range(4):
            for row_bin in range(2):
                for col_bin in range(2):
                    values.append(
                        self.position_time[time_bin]
                        + self.position_row[row_bin]
                        + self.position_col[col_bin]
                    )
        return torch.stack(values).to(device=device, dtype=dtype)

    def _long_position(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.long_layout == "temporal4":
            return self.position_time.to(device=device, dtype=dtype)
        values = []
        for row_bin in range(2):
            for col_bin in range(2):
                values.append(self.position_row[row_bin] + self.position_col[col_bin])
        return torch.stack(values).to(device=device, dtype=dtype)

    @staticmethod
    def _attend_valid_rows(
        attention: nn.MultiheadAttention,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        row_indices = valid.any(dim=1).nonzero(as_tuple=False).flatten()
        if row_indices.numel() == 0:
            return query.new_zeros(query.shape)
        output, _ = attention(
            query.index_select(0, row_indices),
            key.index_select(0, row_indices),
            value.index_select(0, row_indices),
            key_padding_mask=~valid.index_select(0, row_indices),
            need_weights=False,
        )
        # CUDA autocast may retain the LayerNorm query in fp32 while
        # MultiheadAttention returns fp16.  Build the sparse-row destination
        # from the actual attention output, then let residual addition promote
        # it naturally if required.
        return output.new_zeros(query.shape).index_copy(0, row_indices, output)

    def _read_bank(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        valid: torch.Tensor,
        age_seconds: torch.Tensor,
        norm: nn.LayerNorm,
        attention: nn.MultiheadAttention,
        per_slot_position: torch.Tensor,
    ) -> torch.Tensor:
        if memory.ndim != 3 or memory.shape[-1] != self.embed_dim:
            raise ValueError(f"invalid memory tensor shape {tuple(memory.shape)}")
        if valid.shape != memory.shape[:2] or valid.dtype != torch.bool:
            raise ValueError(
                f"valid shape/dtype mismatch: {tuple(valid.shape)} {valid.dtype}"
            )
        if age_seconds.shape != valid.shape:
            raise ValueError(
                f"age shape {tuple(age_seconds.shape)} != valid {tuple(valid.shape)}"
            )
        clean = memory.masked_fill(~valid.unsqueeze(-1), 0.0)
        value = norm(clean)
        age_input = torch.log1p(
            age_seconds.to(device=memory.device, dtype=memory.dtype).clamp_min(0.0)
            / 16.0
        ).unsqueeze(-1)
        age = self.age_encoder(age_input)
        repeat = memory.shape[1] // per_slot_position.shape[0]
        if repeat * per_slot_position.shape[0] != memory.shape[1]:
            raise ValueError("bank token count is not divisible by per-slot positions")
        position = per_slot_position.repeat(repeat, 1).unsqueeze(0)
        key = value + position + age
        return self._attend_valid_rows(attention, query, key, value, valid)

    @staticmethod
    def _bank_statistics(valid: torch.Tensor, age_seconds: torch.Tensor) -> torch.Tensor:
        valid_count = valid.sum(dim=1)
        fraction = valid_count.to(age_seconds.dtype) / float(valid.shape[1])
        finite_age = age_seconds.masked_fill(~valid, float("inf"))
        youngest = finite_age.amin(dim=1)
        youngest = torch.where(valid_count > 0, youngest, torch.zeros_like(youngest))
        oldest_age = age_seconds.masked_fill(~valid, float("-inf")).amax(dim=1)
        oldest_age = torch.where(valid_count > 0, oldest_age, torch.zeros_like(oldest_age))
        return torch.stack(
            (
                fraction,
                torch.log1p(youngest.clamp_min(0.0) / 16.0),
                torch.log1p(oldest_age.clamp_min(0.0) / 16.0),
            ),
            dim=1,
        )

    def forward(
        self,
        current_cls: torch.Tensor,
        packed_memory: Mapping[str, torch.Tensor],
        memory_enabled: bool = True,
    ) -> torch.Tensor:
        if not memory_enabled or self.memory_mode == "none":
            self.last_diagnostics = {
                "memory_alpha_s": current_cls.new_tensor(0.0),
                "memory_alpha_l": current_cls.new_tensor(0.0),
                "memory_short_valid_fraction": current_cls.new_tensor(0.0),
                "memory_long_valid_fraction": current_cls.new_tensor(0.0),
            }
            return current_cls
        query = self.norm_q(current_cls)
        short_memory = packed_memory["short_mem"]
        short_valid = packed_memory["short_valid"]
        short_age = packed_memory["short_age_seconds"]
        delta_s = self._read_bank(
            query,
            short_memory,
            short_valid,
            short_age,
            self.norm_s,
            self.attn_s,
            self._short_position(current_cls.device, current_cls.dtype),
        )

        long_memory = packed_memory["long_mem"]
        long_valid = packed_memory["long_valid"]
        long_age = packed_memory["long_age_seconds"]
        if self.memory_mode == "dual16":
            delta_l = self._read_bank(
                query,
                long_memory,
                long_valid,
                long_age,
                self.norm_l,
                self.attn_l,
                self._long_position(current_cls.device, current_cls.dtype),
            )
        else:
            delta_l = current_cls.new_zeros(current_cls.shape)
            long_valid = torch.zeros_like(long_valid)

        short_stats = self._bank_statistics(short_valid, short_age)
        long_stats = self._bank_statistics(long_valid, long_age)
        if self.fusion_gate == "static":
            alpha_s = torch.sigmoid(self.g_s).reshape(1, 1, 1)
            alpha_l = torch.sigmoid(self.g_l).reshape(1, 1, 1)
        else:
            alpha_s = self.gate_s(current_cls, delta_s, short_stats)
            alpha_l = self.gate_l(current_cls, delta_l, long_stats)
        if self.memory_mode != "dual16":
            alpha_l = torch.zeros_like(alpha_l)
        fused = current_cls + alpha_s * delta_s + alpha_l * delta_l
        self.last_diagnostics = {
            "memory_alpha_s": alpha_s.detach().mean(),
            "memory_alpha_l": alpha_l.detach().mean(),
            "memory_short_valid_fraction": short_stats[:, 0].detach().mean(),
            "memory_long_valid_fraction": long_stats[:, 0].detach().mean(),
        }
        return fused


class MViTv2SDualMemoryPhaseClassifier(MViTv2SPhaseClassifier):
    """224x400 MViTv2-S exposing the v0.10 encode/read/classify API."""

    def __init__(
        self,
        memory_mode: str = "dual16",
        long_layout: str = "temporal4",
        fusion_gate: str = "static",
        memory_enabled: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if memory_mode not in MEMORY_MODES:
            raise ValueError(f"unknown memory_mode {memory_mode!r}")
        self.memory_mode = str(memory_mode)
        self.long_layout = str(long_layout)
        self.fusion_gate = str(fusion_gate)
        self.memory_enabled = bool(memory_enabled)
        self.pooler = MViTMemoryPooler()
        self.memory_reader = (
            None
            if self.memory_mode == "none"
            else DualMemoryReader(
                memory_mode=self.memory_mode,
                long_layout=self.long_layout,
                fusion_gate=self.fusion_gate,
            )
        )
        self.mvit_memory_config = {
            "schema": "mvitv2_dual_memory_v0.10",
            "memory_mode": self.memory_mode,
            "long_layout": self.long_layout,
            "fusion_gate": self.fusion_gate,
            "memory_enabled": self.memory_enabled,
            "short_slots": 2,
            "long_slots": 16 if self.memory_mode == "dual16" else 0,
            "pending_slots": 1 if self.memory_mode != "none" else 0,
            "short_tokens_per_slot": 16,
            "long_tokens_per_slot": 4,
        }
        self.last_shape_audit: dict[str, Any] = {}

    def no_weight_decay(self):
        skip = set(super().no_weight_decay())
        if self.memory_reader is not None:
            skip.update(
                {
                    "memory_reader.position_time",
                    "memory_reader.position_row",
                    "memory_reader.position_col",
                    "memory_reader.g_s",
                    "memory_reader.g_l",
                }
            )
        return skip

    def encode_clip(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int, int]]:
        expected = (self.all_frames, self.input_height, self.input_width)
        if images.ndim != 5 or images.shape[1] != 3 or tuple(images.shape[2:]) != expected:
            raise ValueError(
                "MViTv2-S expects [B,3,T,H,W] with T,H,W={} but got {}".format(
                    expected, tuple(images.shape)
                )
            )
        x = images * self._imagenet_std + self._imagenet_mean
        x = (x - self._kinetics_mean) / self._kinetics_std
        stem = self.backbone.conv_proj(x)
        stem_thw = tuple(int(value) for value in stem.shape[-3:])
        x = stem.flatten(2).transpose(1, 2)
        x = self.backbone.pos_encoding(x)
        thw = (self.backbone.pos_encoding.temporal_size,) + tuple(
            self.backbone.pos_encoding.spatial_size
        )
        block_thw = []
        for block in self.backbone.blocks:
            x, thw = block(x, thw)
            thw = tuple(int(value) for value in thw)
            block_thw.append(thw)
        x = self.backbone.norm(x)
        visual = x[:, 1:]
        if visual.shape[1] != math.prod(thw):
            raise RuntimeError(
                f"final visual token count {visual.shape[1]} does not match thw={thw}"
            )
        self.last_shape_audit = {
            "input": tuple(int(value) for value in images.shape),
            "stem": tuple(int(value) for value in stem.shape),
            "stem_thw": stem_thw,
            "block_thw": block_thw,
            "final_tokens": tuple(int(value) for value in x.shape),
            "final_thw": thw,
            "has_cls": bool(x.shape[1] == math.prod(thw) + 1),
            "flatten_order": "T,H,W",
            "norm_before_cls_selection": True,
        }
        return x[:, :1], visual, thw

    def short_tokens_from_visual(
        self, visual: torch.Tensor, thw: tuple[int, int, int]
    ) -> torch.Tensor:
        return self.pooler.short(visual, thw)

    def long_tokens_from_short(self, short: torch.Tensor) -> torch.Tensor:
        return self.pooler.long(short, self.long_layout)

    def read_memory(
        self,
        current_cls: torch.Tensor,
        packed_memory: Mapping[str, torch.Tensor] | None,
        memory_enabled: bool | None = None,
    ) -> torch.Tensor:
        enabled = self.memory_enabled if memory_enabled is None else bool(memory_enabled)
        if self.memory_reader is None or packed_memory is None or not enabled:
            return current_cls
        return self.memory_reader(current_cls, packed_memory, memory_enabled=True)

    def classify(self, fused_cls: torch.Tensor) -> torch.Tensor:
        if fused_cls.ndim != 3 or fused_cls.shape[1:] != (1, 768):
            raise ValueError(f"fused_cls must be [B,1,768], got {tuple(fused_cls.shape)}")
        return self.backbone.head(fused_cls.squeeze(1))

    def get_memory_diagnostics(self) -> dict[str, torch.Tensor]:
        if self.memory_reader is None:
            return {}
        return dict(self.memory_reader.last_diagnostics)

    def forward(
        self,
        images: torch.Tensor,
        packed_memory: Mapping[str, torch.Tensor] | None = None,
        memory_enabled: bool | None = None,
    ) -> torch.Tensor:
        current_cls, _visual, _thw = self.encode_clip(images)
        fused_cls = self.read_memory(current_cls, packed_memory, memory_enabled)
        return self.classify(fused_cls)


@register_model
def mvit_v2_s_dual_memory_phase(
    pretrained: bool = False,
    pretrain_path: str | None = None,
    **kwargs: Any,
):
    return MViTv2SDualMemoryPhaseClassifier(
        pretrained=pretrained,
        pretrain_path=pretrain_path,
        **kwargs,
    )
