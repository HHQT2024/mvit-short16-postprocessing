"""MViTv2 backbones for the OR phase-recognition training pipeline.

The torchvision MViTv2-S checkpoint is trained at 16 x 224 x 224.  Its
relative-position implementation supports rectangular inputs at inference and
fine-tuning time when the initial THW metadata is updated.  We retain the
pretrained 224 x 224 relative-position tables and let torchvision interpolate
them for the 224 x 400 operating-room frames.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import torch
import torch.nn as nn
from timm.models.registry import register_model
from torchvision.models.video import MViT_V2_S_Weights
from torchvision.models.video import mvit_v2_s as torchvision_mvit_v2_s


_OFFICIAL_KINETICS400_SOURCES = {
    "torchvision",
    "torchvision://mvit_v2_s_kinetics400",
}


def _load_checkpoint(path: Path) -> Mapping[str, torch.Tensor]:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    if isinstance(checkpoint, Mapping):
        for key in ("model", "module", "state_dict"):
            value = checkpoint.get(key)
            if isinstance(value, Mapping):
                checkpoint = value
                break
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Unsupported MViTv2 checkpoint format: {path}")

    state = {}
    for key, value in checkpoint.items():
        if not isinstance(value, torch.Tensor):
            continue
        key = str(key)
        if key.startswith("module."):
            key = key[len("module.") :]
        if key.startswith("backbone."):
            key = key[len("backbone.") :]
        state[key] = value
    return state


class MViTv2SPhaseClassifier(nn.Module):
    """Torchvision MViTv2-S adapted to 16-frame rectangular OR clips."""

    def __init__(
        self,
        img_size=(224, 224),
        all_frames: int = 16,
        num_classes: int = 9,
        fc_drop_rate: float = 0.0,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.2,
        attn_drop_rate: float = 0.0,
        pretrained: bool = False,
        pretrain_path: str | None = None,
        **_: Any,
    ) -> None:
        super().__init__()
        if isinstance(img_size, int):
            img_size = (img_size, img_size)
        if len(img_size) != 2:
            raise ValueError(f"img_size must be (height, width), got {img_size!r}")
        self.input_height, self.input_width = (int(img_size[0]), int(img_size[1]))
        self.all_frames = int(all_frames)
        self.pretrained_load_audit: dict[str, Any] = {
            "loaded": False,
            "source": None,
            "intentionally_excluded_keys": [],
            "missing_keys": [],
            "unexpected_keys": [],
            "non_head_missing_keys": [],
            "non_head_unexpected_keys": [],
        }
        if self.all_frames != 16:
            raise ValueError(
                "mvit_v2_s_phase uses the official 16-frame MViTv2-S layout; "
                f"got all_frames={self.all_frames}"
            )
        if self.input_height % 4 or self.input_width % 4:
            raise ValueError(
                "MViTv2-S requires input height and width divisible by 4, got "
                f"{self.input_height}x{self.input_width}"
            )

        # Construct in the original 224x224 geometry.  This allows the
        # official Kinetics-400 state dict to load exactly; rel-pos tables are
        # interpolated dynamically by torchvision after the grid is updated.
        self.backbone = torchvision_mvit_v2_s(
            weights=None,
            num_classes=int(num_classes),
            dropout=float(fc_drop_rate if fc_drop_rate is not None else drop_rate),
            attention_dropout=float(attn_drop_rate),
            stochastic_depth_prob=float(drop_path_rate),
        )
        if pretrained:
            self._load_pretrained(pretrain_path)

        spatial_grid = (self.input_height // 4, self.input_width // 4)
        self.backbone.pos_encoding.spatial_size = spatial_grid
        # The existing runner prints these attributes for every model.
        self.patch_embed = SimpleNamespace(patch_size=(4, 4), grid_size=spatial_grid)

        # Dataset clips use ImageNet normalization.  The official MViTv2-S
        # Kinetics weights expect mean=(.45, .45, .45), std=(.225, .225, .225),
        # so convert between the two normalized domains inside the backbone.
        self.register_buffer(
            "_imagenet_mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1, 1), persistent=False
        )
        self.register_buffer(
            "_imagenet_std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1, 1), persistent=False
        )
        self.register_buffer(
            "_kinetics_mean", torch.tensor((0.45, 0.45, 0.45)).view(1, 3, 1, 1, 1), persistent=False
        )
        self.register_buffer(
            "_kinetics_std", torch.tensor((0.225, 0.225, 0.225)).view(1, 3, 1, 1, 1), persistent=False
        )

    def _load_pretrained(self, pretrain_path: str | None) -> None:
        source = str(pretrain_path or "").strip()
        if source in _OFFICIAL_KINETICS400_SOURCES:
            state = MViT_V2_S_Weights.KINETICS400_V1.get_state_dict(
                progress=True, check_hash=True
            )
            source_desc = "torchvision MViTv2-S Kinetics-400"
        else:
            path = Path(source)
            if not source or not path.is_file():
                raise FileNotFoundError(
                    "For --model mvit_v2_s_phase, --pretrained_path must be "
                    "torchvision://mvit_v2_s_kinetics400 or an MViTv2 checkpoint; "
                    f"got {source!r}"
                )
            state = _load_checkpoint(path)
            source_desc = str(path)

        state = dict(state)
        state.pop("head.1.weight", None)
        state.pop("head.1.bias", None)
        incompatible = self.backbone.load_state_dict(state, strict=False)
        unexpected = [key for key in incompatible.unexpected_keys if not key.startswith("head.")]
        missing = [key for key in incompatible.missing_keys if not key.startswith("head.")]
        self.pretrained_load_audit = {
            "loaded": True,
            "source": source_desc,
            "intentionally_excluded_keys": ["head.1.weight", "head.1.bias"],
            "missing_keys": list(incompatible.missing_keys),
            "unexpected_keys": list(incompatible.unexpected_keys),
            "non_head_missing_keys": missing,
            "non_head_unexpected_keys": unexpected,
        }
        if unexpected or missing:
            raise RuntimeError(
                "MViTv2 pretrained checkpoint is incompatible: "
                f"missing={missing}, unexpected={unexpected}"
            )
        print(f"[MViTv2] loaded pretrained backbone from {source_desc}")

    def no_weight_decay(self):
        skip = {"backbone.pos_encoding.class_token"}
        for name, _ in self.backbone.named_parameters():
            if ".rel_pos_" in name:
                skip.add(f"backbone.{name}")
        return skip

    def get_num_layers(self):
        return len(self.backbone.blocks) + 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expected = (self.all_frames, self.input_height, self.input_width)
        if x.ndim != 5 or x.shape[1] != 3 or tuple(x.shape[2:]) != expected:
            raise ValueError(
                "MViTv2-S expects [B, 3, T, H, W] with T,H,W={} but got {}".format(
                    expected, tuple(x.shape)
                )
            )
        x = x * self._imagenet_std + self._imagenet_mean
        x = (x - self._kinetics_mean) / self._kinetics_std
        return self.backbone(x)


@register_model
def mvit_v2_s_phase(pretrained: bool = False, pretrain_path: str | None = None, **kwargs: Any):
    """MViTv2-S phase-classification model registered with timm."""
    return MViTv2SPhaseClassifier(
        pretrained=pretrained,
        pretrain_path=pretrain_path,
        **kwargs,
    )
