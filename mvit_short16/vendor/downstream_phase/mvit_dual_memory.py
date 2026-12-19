"""Pure time/state and rollout utilities for MViTv2 dual memory v0.10."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch


SHORT_SLOTS = 2
LONG_SLOTS = 16
SLOT_LENGTH = 16
ANCHOR_OFFSET = 8


def _camera_id(row: Mapping[str, Any]) -> str:
    value = str(
        row.get("camera_id")
        or row.get("room_id")
        or row.get("source_video")
        or row.get("source_video_path")
        or row.get("physical_source_video_id")
        or row.get("video_id")
        or ""
    )
    stem = Path(value).stem
    return stem.split("_", 1)[0].split("-", 1)[0]


def _case_id(row: Mapping[str, Any]) -> str:
    return str(row.get("split_group_id") or row.get("surgery_id") or "")


def _source_frame_key(row: Mapping[str, Any]) -> tuple[str, int | str]:
    source = str(
        row.get("source_video_path")
        or row.get("short_source_video_path")
        or row.get("physical_source_video_id")
        or row.get("video_id")
        or ""
    )
    frame = row.get("original_frame_id")
    if frame is None:
        frame = row.get("physical_source_frame_id")
    if frame is None:
        frame = row.get("frame_id", "")
    try:
        frame = int(frame)
    except (TypeError, ValueError):
        frame = str(frame)
    return source, frame


@dataclass(frozen=True)
class TargetMeta:
    dataset_index: int
    split_id: str
    case_id: str
    camera_id: str
    session_id: str
    session_key: tuple[str, str, str, str]
    position: int
    target_time: float
    source_frame_ids: frozenset[tuple[str, int | str]]
    input_start_time: float
    input_end_time: float
    phase_gt: int
    is_warmup_target: bool = False
    is_auxiliary_clip: bool = False

    @property
    def grid_phase(self) -> int:
        return int((self.position - ANCHOR_OFFSET) % SLOT_LENGTH)


@dataclass(frozen=True)
class SlotSpec:
    split_id: str
    case_id: str
    camera_id: str
    session_id: str
    session_key: tuple[str, str, str, str]
    anchor_id: int
    nominal_start_slot: int
    nominal_end_slot: int
    source_start_time: float
    source_end_time: float
    source_frame_ids: tuple[tuple[str, int | str], ...]
    dataset_indices: tuple[int, ...]
    anchor_dataset_index: int | None
    slot_valid: bool
    invalid_reason: str = ""


@dataclass
class MemorySlot:
    spec: SlotSpec
    bank_type: str
    tokens: torch.Tensor | None = None
    encoded_at_optimizer_step: int = -1

    @property
    def anchor_id(self) -> int:
        return int(self.spec.anchor_id)

    @property
    def slot_valid(self) -> bool:
        return bool(self.spec.slot_valid)

    def detached_clone(self, bank_type: str | None = None) -> "MemorySlot":
        tokens = None
        if self.tokens is not None:
            tokens = self.tokens.detach().clone()
            if tokens.requires_grad or tokens.grad_fn is not None:
                raise RuntimeError("persistent memory token was not detached")
        return MemorySlot(
            spec=self.spec,
            bank_type=str(bank_type or self.bank_type),
            tokens=tokens,
            encoded_at_optimizer_step=int(self.encoded_at_optimizer_step),
        )


class SessionTimeline:
    """Authoritative fixed-slot view over one proven continuous 1-fps stream."""

    def __init__(
        self,
        split_id: str,
        session_id: str,
        indexed_rows: Sequence[tuple[int, Mapping[str, Any]]],
        verify_source_files: bool = False,
    ) -> None:
        if not indexed_rows:
            raise ValueError("a session timeline cannot be empty")
        self.position_field = (
            "continuous_position"
            if all(row.get("continuous_position") is not None for _, row in indexed_rows)
            else "frame_id"
        )
        ordered = sorted(indexed_rows, key=lambda item: int(item[1][self.position_field]))
        self.split_id = str(split_id)
        self.session_id = str(session_id)
        self.verify_source_files = bool(verify_source_files)
        self._slot_cache: dict[tuple[int, bool], SlotSpec] = {}
        self.indices = [int(index) for index, _ in ordered]
        self.rows = [row for _, row in ordered]
        positions = [int(row[self.position_field]) for row in self.rows]
        if positions != list(range(len(positions))):
            raise ValueError(
                f"session {session_id!r} positions are not contiguous from zero"
            )
        self.position_to_index = dict(zip(positions, self.indices))
        self.index_to_position = dict(zip(self.indices, positions))
        cases = {_case_id(row) for row in self.rows}
        cameras = {_camera_id(row) for row in self.rows}
        if len(cases) != 1 or "" in cases:
            raise ValueError(f"session {session_id!r} has ambiguous cases {cases}")
        if len(cameras) != 1 or "" in cameras:
            raise ValueError(f"session {session_id!r} has ambiguous cameras {cameras}")
        self.case_id = next(iter(cases))
        self.camera_id = next(iter(cameras))
        self.session_key = (
            self.split_id,
            self.case_id,
            self.camera_id,
            self.session_id,
        )

    def _row_for_position(self, position: int) -> Mapping[str, Any] | None:
        index = self.position_to_index.get(int(position))
        return None if index is None else self.rows[int(position)]

    def slot_spec(self, anchor_id: int, verify_files: bool = False) -> SlotSpec:
        anchor_id = int(anchor_id)
        verify_files = bool(verify_files or self.verify_source_files)
        cache_key = (anchor_id, verify_files)
        if cache_key in self._slot_cache:
            return self._slot_cache[cache_key]
        start = SLOT_LENGTH * anchor_id
        end = start + SLOT_LENGTH - 1
        positions = list(range(start, end + 1))
        dataset_indices = []
        source_keys = []
        rows = []
        invalid_reason = ""
        for position in positions:
            index = self.position_to_index.get(position)
            if index is None:
                invalid_reason = "missing_sampling_position"
                break
            row = self.rows[position]
            dataset_indices.append(index)
            source_keys.append(_source_frame_key(row))
            rows.append(row)
        if not invalid_reason and len(set(source_keys)) != SLOT_LENGTH:
            invalid_reason = "duplicate_source_frame"
        if not invalid_reason and verify_files:
            for row in rows:
                path = str(row.get("img_path") or "")
                if not path or not Path(path).is_file():
                    invalid_reason = "missing_source_file"
                    break
        anchor_dataset_index = self.position_to_index.get(start + ANCHOR_OFFSET)
        spec = SlotSpec(
            split_id=self.split_id,
            case_id=self.case_id,
            camera_id=self.camera_id,
            session_id=self.session_id,
            session_key=self.session_key,
            anchor_id=anchor_id,
            nominal_start_slot=start,
            nominal_end_slot=end,
            source_start_time=float(start),
            source_end_time=float(end),
            source_frame_ids=tuple(source_keys),
            dataset_indices=tuple(dataset_indices),
            anchor_dataset_index=anchor_dataset_index,
            slot_valid=not invalid_reason,
            invalid_reason=invalid_reason,
        )
        self._slot_cache[cache_key] = spec
        return spec

    def target_meta(self, dataset: Any, dataset_index: int) -> TargetMeta:
        dataset_index = int(dataset_index)
        position = self.index_to_position[dataset_index]
        row = dataset.dataset_samples[dataset_index]
        window_indices = tuple(
            int(value) for value in dataset.window_indices_for_sample_index(dataset_index)
        )
        source_keys = frozenset(
            _source_frame_key(dataset.dataset_samples[index]) for index in window_indices
        )
        window_positions = [self.index_to_position[index] for index in window_indices]
        return TargetMeta(
            dataset_index=dataset_index,
            split_id=self.split_id,
            case_id=self.case_id,
            camera_id=self.camera_id,
            session_id=self.session_id,
            session_key=self.session_key,
            position=int(position),
            target_time=float(position),
            source_frame_ids=source_keys,
            input_start_time=float(min(window_positions)),
            input_end_time=float(max(window_positions)),
            phase_gt=int(row["phase_gt"]),
            is_warmup_target=bool(row.get("is_warmup_target", False)),
            is_auxiliary_clip=False,
        )


class TimelineCatalog:
    """Session metadata and exact current/history source windows for a dataset."""

    def __init__(self, dataset: Any, split_id: str, verify_source_files: bool = False) -> None:
        self.dataset = dataset
        self.split_id = str(split_id)
        grouped: OrderedDict[str, list[tuple[int, Mapping[str, Any]]]] = OrderedDict()
        self.auxiliary_indices: set[int] = set()
        for index, row in enumerate(dataset.dataset_samples):
            session_id = row.get("continuous_group_id")
            if not session_id:
                if row.get("clip_frame_paths"):
                    self.auxiliary_indices.add(index)
                    continue
                video_id = str(row.get("video_id") or "")
                if not video_id:
                    raise ValueError(
                        f"non-auxiliary dataset row {index} lacks session and video IDs"
                    )
                # Legacy idle-window augmentation groups contain a locally
                # ordered real-frame sequence but no proof that they connect to
                # another file. Treat each group as its own short session and
                # clear at its boundary.
                session_id = f"legacy_video:{video_id}"
            grouped.setdefault(str(session_id), []).append((index, row))
        self.sessions = OrderedDict(
            (
                session_id,
                SessionTimeline(
                    self.split_id,
                    session_id,
                    rows,
                    verify_source_files=verify_source_files,
                ),
            )
            for session_id, rows in grouped.items()
        )
        self.index_to_session = {
            index: timeline
            for timeline in self.sessions.values()
            for index in timeline.indices
        }
        self._target_meta_cache: dict[int, TargetMeta] = {}

    def target_meta(self, dataset_index: int) -> TargetMeta:
        dataset_index = int(dataset_index)
        if dataset_index in self._target_meta_cache:
            return self._target_meta_cache[dataset_index]
        timeline = self.index_to_session.get(dataset_index)
        if timeline is not None:
            meta = timeline.target_meta(self.dataset, dataset_index)
            self._target_meta_cache[dataset_index] = meta
            return meta
        if dataset_index not in self.auxiliary_indices:
            raise KeyError(dataset_index)
        row = self.dataset.dataset_samples[dataset_index]
        paths = tuple(str(path) for path in row.get("clip_frame_paths") or ())
        keys = frozenset((path, offset) for offset, path in enumerate(paths))
        case_id = _case_id(row) or f"aux_case_{dataset_index}"
        camera = _camera_id(row) or "aux"
        session_id = f"aux_clip_{dataset_index}"
        meta = TargetMeta(
            dataset_index=dataset_index,
            split_id=self.split_id,
            case_id=case_id,
            camera_id=camera,
            session_id=session_id,
            session_key=(self.split_id, case_id, camera, session_id),
            position=ANCHOR_OFFSET,
            target_time=float(ANCHOR_OFFSET),
            source_frame_ids=keys,
            input_start_time=0.0,
            input_end_time=15.0,
            phase_gt=int(row["phase_gt"]),
            is_warmup_target=bool(row.get("is_warmup_target", False)),
            is_auxiliary_clip=True,
        )
        self._target_meta_cache[dataset_index] = meta
        return meta

    def timeline_for_target(self, target: TargetMeta) -> SessionTimeline | None:
        return self.sessions.get(target.session_id)

    def legal_supervised_indices(self) -> list[int]:
        return [
            index
            for index, row in enumerate(self.dataset.dataset_samples)
            if not bool(row.get("is_warmup_target", False))
            and bool(row.get("is_window_alignment_eligible", True))
        ]


EncodeSlot = Callable[[SlotSpec], torch.Tensor | None]
CompressLong = Callable[[torch.Tensor], torch.Tensor]


class DualMemoryState:
    """One rollout/session's fixed-grid memory state, with no neural side effects."""

    def __init__(self, memory_mode: str = "dual16", rollout_instance_id: str = "") -> None:
        if memory_mode not in {"none", "short16", "dual16"}:
            raise ValueError(f"unknown memory mode {memory_mode!r}")
        self.memory_mode = str(memory_mode)
        self.rollout_instance_id = str(rollout_instance_id)
        self.reset()

    def reset(self) -> None:
        self.session_key: tuple[str, str, str, str] | None = None
        self.timeline: SessionTimeline | None = None
        self.short: list[MemorySlot] = []
        self.long: list[MemorySlot] = []
        self.pending: MemorySlot | None = None
        self.last_target_position: int | None = None
        self.last_anchor_id = -1
        self.history_encode_count = 0
        self.rebuild_encode_count = 0
        self.transition_log: list[dict[str, Any]] = []

    def _encode_slot(
        self,
        spec: SlotSpec,
        encode_slot: EncodeSlot,
        bank_type: str,
        optimizer_step: int,
        rebuild: bool,
    ) -> MemorySlot:
        tokens = None
        if spec.slot_valid and self.memory_mode != "none":
            encoded = encode_slot(spec)
            if encoded is None:
                raise RuntimeError(
                    f"valid slot H_{spec.anchor_id} returned no encoded tokens"
                )
            if encoded.ndim == 3 and encoded.shape[0] == 1:
                encoded = encoded[0]
            if encoded.shape != (16, 768):
                raise ValueError(
                    f"encoded H_{spec.anchor_id} must be [16,768], got {tuple(encoded.shape)}"
                )
            tokens = encoded.detach().clone()
            self.history_encode_count += 1
            if rebuild:
                self.rebuild_encode_count += 1
        return MemorySlot(
            spec=spec,
            bank_type=bank_type,
            tokens=tokens,
            encoded_at_optimizer_step=int(optimizer_step),
        )

    def _to_long(self, slot: MemorySlot, compress_long: CompressLong) -> MemorySlot:
        tokens = None
        if slot.tokens is not None:
            value = slot.tokens.unsqueeze(0)
            compressed = compress_long(value)
            if compressed.shape != (1, 4, 768):
                raise ValueError(
                    f"compressed H_{slot.anchor_id} must be [1,4,768], got {tuple(compressed.shape)}"
                )
            tokens = compressed[0].detach().clone()
        return MemorySlot(
            spec=slot.spec,
            bank_type="long",
            tokens=tokens,
            encoded_at_optimizer_step=slot.encoded_at_optimizer_step,
        )

    def _append_short(self, slot: MemorySlot, compress_long: CompressLong) -> None:
        self.short.append(slot.detached_clone("short"))
        if len(self.short) > SHORT_SLOTS:
            evicted = self.short.pop(0)
            if self.memory_mode == "dual16":
                self.long.append(self._to_long(evicted, compress_long))
                if len(self.long) > LONG_SLOTS:
                    self.long.pop(0)

    def _migrate_pending(self, current_input_start: float, compress_long: CompressLong) -> None:
        if self.pending is None:
            return
        if self.pending.spec.nominal_end_slot < current_input_start:
            migrated_id = self.pending.anchor_id
            self._append_short(self.pending, compress_long)
            self.pending = None
            self.transition_log.append(
                {"event": "pending_to_short", "anchor_id": migrated_id}
            )

    def _set_pending(self, slot: MemorySlot) -> None:
        if self.pending is not None:
            raise RuntimeError(
                f"pending H_{self.pending.anchor_id} was not migrated before H_{slot.anchor_id}"
            )
        self.pending = slot.detached_clone("pending")
        self.last_anchor_id = max(self.last_anchor_id, slot.anchor_id)
        self.transition_log.append({"event": "write_pending", "anchor_id": slot.anchor_id})

    def rebuild(
        self,
        target: TargetMeta,
        timeline: SessionTimeline | None,
        encode_slot: EncodeSlot,
        compress_long: CompressLong,
        optimizer_step: int = -1,
    ) -> None:
        self.reset()
        self.session_key = target.session_key
        self.timeline = timeline
        self.last_target_position = target.position
        if self.memory_mode == "none" or timeline is None or target.position < ANCHOR_OFFSET:
            return
        m, remainder = divmod(target.position - ANCHOR_OFFSET, SLOT_LENGTH)
        if self.memory_mode == "dual16":
            for anchor_id in range(m - 18, m - 2):
                if anchor_id < 0:
                    continue
                spec = timeline.slot_spec(anchor_id)
                short_slot = self._encode_slot(
                    spec, encode_slot, "short", optimizer_step, rebuild=True
                )
                self.long.append(self._to_long(short_slot, compress_long))
        for anchor_id in (m - 2, m - 1):
            if anchor_id < 0:
                continue
            spec = timeline.slot_spec(anchor_id)
            self.short.append(
                self._encode_slot(
                    spec, encode_slot, "short", optimizer_step, rebuild=True
                )
            )
        if remainder > 0:
            spec = timeline.slot_spec(m)
            self.pending = self._encode_slot(
                spec, encode_slot, "pending", optimizer_step, rebuild=True
            )
            self.last_anchor_id = m
        else:
            self.last_anchor_id = m - 1
        self._assert_invariants()

    def prepare_before(
        self,
        target: TargetMeta,
        timeline: SessionTimeline | None,
        encode_slot: EncodeSlot,
        compress_long: CompressLong,
        optimizer_step: int = -1,
    ) -> None:
        if self.session_key is None or self.session_key != target.session_key:
            self.rebuild(
                target,
                timeline,
                encode_slot,
                compress_long,
                optimizer_step=optimizer_step,
            )
            return
        if self.last_target_position is not None and target.position <= self.last_target_position:
            raise ValueError(
                "targets in one rollout must advance strictly: "
                f"{target.position} after {self.last_target_position}"
            )
        if self.memory_mode == "none" or timeline is None:
            self.last_target_position = target.position
            return

        next_anchor_id = self.last_anchor_id + 1
        while SLOT_LENGTH * next_anchor_id + ANCHOR_OFFSET < target.position:
            anchor_position = SLOT_LENGTH * next_anchor_id + ANCHOR_OFFSET
            self._migrate_pending(anchor_position - ANCHOR_OFFSET, compress_long)
            spec = timeline.slot_spec(next_anchor_id)
            slot = self._encode_slot(
                spec,
                encode_slot,
                "pending",
                optimizer_step,
                rebuild=False,
            )
            self._set_pending(slot)
            next_anchor_id += 1
        self._migrate_pending(target.input_start_time, compress_long)
        self.last_target_position = target.position
        self._assert_invariants()

    def write_anchor_after(
        self,
        target: TargetMeta,
        current_short_tokens: torch.Tensor | None,
        optimizer_step: int = -1,
    ) -> None:
        if self.memory_mode == "none" or self.timeline is None:
            return
        shifted = target.position - ANCHOR_OFFSET
        if shifted < 0 or shifted % SLOT_LENGTH != 0:
            return
        anchor_id = shifted // SLOT_LENGTH
        spec = self.timeline.slot_spec(anchor_id)
        tokens = None
        if spec.slot_valid:
            if current_short_tokens is None:
                raise RuntimeError("valid supervised anchor has no current short tokens")
            if current_short_tokens.ndim == 3 and current_short_tokens.shape[0] == 1:
                current_short_tokens = current_short_tokens[0]
            if current_short_tokens.shape != (16, 768):
                raise ValueError(
                    f"current anchor tokens must be [16,768], got {tuple(current_short_tokens.shape)}"
                )
            tokens = current_short_tokens.detach().clone()
        current_slot = MemorySlot(
            spec=spec,
            bank_type="pending",
            tokens=tokens,
            encoded_at_optimizer_step=int(optimizer_step),
        )
        if self.pending is not None and self.pending.anchor_id == anchor_id:
            # In ordered eval a small batch may contain H_a's supervised anchor
            # and later (but <16 positions later) targets.  prepare_before() for
            # those later rows can rebuild H_a as pending before the batch's
            # current clips have run.  H_a is not readable anywhere in such a
            # batch; after forward, replace that exact pending token with the
            # current-path token.  Any different pending ID remains an error.
            self.pending = current_slot.detached_clone("pending")
            self.transition_log.append(
                {"event": "replace_pending_from_current", "anchor_id": anchor_id}
            )
            self.last_anchor_id = max(self.last_anchor_id, anchor_id)
        else:
            self._set_pending(current_slot)
        self._assert_invariants()

    def reserve_anchor_after(self, target: TargetMeta) -> None:
        """Reserve the current H_a until a batched forward supplies its tokens.

        Ordered evaluation records the target's trace first, then calls this
        method.  A later row in the same <=8-target batch therefore sees a
        non-readable pending slot and does not redundantly re-encode H_a.
        """
        if self.memory_mode == "none" or self.timeline is None:
            return
        shifted = target.position - ANCHOR_OFFSET
        if shifted < 0 or shifted % SLOT_LENGTH != 0:
            return
        anchor_id = shifted // SLOT_LENGTH
        spec = self.timeline.slot_spec(anchor_id)
        self._set_pending(
            MemorySlot(spec=spec, bank_type="pending", tokens=None)
        )
        self.transition_log.append(
            {"event": "reserve_pending_from_current", "anchor_id": anchor_id}
        )
        self._assert_invariants()

    def readable(self, target: TargetMeta) -> tuple[list[MemorySlot], list[MemorySlot]]:
        def valid(slot: MemorySlot) -> bool:
            spec = slot.spec
            return bool(
                spec.slot_valid
                and slot.tokens is not None
                and spec.session_key == target.session_key
                and spec.nominal_end_slot < target.input_start_time
                and spec.source_end_time < target.input_start_time
                and set(spec.source_frame_ids).isdisjoint(target.source_frame_ids)
            )

        short = [slot for slot in self.short if valid(slot)]
        long = [slot for slot in self.long if valid(slot)]
        return short, long

    def _assert_invariants(self) -> None:
        if len(self.short) > SHORT_SLOTS or len(self.long) > LONG_SLOTS:
            raise RuntimeError("memory bank exceeded fixed capacity")
        if self.memory_mode != "dual16" and self.long:
            raise RuntimeError("long memory exists outside dual16 mode")
        short_ids = [slot.anchor_id for slot in self.short]
        long_ids = [slot.anchor_id for slot in self.long]
        if len(short_ids) != len(set(short_ids)) or len(long_ids) != len(set(long_ids)):
            raise RuntimeError("duplicate slot inside a memory bank")
        if set(short_ids) & set(long_ids):
            raise RuntimeError("short and long memories overlap")
        if self.pending is not None and self.pending.anchor_id in set(short_ids + long_ids):
            raise RuntimeError("pending slot is also present in a readable bank")
        for bank in (self.short, self.long):
            if [slot.anchor_id for slot in bank] != sorted(slot.anchor_id for slot in bank):
                raise RuntimeError("memory slots are not ordered old-to-new")

    def trace(self, target: TargetMeta) -> dict[str, Any]:
        short_read, long_read = self.readable(target)
        readable_slots = short_read + long_read
        return {
            "session_key": list(target.session_key),
            "rollout_instance_id": self.rollout_instance_id,
            "target_position": int(target.position),
            "target_time": float(target.target_time),
            "grid_phase": int(target.grid_phase),
            "short_slot_ids": [slot.anchor_id for slot in self.short],
            "long_slot_ids": [slot.anchor_id for slot in self.long],
            "pending_slot_id": None if self.pending is None else self.pending.anchor_id,
            "short_readable_ids": [slot.anchor_id for slot in short_read],
            "long_readable_ids": [slot.anchor_id for slot in long_read],
            "short_valid_slots": len(short_read),
            "long_valid_slots": len(long_read),
            "cold_start": not bool(readable_slots),
            "oldest_readable_time": (
                min(slot.spec.source_start_time for slot in readable_slots)
                if readable_slots
                else None
            ),
            "newest_readable_time": (
                max(slot.spec.source_end_time for slot in readable_slots)
                if readable_slots
                else None
            ),
        }


def pack_memory_batch(
    states: Sequence[DualMemoryState],
    targets: Sequence[TargetMeta],
    device: torch.device | str,
    dtype: torch.dtype,
    embed_dim: int = 768,
) -> dict[str, torch.Tensor]:
    if len(states) != len(targets):
        raise ValueError("state/target batch sizes differ")
    batch = len(states)
    device = torch.device(device)
    short_mem = torch.zeros(batch, 32, embed_dim, device=device, dtype=dtype)
    short_valid = torch.zeros(batch, 32, device=device, dtype=torch.bool)
    short_age = torch.zeros(batch, 32, device=device, dtype=dtype)
    long_mem = torch.zeros(batch, 64, embed_dim, device=device, dtype=dtype)
    long_valid = torch.zeros(batch, 64, device=device, dtype=torch.bool)
    long_age = torch.zeros(batch, 64, device=device, dtype=dtype)

    for batch_index, (state, target) in enumerate(zip(states, targets)):
        short_slots, long_slots = state.readable(target)
        for slot_index, slot in enumerate(short_slots[-SHORT_SLOTS:]):
            offset = slot_index * 16
            short_mem[batch_index, offset : offset + 16].copy_(
                slot.tokens.to(device=device, dtype=dtype)
            )
            short_valid[batch_index, offset : offset + 16] = True
            age = target.target_time - (
                slot.spec.source_start_time + slot.spec.source_end_time
            ) / 2.0
            short_age[batch_index, offset : offset + 16] = float(age)
        for slot_index, slot in enumerate(long_slots[-LONG_SLOTS:]):
            offset = slot_index * 4
            long_mem[batch_index, offset : offset + 4].copy_(
                slot.tokens.to(device=device, dtype=dtype)
            )
            long_valid[batch_index, offset : offset + 4] = True
            age = target.target_time - (
                slot.spec.source_start_time + slot.spec.source_end_time
            ) / 2.0
            long_age[batch_index, offset : offset + 4] = float(age)
    return {
        "short_mem": short_mem,
        "short_valid": short_valid,
        "short_age_seconds": short_age,
        "long_mem": long_mem,
        "long_valid": long_valid,
        "long_age_seconds": long_age,
    }


@dataclass(frozen=True)
class PlanRecord:
    ordinal: int
    micro_step: int
    lane_id: int
    rollout_instance_id: str
    rollout_position: int
    dataset_index: int
    session_id: str
    case_id: str
    target_position: int
    target_time: float
    phase_gt: int
    rollout_start_index: int
    termination_reason: str = ""
    sample_row_id: int = -1
    occurrence_id: str = ""
    original_draw_ordinal: int = -1
    selection_round: int = -1
    segment_origin_id: str = ""


@dataclass
class _RolloutCursor:
    rollout_id: str
    indices: list[int]
    start_index: int
    offset: int = 0


class RolloutPlanBuilder:
    """Separate-RNG, four-lane contiguous supervised-target plan generator."""

    def __init__(
        self,
        catalog: TimelineCatalog,
        rollout_targets: int,
        epoch_num_samples: int = 40000,
        lanes: int = 4,
        class_balance_power: float = 0.5,
        seed: int = 0,
    ) -> None:
        if rollout_targets not in {64, 128}:
            raise ValueError("rollout_targets must be 64 or 128")
        if epoch_num_samples <= 0 or epoch_num_samples % lanes:
            raise ValueError("epoch_num_samples must be positive and divisible by lanes")
        self.catalog = catalog
        self.rollout_targets = int(rollout_targets)
        self.epoch_num_samples = int(epoch_num_samples)
        self.lanes = int(lanes)
        self.class_balance_power = float(class_balance_power)
        self.seed = int(seed)

        legal = catalog.legal_supervised_indices()
        self.eligible_by_session: OrderedDict[str, list[int]] = OrderedDict()
        for index in legal:
            timeline = catalog.index_to_session.get(index)
            session_id = timeline.session_id if timeline is not None else f"aux_clip_{index}"
            self.eligible_by_session.setdefault(session_id, []).append(index)
        for values in self.eligible_by_session.values():
            values.sort(
                key=lambda index: int(
                    catalog.dataset.dataset_samples[index].get("continuous_position", 8)
                )
            )
        self.start_candidates = [
            index for values in self.eligible_by_session.values() for index in values
        ]
        counts = Counter(
            int(catalog.dataset.dataset_samples[index]["phase_gt"])
            for index in self.start_candidates
        )
        self.start_weights = torch.tensor(
            [
                float(counts[int(catalog.dataset.dataset_samples[index]["phase_gt"])])
                ** (-self.class_balance_power)
                * float(catalog.dataset.dataset_samples[index].get("sample_weight", 1.0))
                for index in self.start_candidates
            ],
            dtype=torch.double,
        )
        self._position_in_session = {
            index: offset
            for values in self.eligible_by_session.values()
            for offset, index in enumerate(values)
        }

    def _draw_rollout(
        self,
        generator: torch.Generator,
        rollout_number: int,
        avoided_cases: set[str],
    ) -> _RolloutCursor:
        chosen = None
        for _ in range(64):
            position = int(
                torch.multinomial(
                    self.start_weights, 1, replacement=True, generator=generator
                ).item()
            )
            candidate = self.start_candidates[position]
            if self.catalog.target_meta(candidate).case_id not in avoided_cases:
                chosen = candidate
                break
            if chosen is None:
                chosen = candidate
        assert chosen is not None
        meta = self.catalog.target_meta(chosen)
        session_indices = self.eligible_by_session[meta.session_id]
        start = self._position_in_session[chosen]
        indices = session_indices[start : start + self.rollout_targets]
        return _RolloutCursor(
            rollout_id=f"rollout_{rollout_number:06d}",
            indices=list(indices),
            start_index=int(chosen),
        )

    def build(self, epoch: int = 0) -> list[PlanRecord]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + 1_000_003 * int(epoch) + 91_337)
        active: list[_RolloutCursor | None] = [None] * self.lanes
        rollout_number = 0
        records: list[PlanRecord] = []
        micro_steps = self.epoch_num_samples // self.lanes
        for micro_step in range(micro_steps):
            active_cases = {
                self.catalog.target_meta(cursor.indices[cursor.offset]).case_id
                for cursor in active
                if cursor is not None and cursor.offset < len(cursor.indices)
            }
            for lane_id in range(self.lanes):
                cursor = active[lane_id]
                if cursor is None or cursor.offset >= len(cursor.indices):
                    cursor = self._draw_rollout(
                        generator, rollout_number, active_cases
                    )
                    rollout_number += 1
                    active[lane_id] = cursor
                    active_cases.add(
                        self.catalog.target_meta(cursor.indices[0]).case_id
                    )
                index = cursor.indices[cursor.offset]
                meta = self.catalog.target_meta(index)
                will_finish = cursor.offset + 1 == len(cursor.indices)
                termination = ""
                if will_finish:
                    termination = (
                        "session_end"
                        if len(cursor.indices) < self.rollout_targets
                        else "rollout_limit"
                    )
                ordinal = micro_step * self.lanes + lane_id
                records.append(
                    PlanRecord(
                        ordinal=ordinal,
                        micro_step=micro_step,
                        lane_id=lane_id,
                        rollout_instance_id=cursor.rollout_id,
                        rollout_position=cursor.offset,
                        dataset_index=index,
                        session_id=meta.session_id,
                        case_id=meta.case_id,
                        target_position=meta.position,
                        target_time=meta.target_time,
                        phase_gt=meta.phase_gt,
                        rollout_start_index=cursor.start_index,
                        termination_reason=termination,
                    )
                )
                cursor.offset += 1
        if len(records) != self.epoch_num_samples:
            raise RuntimeError("rollout plan did not meet exact supervision budget")
        # Epoch-budget truncation is explicit for live rollouts.
        final_by_lane = {record.lane_id: record for record in records[-self.lanes :]}
        for lane_id, cursor in enumerate(active):
            if cursor is not None and cursor.offset < len(cursor.indices):
                record = final_by_lane[lane_id]
                replacement = dataclasses.replace(record, termination_reason="epoch_budget")
                records[record.ordinal] = replacement
        return records


def build_original_random_plan(
    catalog: TimelineCatalog,
    epoch_num_samples: int = 40000,
    class_balance_power: float = 0.5,
    seed: int = 0,
    lanes: int = 4,
    epoch: int = 0,
) -> list[PlanRecord]:
    legal = catalog.legal_supervised_indices()
    counts = Counter(int(catalog.dataset.dataset_samples[index]["phase_gt"]) for index in legal)
    weights = torch.tensor(
        [
            float(counts[int(catalog.dataset.dataset_samples[index]["phase_gt"])])
            ** (-float(class_balance_power))
            * float(catalog.dataset.dataset_samples[index].get("sample_weight", 1.0))
            for index in legal
        ],
        dtype=torch.double,
    )
    generator = torch.Generator()
    # This is deliberately identical to the single-rank baseline sampler's
    # ``seed + epoch`` draw stream.
    generator.manual_seed(int(seed) + int(epoch))
    draws = torch.multinomial(
        weights, int(epoch_num_samples), replacement=True, generator=generator
    ).tolist()
    records = []
    for ordinal, draw in enumerate(draws):
        index = legal[draw]
        meta = catalog.target_meta(index)
        records.append(
            PlanRecord(
                ordinal=ordinal,
                micro_step=ordinal // lanes,
                lane_id=ordinal % lanes,
                rollout_instance_id=f"random_{ordinal:06d}",
                rollout_position=0,
                dataset_index=index,
                session_id=meta.session_id,
                case_id=meta.case_id,
                target_position=meta.position,
                target_time=meta.target_time,
                phase_gt=meta.phase_gt,
                rollout_start_index=index,
                termination_reason="single_random_target",
                sample_row_id=index,
                occurrence_id=f"epoch_{int(epoch):03d}_occ_{ordinal:06d}",
                original_draw_ordinal=ordinal,
            )
        )
    return records


@dataclass
class _TemporalSegment:
    records: list[PlanRecord]
    selection_round: int
    origin_id: str
    termination_reason: str


def _counter_sha256(counter: Counter) -> str:
    payload = sorted((str(key), int(value)) for key, value in counter.items())
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _sequence_sha256(values: Sequence[Any]) -> str:
    return hashlib.sha256(
        json.dumps(list(values), separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
    ).hexdigest()


def _source_identity(row: Mapping[str, Any]) -> str:
    return str(
        row.get("source_video_path")
        or row.get("short_source_video_path")
        or row.get("physical_source_video_id")
        or row.get("source_group_id")
        or row.get("video_id")
        or ""
    )


def validate_plan_conservation(
    catalog: TimelineCatalog,
    original: Sequence[PlanRecord],
    reordered: Sequence[PlanRecord],
    lanes: int = 4,
    max_targets: int = 64,
    max_span_seconds: float = 256.0,
) -> dict[str, Any]:
    """Fail closed unless temporal reordering preserves every baseline draw."""

    original_rows = Counter(record.sample_row_id for record in original)
    reordered_rows = Counter(record.sample_row_id for record in reordered)
    original_occurrences = Counter(record.occurrence_id for record in original)
    reordered_occurrences = Counter(record.occurrence_id for record in reordered)
    original_classes = Counter(record.phase_gt for record in original)
    reordered_classes = Counter(record.phase_gt for record in reordered)
    original_sources = Counter(
        _source_identity(catalog.dataset.dataset_samples[record.sample_row_id])
        for record in original
    )
    reordered_sources = Counter(
        _source_identity(catalog.dataset.dataset_samples[record.sample_row_id])
        for record in reordered
    )

    def occurrence_payload(record: PlanRecord) -> tuple[Any, ...]:
        return (
            record.sample_row_id,
            record.dataset_index,
            record.phase_gt,
            record.case_id,
            record.session_id,
            record.target_position,
            record.target_time,
            record.original_draw_ordinal,
        )

    original_payloads = {
        record.occurrence_id: occurrence_payload(record) for record in original
    }
    reordered_payloads = {
        record.occurrence_id: occurrence_payload(record) for record in reordered
    }

    def metadata_matches_dataset(record: PlanRecord) -> bool:
        if record.dataset_index != record.sample_row_id:
            return False
        target = catalog.target_meta(record.sample_row_id)
        return bool(
            record.phase_gt == target.phase_gt
            and record.case_id == target.case_id
            and record.session_id == target.session_id
            and record.target_position == target.position
            and abs(record.target_time - target.target_time) <= 1e-9
        )

    checks = {
        "target_count_equal": len(original) == len(reordered),
        "sample_row_id_multiset_equal": original_rows == reordered_rows,
        "occurrence_id_multiset_equal": original_occurrences == reordered_occurrences,
        "each_original_occurrence_unique": all(
            count == 1 for count in original_occurrences.values()
        ),
        "each_reordered_occurrence_consumed_once": all(
            count == 1 for count in reordered_occurrences.values()
        ),
        "class_counts_equal": original_classes == reordered_classes,
        "source_counts_equal": original_sources == reordered_sources,
        "occurrence_payloads_equal": original_payloads == reordered_payloads,
        "dataset_index_equals_sample_row_id": all(
            record.dataset_index == record.sample_row_id for record in reordered
        ),
        "record_metadata_matches_dataset": all(
            metadata_matches_dataset(record) for record in reordered
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"baseline occurrence conservation failed: {checks}")
    if len(reordered) % lanes:
        raise RuntimeError("reordered plan cannot form a rectangular lane schedule")

    per_lane = Counter(record.lane_id for record in reordered)
    expected_per_lane = len(reordered) // lanes
    if per_lane != Counter({lane: expected_per_lane for lane in range(lanes)}):
        raise RuntimeError(f"lane budgets differ: {dict(per_lane)}")
    expected_ordinals = list(range(len(reordered)))
    if [record.ordinal for record in reordered] != expected_ordinals:
        raise RuntimeError("reordered plan ordinals are not contiguous")
    if [record.micro_step for record in reordered] != [
        ordinal // lanes for ordinal in expected_ordinals
    ]:
        raise RuntimeError("reordered plan is not a [micro_step, lane] schedule")
    if [record.lane_id for record in reordered] != [
        ordinal % lanes for ordinal in expected_ordinals
    ]:
        raise RuntimeError("reordered lane order is not rectangular")

    by_rollout: OrderedDict[str, list[PlanRecord]] = OrderedDict()
    for record in reordered:
        by_rollout.setdefault(record.rollout_instance_id, []).append(record)
    for rollout_id, records in by_rollout.items():
        records.sort(key=lambda item: item.rollout_position)
        if [record.rollout_position for record in records] != list(range(len(records))):
            raise RuntimeError(f"rollout positions are not contiguous: {rollout_id}")
        if len(records) > max_targets:
            raise RuntimeError(f"rollout exceeds {max_targets} targets: {rollout_id}")
        times = [record.target_time for record in records]
        if any(right <= left for left, right in zip(times, times[1:])):
            raise RuntimeError(f"rollout time is not strictly increasing: {rollout_id}")
        if times and times[-1] - times[0] > max_span_seconds + 1e-9:
            raise RuntimeError(f"rollout exceeds time span: {rollout_id}")
        sessions = {record.session_id for record in records}
        if len(sessions) != 1:
            raise RuntimeError(f"rollout joins unproven sessions: {rollout_id}")
        if any(
            record.sample_row_id in catalog.auxiliary_indices for record in records
        ) and len(records) != 1:
            raise RuntimeError(f"auxiliary sample was joined into a rollout: {rollout_id}")

    return {
        **checks,
        "original_target_count": len(original),
        "reordered_target_count": len(reordered),
        "schedule_shape": [expected_per_lane, lanes],
        "per_lane_target_counts": {
            str(lane): int(per_lane[lane]) for lane in range(lanes)
        },
        "sample_row_id_multiset_sha256": _counter_sha256(original_rows),
        "occurrence_id_set_sha256": _counter_sha256(original_occurrences),
        "baseline_sample_row_sequence_sha256": _sequence_sha256(
            [record.sample_row_id for record in original]
        ),
        "ordered_schedule_sha256": _sequence_sha256(
            [
                (
                    record.occurrence_id,
                    record.micro_step,
                    record.lane_id,
                    record.rollout_instance_id,
                    record.rollout_position,
                )
                for record in reordered
            ]
        ),
        "class_counts": {
            str(label): int(original_classes[label]) for label in sorted(original_classes)
        },
        "source_count": len(original_sources),
        "source_counts_sha256": _counter_sha256(original_sources),
        "rollout_count": len(by_rollout),
        "max_targets": int(max_targets),
        "max_span_seconds": float(max_span_seconds),
    }


def plan_history_encode_cost(
    catalog: TimelineCatalog,
    records: Sequence[PlanRecord],
    memory_mode: str,
) -> dict[str, int | str]:
    """Compute the exact valid no-grad history encodes required by a plan.

    A sliced plan is intentionally treated as an independent rollout at its
    first retained target.  This matches the trainer's fail-closed behavior:
    state is always rebuilt from source when execution starts or a lane changes
    ``rollout_instance_id``.
    """

    if memory_mode not in {"none", "short16", "dual16"}:
        raise ValueError(f"unknown memory mode {memory_mode!r}")
    by_rollout: OrderedDict[str, list[PlanRecord]] = OrderedDict()
    for record in records:
        by_rollout.setdefault(record.rollout_instance_id, []).append(record)

    rebuild_nominal = 0
    rebuild_valid = 0
    gap_nominal = 0
    gap_valid = 0
    for rollout_id, rollout_records in by_rollout.items():
        rollout_records.sort(key=lambda item: item.rollout_position)
        times = [record.target_time for record in rollout_records]
        if any(right <= left for left, right in zip(times, times[1:])):
            raise ValueError(f"rollout time is not strictly increasing: {rollout_id}")
        first = rollout_records[0]
        timeline = catalog.index_to_session.get(first.sample_row_id)
        if memory_mode == "none" or timeline is None:
            continue

        position = int(first.target_position)
        if position >= ANCHOR_OFFSET:
            anchor_id, remainder = divmod(position - ANCHOR_OFFSET, SLOT_LENGTH)
            rebuild_ids: list[int] = []
            if memory_mode == "dual16":
                rebuild_ids.extend(range(anchor_id - 18, anchor_id - 2))
            rebuild_ids.extend((anchor_id - 2, anchor_id - 1))
            if remainder > 0:
                rebuild_ids.append(anchor_id)
            rebuild_ids = [value for value in rebuild_ids if value >= 0]
            rebuild_nominal += len(rebuild_ids)
            rebuild_valid += sum(
                bool(timeline.slot_spec(value).slot_valid) for value in rebuild_ids
            )

        for left, right in zip(rollout_records, rollout_records[1:]):
            last_anchor_id = (int(left.target_position) - ANCHOR_OFFSET) // SLOT_LENGTH
            next_anchor_id = last_anchor_id + 1
            gap_ids = []
            while SLOT_LENGTH * next_anchor_id + ANCHOR_OFFSET < int(
                right.target_position
            ):
                gap_ids.append(next_anchor_id)
                next_anchor_id += 1
            gap_nominal += len(gap_ids)
            gap_valid += sum(
                bool(timeline.slot_spec(value).slot_valid) for value in gap_ids
            )

    return {
        "memory_mode": memory_mode,
        "segment_start_rebuild_slot_encodes_nominal": rebuild_nominal,
        "segment_start_rebuild_slot_encodes_actual_valid": rebuild_valid,
        "within_segment_no_grad_gap_anchor_encodes_nominal": gap_nominal,
        "within_segment_no_grad_gap_anchor_encodes_actual_valid": gap_valid,
        "total_history_slot_encodes_nominal": rebuild_nominal + gap_nominal,
        "total_history_slot_encodes_actual_valid": rebuild_valid + gap_valid,
    }


class BaselineOccurrenceTemporalPlanBuilder:
    """Draw exactly like baseline, then reorder those occurrences in time.

    Duplicate draws remain distinct via ``occurrence_id``.  Repeated draws of
    one session position are distributed over separate selection rounds, so a
    rollout never consumes the same time twice.
    """

    def __init__(
        self,
        catalog: TimelineCatalog,
        epoch_num_samples: int = 40000,
        max_targets: int = 64,
        max_span_seconds: float = 256.0,
        lanes: int = 4,
        class_balance_power: float = 0.5,
        seed: int = 0,
    ) -> None:
        if epoch_num_samples <= 0 or epoch_num_samples % lanes:
            raise ValueError("epoch_num_samples must be positive and divisible by lanes")
        if max_targets <= 0:
            raise ValueError("max_targets must be positive")
        if max_span_seconds <= 0:
            raise ValueError("max_span_seconds must be positive")
        self.catalog = catalog
        self.epoch_num_samples = int(epoch_num_samples)
        self.max_targets = int(max_targets)
        self.max_span_seconds = float(max_span_seconds)
        self.lanes = int(lanes)
        self.class_balance_power = float(class_balance_power)
        self.seed = int(seed)
        self.original_records: list[PlanRecord] = []
        self.segments_before_lane_split: list[_TemporalSegment] = []
        self.last_audit: dict[str, Any] = {}

    def _make_segments(
        self, original: Sequence[PlanRecord], epoch: int
    ) -> list[_TemporalSegment]:
        by_session: defaultdict[str, list[PlanRecord]] = defaultdict(list)
        for record in original:
            by_session[record.session_id].append(record)

        segments: list[_TemporalSegment] = []
        segment_number = 0
        for session_id in sorted(by_session):
            by_position: defaultdict[int, list[PlanRecord]] = defaultdict(list)
            for record in by_session[session_id]:
                by_position[record.target_position].append(record)
            for records in by_position.values():
                records.sort(key=lambda item: item.original_draw_ordinal)
            number_of_rounds = max(len(records) for records in by_position.values())
            for selection_round in range(number_of_rounds):
                round_records = [
                    records[selection_round]
                    for _position, records in sorted(by_position.items())
                    if selection_round < len(records)
                ]
                round_records.sort(
                    key=lambda item: (
                        item.target_time,
                        item.sample_row_id,
                        item.original_draw_ordinal,
                    )
                )
                current: list[PlanRecord] = []
                for record in round_records:
                    length_limit = len(current) >= self.max_targets
                    span_limit = bool(current) and (
                        record.target_time - current[0].target_time
                        > self.max_span_seconds
                    )
                    if length_limit or span_limit:
                        reason = "max_targets" if length_limit else "max_span"
                        origin_id = (
                            f"epoch_{epoch:03d}_segment_{segment_number:06d}"
                        )
                        segments.append(
                            _TemporalSegment(
                                records=current,
                                selection_round=selection_round,
                                origin_id=origin_id,
                                termination_reason=reason,
                            )
                        )
                        segment_number += 1
                        current = []
                    current.append(
                        dataclasses.replace(record, selection_round=selection_round)
                    )
                if current:
                    origin_id = f"epoch_{epoch:03d}_segment_{segment_number:06d}"
                    only_auxiliary = all(
                        record.sample_row_id in self.catalog.auxiliary_indices
                        for record in current
                    )
                    segments.append(
                        _TemporalSegment(
                            records=current,
                            selection_round=selection_round,
                            origin_id=origin_id,
                            termination_reason=(
                                "auxiliary_isolated" if only_auxiliary else "round_end"
                            ),
                        )
                    )
                    segment_number += 1
        return segments

    def _assign_lanes(
        self, segments: Sequence[_TemporalSegment], epoch: int
    ) -> list[PlanRecord]:
        shuffle_generator = torch.Generator()
        shuffle_generator.manual_seed(
            self.seed + 1_000_003 * int(epoch) + 271_828
        )
        order = torch.randperm(
            len(segments), generator=shuffle_generator
        ).tolist()
        queue = deque(segments[index] for index in order)
        lane_order = torch.randperm(
            self.lanes, generator=shuffle_generator
        ).tolist()
        lane_records: list[list[PlanRecord]] = [[] for _ in range(self.lanes)]
        per_lane_budget = self.epoch_num_samples // self.lanes
        rollout_number = 0
        suffix_number = 0

        for lane_id in lane_order:
            while len(lane_records[lane_id]) < per_lane_budget:
                if not queue:
                    raise RuntimeError("temporal segment queue exhausted before lane budgets")
                segment = queue.popleft()
                remaining = per_lane_budget - len(lane_records[lane_id])
                take = min(len(segment.records), remaining)
                prefix = segment.records[:take]
                suffix = segment.records[take:]
                rollout_id = f"epoch_{epoch:03d}_rollout_{rollout_number:06d}"
                rollout_number += 1
                end_reason = (
                    "lane_budget_prefix" if suffix else segment.termination_reason
                )
                for position, record in enumerate(prefix):
                    lane_records[lane_id].append(
                        dataclasses.replace(
                            record,
                            lane_id=lane_id,
                            rollout_instance_id=rollout_id,
                            rollout_position=position,
                            rollout_start_index=prefix[0].sample_row_id,
                            termination_reason=(
                                end_reason if position == len(prefix) - 1 else ""
                            ),
                            segment_origin_id=segment.origin_id,
                        )
                    )
                if suffix:
                    suffix_number += 1
                    queue.appendleft(
                        _TemporalSegment(
                            records=suffix,
                            selection_round=segment.selection_round,
                            origin_id=(
                                f"{segment.origin_id}_lane_suffix_{suffix_number:03d}"
                            ),
                            termination_reason=segment.termination_reason,
                        )
                    )
        if queue:
            raise RuntimeError(
                f"temporal segment queue retained {sum(len(x.records) for x in queue)} targets"
            )

        plan = []
        for micro_step in range(per_lane_budget):
            for lane_id in range(self.lanes):
                record = lane_records[lane_id][micro_step]
                ordinal = micro_step * self.lanes + lane_id
                plan.append(
                    dataclasses.replace(
                        record,
                        ordinal=ordinal,
                        micro_step=micro_step,
                        lane_id=lane_id,
                    )
                )
        return plan

    def build(self, epoch: int = 0) -> list[PlanRecord]:
        original = build_original_random_plan(
            self.catalog,
            epoch_num_samples=self.epoch_num_samples,
            class_balance_power=self.class_balance_power,
            seed=self.seed,
            lanes=self.lanes,
            epoch=epoch,
        )
        segments = self._make_segments(original, int(epoch))
        reordered = self._assign_lanes(segments, int(epoch))
        self.original_records = list(original)
        self.segments_before_lane_split = list(segments)
        self.last_audit = validate_plan_conservation(
            self.catalog,
            original,
            reordered,
            lanes=self.lanes,
            max_targets=self.max_targets,
            max_span_seconds=self.max_span_seconds,
        )
        return reordered


def plan_as_dicts(records: Iterable[PlanRecord]) -> list[dict[str, Any]]:
    return [dataclasses.asdict(record) for record in records]
