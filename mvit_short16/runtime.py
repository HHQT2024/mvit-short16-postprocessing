from pathlib import Path
import sys

import numpy as np
import torch

from .preprocessing import bgr_frame_to_model_tensor

VENDOR = Path(__file__).resolve().parent / "vendor"
sys.path.insert(0, str(VENDOR))
from downstream_phase.mvit_dual_memory import DualMemoryState, SlotSpec, TargetMeta, pack_memory_batch
from model.mvit_v2_dual_memory import mvit_v2_s_dual_memory_phase

LABELS = ("Idle", "Patient_In", "Transfer", "Anesthesia", "Disinfection", "Draping", "Operation", "Undraping", "Patient_Out")


class Timeline:
    def __init__(self, room, session):
        self.room = room
        self.session = session
        self.session_key = ("stream", room, room, session)

    def slot_spec(self, anchor_id):
        start = anchor_id * 16
        indices = tuple(range(start, start + 16))
        return SlotSpec(split_id="stream", case_id=self.room, camera_id=self.room, session_id=self.session,
                        session_key=self.session_key, anchor_id=anchor_id, nominal_start_slot=start,
                        nominal_end_slot=start + 15, source_start_time=float(start), source_end_time=float(start + 15),
                        source_frame_ids=tuple((self.session, index) for index in indices), dataset_indices=indices,
                        anchor_dataset_index=start + 8, slot_valid=True)

    def target(self, position):
        return TargetMeta(dataset_index=position, split_id="stream", case_id=self.room, camera_id=self.room,
                          session_id=self.session, session_key=self.session_key, position=position,
                          target_time=float(position), source_frame_ids=frozenset((self.session, i) for i in range(position-8, position+8)),
                          input_start_time=float(position-8), input_end_time=float(position+7), phase_gt=-1)


class Short16Runtime:
    def __init__(self, checkpoint_path, device, amp=True):
        path = Path(checkpoint_path)
        if not checkpoint_path or not path.is_file():
            raise ValueError("SHORT16_CHECKPOINT_PATH must name an existing checkpoint")
        if path.stat().st_size < 1024:
            raise ValueError("checkpoint is too small; it may be a Git LFS pointer")
        self.device = torch.device(device)
        self.amp = bool(amp and self.device.type == "cuda")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        args = checkpoint["args"]
        if args.get("memory_mode") != "short16":
            raise ValueError("checkpoint is not short16")
        self.model = mvit_v2_s_dual_memory_phase(pretrained=False, pretrain_path="", img_size=(224, 400),
            all_frames=16, num_classes=9, fc_drop_rate=args["fc_drop_rate"], drop_path_rate=args["drop_path"],
            attn_drop_rate=0.0, memory_mode=args["memory_mode"], long_layout=args["long_layout"], fusion_gate=args["fusion_gate"])
        self.model.load_state_dict(checkpoint["model"], strict=True)
        self.model.to(self.device).eval()
        self.epoch = int(checkpoint["epoch"])

    def predict(self, state, frames, target):
        if not state:
            state["memory"] = DualMemoryState("short16", target["stream_session_id"])
            state["timeline"] = Timeline(target["room_id"], target["stream_session_id"])
        memory, timeline = state["memory"], state["timeline"]
        meta = timeline.target(target["position"])
        clip = torch.stack([bgr_frame_to_model_tensor(frame) for frame in frames], dim=1).unsqueeze(0).to(self.device)

        def encode_slot(spec):
            raise RuntimeError("historical anchor missing; short16 stream must be processed in order")

        with torch.inference_mode():
            memory.prepare_before(meta, timeline, encode_slot, self.model.long_tokens_from_short)
            packed = pack_memory_batch([memory], [meta], self.device, clip.dtype)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.amp):
                cls_base, visual, thw = self.model.encode_clip(clip)
                logits = self.model.classify(self.model.read_memory(cls_base, packed))
            if not torch.isfinite(logits).all():
                raise RuntimeError("short16 returned nonfinite logits")
            tokens = self.model.short_tokens_from_visual(visual, thw)
            memory.write_anchor_after(meta, tokens[0])
            probs = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
        raw = int(np.argmax(probs))
        result = {"ready": True, "timestamp": float(target["frame_timestamp"]), "raw": raw,
                  "raw_phase": LABELS[raw], "raw_confidence": float(probs[raw])}
        result.update({f"prob_{name}": float(probs[index]) for index, name in enumerate(LABELS)})
        return result
