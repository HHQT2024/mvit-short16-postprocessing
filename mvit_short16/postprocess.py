import json
from pathlib import Path

import numpy as np

from .runtime import LABELS

ASSETS = Path(__file__).resolve().parent / "assets"
ONLINE_METHOD = "hmm_forward_hysteresis_3s"


def probabilities(prediction):
    return [float(prediction[f"prob_{label}"]) for label in LABELS]


def format_result(prediction, phase, onset, method):
    scores = probabilities(prediction)
    return {
        "timestamp_sec": round(float(prediction["timestamp"]), 3),
        "raw_phase": prediction["raw_phase"],
        "phase": LABELS[phase],
        "phase_confidence": scores[phase],
        "phase_onset_sec": round(onset, 3),
        "method": method,
        "probabilities": dict(zip(LABELS, scores)),
    }


class OnlineHMM:
    """JST forward filtering with a three-second candidate hold."""

    def __init__(self):
        config = json.loads((ASSETS / "phase_transition_markov.json").read_text(encoding="utf-8-sig"))
        matrix = np.asarray(config["transition_probabilities"], dtype=float)
        if tuple(config["class_names"]) != LABELS or matrix.shape != (len(LABELS), len(LABELS)):
            raise ValueError("The HMM and model class orders differ.")
        if not np.isfinite(matrix).all() or (matrix < 0).any() or (matrix.sum(axis=1) <= 0).any():
            raise ValueError("Invalid HMM transition matrix.")
        self.matrix = matrix / matrix.sum(axis=1, keepdims=True)
        self.forward = None
        self.current = self.candidate = None
        self.onset = self.candidate_start = None
        self.last_timestamp = None

    def update(self, prediction):
        stamp = float(prediction["timestamp"])
        if self.last_timestamp is not None and stamp <= self.last_timestamp:
            raise ValueError("Prediction timestamps must increase.")
        emissions = np.maximum(probabilities(prediction), 1e-9)
        emissions /= emissions.sum()
        if self.forward is None:
            self.current = self.candidate = int(prediction["raw"])
            self.onset = self.candidate_start = stamp
            self.forward = emissions
        else:
            self.forward = emissions * (self.forward @ self.matrix)
            self.forward /= self.forward.sum()
        candidate = int(self.forward.argmax())
        if candidate != self.candidate:
            self.candidate, self.candidate_start = candidate, stamp
        if self.candidate != self.current and stamp - self.candidate_start >= 3.0:
            self.current, self.onset = self.candidate, self.candidate_start
        self.last_timestamp = stamp
        return format_result(prediction, self.current, self.onset, ONLINE_METHOD)
