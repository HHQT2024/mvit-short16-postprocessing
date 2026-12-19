import argparse
from contextlib import closing, nullcontext
from getpass import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import cv2
import torch

from .postprocess import OnlineHMM, offline_results
from .runtime import Short16Runtime
from .window import FrameWindow

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "weights" / "checkpoint-best.pth"
CHECKPOINT_SHA256 = "d13b9ecabcbbfa16a001704903e278476070e3483fb8a6f8b03dfff51d453bcf"


def verify_checkpoint(path):
    if not path.is_file():
        raise ValueError("Missing weights/checkpoint-best.pth. Extract the release bundle.")
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint SHA-256 differs from the official epoch 39 weights.")


def video_frames(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open local video: {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps < 1:
            raise ValueError("Video requires a valid frame rate of at least 1 fps.")
        expected_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_index, second = 0, 0
        while capture.grab():
            if frame_index == round(second * fps):
                ok, frame = capture.retrieve()
                if not ok:
                    raise RuntimeError(f"Cannot decode video frame {frame_index}.")
                yield float(second), frame
                second += 1
            frame_index += 1
        if expected_frames > 0 and frame_index < expected_frames - 1:
            raise RuntimeError("Video decoding ended before the expected last frame.")
    finally:
        capture.release()


def rtsp_frames(url):
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
    capture = cv2.VideoCapture(
        url, cv2.CAP_FFMPEG,
        [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000],
    )
    try:
        if not capture.isOpened():
            raise RuntimeError("Cannot open the RTSP stream.")
        started = time.monotonic()
        next_second = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("RTSP stream disconnected. Restart to start a new window.")
            timestamp = time.monotonic() - started
            if timestamp >= next_second:
                yield timestamp, frame
                next_second = math.floor(timestamp) + 1
    finally:
        capture.release()


def predict(runtime, frames):
    window = FrameWindow()
    state = {}
    session, position = 0, 8
    for sequence, (stamp, frame) in enumerate(frames):
        last_stamp = window.last_timestamp
        if last_stamp is not None and stamp - last_stamp > window.max_gap:
            window, state = FrameWindow(), {}
            session, position = session + 1, 8
        ready = window.push(frame, {"frame_timestamp": stamp, "frame_seq": sequence})
        if ready is None:
            continue
        clip, target = ready
        prediction = runtime.predict(
            state, clip, {**target, "room_id": "standalone", "stream_session_id": str(session), "position": position}
        )
        yield session, prediction
        position += 1


def run(args):
    if args.output and args.output.exists():
        raise ValueError(f"Output already exists: {args.output}")
    verify_checkpoint(CHECKPOINT)
    if not torch.cuda.is_available() or torch.version.cuda != "12.8":
        raise RuntimeError("CUDA 12.8 PyTorch and a working NVIDIA GPU are required.")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    runtime = Short16Runtime(CHECKPOINT, "cuda:0", amp=True)
    if runtime.epoch != 39:
        raise RuntimeError("The checkpoint is not from epoch 39.")
    if args.video:
        frames = video_frames(args.video)
    else:
        url = os.environ.get("MVIT_RTSP_URL") or getpass("RTSP URL: ")
        if not url.lower().startswith(("rtsp://", "rtsps://")):
            raise ValueError("Enter a valid RTSP URL.")
        frames = rtsp_frames(url)
    print(f"Loaded short16 epoch {runtime.epoch} on {torch.cuda.get_device_name(0)}.", file=sys.stderr, flush=True)

    with closing(frames):
        stream = predict(runtime, frames)
        if args.mode == "offline":
            records = [record for _, record in stream]
            results = list(offline_results(records))
            with args.output.open("x", encoding="utf-8") as output:
                for row in results:
                    print(json.dumps(row, ensure_ascii=False), file=output)
            print(f"{len(results)} offline results written to {args.output}.")
            return

        current_session = None
        count = 0
        log = args.output.open("x", encoding="utf-8") if args.output else nullcontext(None)
        with log as output:
            for session, record in stream:
                if current_session != session:
                    hmm, current_session = OnlineHMM(), session
                line = json.dumps(hmm.update(record), ensure_ascii=False)
                print(line, flush=True)
                if output:
                    print(line, file=output, flush=True)
                count += 1
                if args.max_predictions and count >= args.max_predictions:
                    break
        if not count:
            raise ValueError("No full window was available. At least 16 sampled frames are required.")


def main():
    parser = argparse.ArgumentParser(description="MViT short16 epoch 39 stage inference")
    parser.add_argument("mode", choices=("online", "offline"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="Local video")
    source.add_argument("--rtsp", action="store_true", help="Read MVIT_RTSP_URL or prompt for the URL")
    parser.add_argument("--output", type=Path, help="New JSONL output path")
    parser.add_argument("--max-predictions", type=int, default=0, help="Optional online output count")
    parser.add_argument("--complete-workflow", action="store_true", help="Confirm offline video contains one full workflow")
    args = parser.parse_args()
    if args.max_predictions < 0:
        parser.error("--max-predictions cannot be negative")
    if args.mode == "offline" and (not args.video or not args.output or not args.complete_workflow or args.max_predictions):
        parser.error("offline requires --video, --output and --complete-workflow, with no output limit")
    try:
        run(args)
    except KeyboardInterrupt:
        return 130
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"{error}\n")
    return 0
