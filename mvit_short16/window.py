from collections import deque


class FrameWindow:
    def __init__(self, max_gap=2.5):
        self.max_gap = max_gap
        self.frames = deque(maxlen=16)
        self.last_timestamp = None

    def push(self, frame, metadata):
        timestamp = float(metadata["frame_timestamp"])
        if self.last_timestamp is not None:
            gap = timestamp - self.last_timestamp
            if gap <= 0:
                raise ValueError("frame timestamps must increase")
            if gap > self.max_gap:
                self.frames.clear()
        self.last_timestamp = timestamp
        self.frames.append((frame, metadata))
        if len(self.frames) < 16:
            return None
        return [item[0] for item in self.frames], self.frames[8][1]
