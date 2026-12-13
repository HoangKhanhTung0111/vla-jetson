"""Maintain one bounded JPEG made from the rollout's existing two camera views."""

from io import BytesIO
from time import monotonic

from .playground import FRAME_LIMIT


class Preview:
    def __init__(self, path):
        self.path = path
        self.next_sample = 0

    def capture(self, frame, *, force=False):
        now = monotonic()
        if not force and now < self.next_sample:
            return
        self.next_sample = now + .20

        from PIL import Image

        data = BytesIO()
        Image.fromarray(frame).save(data, "JPEG", quality=68)
        if data.tell() <= FRAME_LIMIT:
            temporary = self.path.with_suffix(".tmp")
            temporary.write_bytes(data.getbuffer())
            temporary.replace(self.path)
