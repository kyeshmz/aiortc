"""
A JSON-lines worker that feeds a real video JitterBuffer from a sender whose
packets the tear model delivers, reorders, duplicates or drops.
"""

import json
import os
import re
import sys
import traceback
from typing import Any, Optional

# TEAR_AIORTC_SRC points the models at another checkout's src directory
sys.path.insert(
    0,
    os.environ.get("TEAR_AIORTC_SRC")
    or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"),
)

from aiortc.jitterbuffer import JitterBuffer  # noqa: E402
from aiortc.rtp import RtpPacket  # noqa: E402

PART = re.compile(rb"f(\d{3})p(\d)\|")


class World:
    def __init__(self, seed: int, capacity: int) -> None:
        self.jb = JitterBuffer(capacity=capacity, is_video=True)
        # start close to the sequence number wrap
        self.next_seq = 65530 + seed % 4
        self.frames: list[int] = []  # packets per frame
        self.inflight: list[RtpPacket] = []
        self.emitted: list[dict[str, Any]] = []
        self.crashes: list[str] = []

    def send_frame(self, packets: int) -> int:
        k = len(self.frames)
        self.frames.append(packets)
        for j in range(packets):
            # the last packet of a video frame carries the marker bit
            packet = RtpPacket(
                sequence_number=self.next_seq,
                timestamp=(k * 3000) % 2**32,
                marker=1 if j == packets - 1 else 0,
            )
            packet._data = b"f%03dp%d|" % (k, j)  # type: ignore
            self.inflight.append(packet)
            self.next_seq = (self.next_seq + 1) & 0xFFFF
        return k

    def deliver(self, index: int, keep: bool) -> Optional[dict[str, Any]]:
        if index >= len(self.inflight):
            return None
        packet = self.inflight[index] if keep else self.inflight.pop(index)
        try:
            pli, released = self.jb.add(packet)
        except Exception:
            self.crashes.append(traceback.format_exc().strip().splitlines()[-1])
            return {"crash": True}
        # older versions release at most one frame, newer ones a list of them
        frames = released if isinstance(released, list) else [released]
        frames = [f for f in frames if f is not None]
        for frame in frames:
            parts = [[int(k), int(j)] for k, j in PART.findall(frame.data)]
            self.emitted.append({"timestamp": frame.timestamp, "parts": parts})
        return {"pli": pli, "frames": self.emitted[len(self.emitted) - len(frames) :]}

    def snapshot(self) -> dict[str, Any]:
        return {
            "inflight": len(self.inflight),
            "frames": self.frames,
            "emitted": self.emitted,
            "crashes": self.crashes,
        }


def handle(world: Optional[World], req: dict[str, Any]) -> tuple[World, dict[str, Any]]:
    op = req["op"]
    if op == "reset":
        return World(int(req["seed"]), int(req.get("capacity", 8))), {"ok": True}
    assert world is not None, "reset first"
    if op == "observe":
        return world, world.snapshot()
    if op == "act":
        action = req["action"]
        kind = action["op"]
        if kind == "send":
            return world, {"result": world.send_frame(action["packets"])}
        if kind in ("deliver", "dup"):
            return world, {"result": world.deliver(action["i"], kind == "dup")}
        if kind == "drop":
            if action["i"] < len(world.inflight):
                world.inflight.pop(action["i"])
            return world, {"result": None}
        raise ValueError(f"unknown action {kind}")
    raise ValueError(f"unknown op {op}")


def main() -> None:
    out = sys.stdout
    sys.stdout = sys.stderr
    world: Optional[World] = None
    reply: dict[str, Any]
    for line in sys.stdin:
        req = json.loads(line)
        try:
            world, reply = handle(world, req)
        except Exception:
            reply = {"error": traceback.format_exc()}
        out.write(json.dumps(reply) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
