"""
A JSON-lines worker that drives two real RTCSctpTransport endpoints for the
tear models in this directory.

Endpoint "a" is the DTLS client, endpoint "b" the DTLS server. Every SCTP
packet they emit is held in a per-direction queue until the model delivers,
duplicates or drops it, and their timers only fire when the model says so.
Only the transport's surroundings are replaced: the DTLS transport, the
clock, the timer loop and the random source.
"""

import asyncio
import json
import os
import random
import sys
import traceback
import types
from collections.abc import Callable
from typing import Any, Optional, cast

# TEAR_AIORTC_SRC points the models at another checkout's src directory
sys.path.insert(
    0,
    os.environ.get("TEAR_AIORTC_SRC")
    or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"),
)

from aiortc import rtcsctptransport as sctp  # noqa: E402
from aiortc.rtcdatachannel import (  # noqa: E402
    RTCDataChannel,
    RTCDataChannelParameters,
)
from aiortc.rtcdtlstransport import RTCDtlsTransport  # noqa: E402
from aiortc.rtcsctptransport import (  # noqa: E402
    USERDATA_MAX_LENGTH,
    DataChunk,
    ForwardTsnChunk,
    InitChunk,
    RTCSctpCapabilities,
    RTCSctpTransport,
    parse_packet,
    tsn_minus_one,
)
from aiortc.utils import uint32_gte  # noqa: E402

WEBRTC_BINARY = 53


class Clock:
    def __init__(self) -> None:
        self.now = 1767225600.0

    def time(self) -> float:
        return self.now


CLOCK = Clock()
# the transport reads the wall clock and, in newer versions, the monotonic one
sctp.time = types.SimpleNamespace(  # type: ignore
    time=CLOCK.time, monotonic=CLOCK.time
)
RNG = random.Random(0)
sctp.random32 = lambda: RNG.getrandbits(32)


class Handle:
    def __init__(self, callback: Callable[[], object]) -> None:
        self.callback = callback
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True


class Timers:
    """Stands in for the event loop's call_later: timers fire only on demand."""

    def call_later(
        self, delay: float, callback: Callable[..., object], *args: Any
    ) -> Handle:
        return Handle(lambda: callback(*args))


class FakeDtls:
    def __init__(self, role: str, outbox: list[bytes]) -> None:
        self._role = role
        self.state = "connected"
        self.outbox = outbox

    def _register_data_receiver(self, receiver: object) -> None:
        pass

    def _unregister_data_receiver(self, receiver: object) -> None:
        pass

    async def _send_data(self, data: bytes) -> None:
        self.outbox.append(data)


def payload(msg_id: int, size: int) -> bytes:
    head = b"m%04d:" % msg_id
    body = bytes((msg_id * 7 + i) % 251 for i in range(max(0, size - len(head))))
    return head + body


def chunk_kinds(packet: bytes) -> str:
    try:
        return ",".join(c.__class__.__name__[:-5] for c in parse_packet(packet)[3])
    except ValueError:
        return "invalid"


class World:
    def __init__(
        self, seed: int, channels: bool = False, tsn: Optional[int] = None
    ) -> None:
        RNG.seed(seed)
        self.net: dict[str, list[bytes]] = {"ab": [], "ba": []}
        if tsn is not None:
            # a's random source hands out this initial TSN: the transport draws
            # its verification tag first, then its initial TSN
            draws = iter([RNG.getrandbits(32), tsn])
            sctp.random32 = lambda: next(draws)
        try:
            self.a = RTCSctpTransport(
                cast(RTCDtlsTransport, FakeDtls("client", self.net["ab"]))
            )
        finally:
            sctp.random32 = lambda: RNG.getrandbits(32)
        self.b = RTCSctpTransport(
            cast(RTCDtlsTransport, FakeDtls("server", self.net["ba"]))
        )
        for t in (self.a, self.b):
            t._loop = Timers()  # type: ignore
        # with channels, a and b talk through a negotiated data channel (id 0)
        # instead of calling the transport directly
        self.channels: Optional[tuple[RTCDataChannel, RTCDataChannel]] = None
        if channels:
            params = RTCDataChannelParameters(label="c", negotiated=True, id=0)
            self.channels = (
                RTCDataChannel(self.a, params),
                RTCDataChannel(self.b, params),
            )
        self.sent: list[dict[str, Any]] = []
        self.delivered: list[dict[str, Any]] = []
        self.crashes: list[str] = []
        # INIT chunks delivered with a non-zero verification tag (RFC 9260
        # section 8.5.1 requires 0)
        self.init_with_tag = 0
        # TSNs whose DATA reached b before any FORWARD TSN delivered to b
        # covered them.
        self.arrived: set[int] = set()
        self.fwd_cum = tsn_minus_one(self.a._local_tsn)

        def record(stream_id: int, data: bytes) -> None:
            entry: dict[str, Any] = {"stream": stream_id, "id": None, "intact": False}
            if data[:1] == b"m" and data[5:6] == b":":
                msg_id = int(data[1:5])
                entry["id"] = msg_id
                entry["intact"] = (
                    msg_id < len(self.sent)
                    and self.sent[msg_id]["stream"] == stream_id
                    and payload(msg_id, self.sent[msg_id]["size"]) == data
                )
            self.delivered.append(entry)

        if self.channels:
            self.channels[1].on("message", lambda data: record(0, data))
        else:

            async def on_receive(stream_id: int, pp_id: int, data: bytes) -> None:
                record(stream_id, data)

            self.b._receive = on_receive  # type: ignore

    async def start(self, handshake: bool) -> None:
        caps = RTCSctpCapabilities(maxMessageSize=65536)
        await self.a.start(caps, 5000)
        await self.b.start(caps, 5000)
        if handshake:
            await self.flush_network()
            assert self.established(), "handshake did not complete"
            # the fresh association starts from a quiet network
            self.fwd_cum = self.b._last_received_tsn

    def established(self) -> bool:
        return (
            self.a._association_state == RTCSctpTransport.State.ESTABLISHED
            and self.b._association_state == RTCSctpTransport.State.ESTABLISHED
        )

    async def deliver(self, direction: str, index: int, keep: bool) -> str:
        queue = self.net[direction]
        if index >= len(queue):
            return "none"
        packet = queue[index] if keep else queue.pop(index)
        dst = self.b if direction == "ab" else self.a
        if direction == "ab":
            self.track_arrival(packet)
        try:
            _, _, tag, chunks = parse_packet(packet)
            if tag != 0 and any(isinstance(c, InitChunk) for c in chunks):
                self.init_with_tag += 1
        except ValueError:
            pass
        try:
            await dst._handle_data(packet)
        except Exception:
            self.crashes.append(
                f"{direction}: " + traceback.format_exc().strip().splitlines()[-1]
            )
        await quiet()
        return chunk_kinds(packet)

    def track_arrival(self, packet: bytes) -> None:
        try:
            chunks = parse_packet(packet)[3]
        except ValueError:
            return
        for chunk in chunks:
            if isinstance(chunk, DataChunk):
                if not uint32_gte(self.fwd_cum, chunk.tsn):
                    self.arrived.add(chunk.tsn)
            elif isinstance(chunk, ForwardTsnChunk):
                if not uint32_gte(self.fwd_cum, chunk.cumulative_tsn):
                    self.fwd_cum = chunk.cumulative_tsn

    async def flush_network(self, limit: int = 500) -> int:
        """Deliver every packet in order, without loss, until none is left."""
        count = 0
        while (self.net["ab"] or self.net["ba"]) and count < limit:
            direction = "ab" if self.net["ab"] else "ba"
            await self.deliver(direction, 0, False)
            count += 1
        return count

    async def send(
        self, stream: int, frags: int, ordered: bool, rexmit: Optional[int]
    ) -> int:
        msg_id = len(self.sent)
        size = frags * USERDATA_MAX_LENGTH - 10
        start = self.a._local_tsn
        entry: dict[str, Any] = {
            "id": msg_id,
            "stream": stream,
            "ordered": ordered,
            "reliable": rexmit is None,
            "size": size,
            "tsns": [],
        }
        self.sent.append(entry)
        await self.a._send(
            stream,
            WEBRTC_BINARY,
            payload(msg_id, size),
            max_retransmits=rexmit,
            ordered=ordered,
        )
        tsn = start
        while tsn != self.a._local_tsn:
            entry["tsns"].append(tsn)
            tsn = (tsn + 1) % 2**32
        await quiet()
        return msg_id

    async def channel_send(self, frags: int) -> int:
        assert self.channels is not None
        msg_id = len(self.sent)
        size = frags * USERDATA_MAX_LENGTH - 10
        self.sent.append(
            {
                "id": msg_id,
                "stream": 0,
                "ordered": True,
                "reliable": True,
                "size": size,
                "tsns": [],
            }
        )
        self.channels[0].send(payload(msg_id, size))
        await quiet()
        return msg_id

    async def channel_close(self) -> str:
        assert self.channels is not None
        self.channels[0].close()
        await quiet()
        return self.channels[0].readyState

    async def fire(self, side: str, timer: str) -> bool:
        t = self.a if side == "a" else self.b
        # not every version of the transport has every timer
        handle: Optional[Handle] = getattr(t, f"_{timer}_handle", None)
        if handle is None or handle.cancelled:
            return False
        handle.cancelled = True
        CLOCK.now += 1.0
        handle.callback()
        await quiet()
        return True

    async def drain(self, limit: int = 60) -> dict[str, Any]:
        """
        Lossless delivery until the network is empty, then fire whichever
        timer is still armed (a's T3, then either side's T1, then a stream
        reset timer), until nothing is left to do.
        """
        rounds = 0
        while rounds < limit:
            rounds += 1
            await self.flush_network()
            # T3 covers whatever a still waits to see acknowledged: its data,
            # or a FORWARD TSN
            if await self.fire("a", "t3"):
                continue
            if await self.fire("a", "t1") or await self.fire("b", "t1"):
                continue
            if await self.fire("a", "reconfig") or await self.fire("b", "reconfig"):
                continue
            break
        return {
            "rounds": rounds,
            "idle": self.idle(),
            "established": self.established(),
        }

    def idle(self) -> bool:
        return not (
            self.net["ab"]
            or self.net["ba"]
            or self.a._sent_queue
            or self.a._outbound_queue
            or self.armed(self.a, "t3")
            or self.armed(self.a, "reconfig")
            or self.armed(self.b, "reconfig")
        )

    @staticmethod
    def armed(t: RTCSctpTransport, timer: str) -> bool:
        return getattr(t, f"_{timer}_handle", None) is not None

    def snapshot(self) -> dict[str, Any]:
        a, b = self.a, self.b
        delivered_ids = [d["id"] for d in self.delivered]
        complete_unordered_undelivered = [
            m["id"]
            for m in self.sent
            if not m["ordered"]
            and m["tsns"]
            and all(t in self.arrived for t in m["tsns"])
            and m["id"] not in delivered_ids
        ]
        return {
            "a": {
                "state": a._association_state.name,
                "sentQueue": len(a._sent_queue),
                "outboundQueue": len(a._outbound_queue),
                "flight": a._flight_size,
                "t1": a._t1_handle is not None,
                "t3": a._t3_handle is not None,
                "reconfig": self.armed(a, "reconfig"),
            },
            "b": {
                "state": b._association_state.name,
                "reassembly": sum(
                    len(s.reassembly) for s in b._inbound_streams.values()
                ),
                "rwnd": b._advertised_rwnd,
                "t1": b._t1_handle is not None,
                "reconfig": self.armed(b, "reconfig"),
            },
            "net": {
                "ab": [chunk_kinds(p) for p in self.net["ab"]],
                "ba": [chunk_kinds(p) for p in self.net["ba"]],
            },
            "idle": self.idle(),
            "sent": [
                {k: m[k] for k in ("id", "stream", "ordered", "reliable")}
                for m in self.sent
            ],
            "delivered": self.delivered,
            "completeUnorderedUndelivered": complete_unordered_undelivered,
            "crashes": self.crashes,
            "initWithTag": self.init_with_tag,
            "channels": [c.readyState for c in self.channels] if self.channels else [],
        }


async def quiet() -> None:
    me = asyncio.current_task()
    for _ in range(10000):
        await asyncio.sleep(0)
        if not [t for t in asyncio.all_tasks() if t is not me and not t.done()]:
            return
    raise RuntimeError("the endpoints did not go quiet")


async def handle(
    world: Optional[World], req: dict[str, Any]
) -> tuple[World, dict[str, Any]]:
    op = req["op"]
    if op == "reset":
        for task in asyncio.all_tasks():
            if task is not asyncio.current_task():
                task.cancel()
        world = World(int(req["seed"]), req.get("channels", False), req.get("tsn"))
        await world.start(req.get("handshake", True))
        return world, {"ok": True}
    assert world is not None, "reset first"
    result: Any
    if op == "observe":
        return world, world.snapshot()
    if op == "act":
        action = req["action"]
        kind = action["op"]
        if kind == "deliver":
            result = await world.deliver(action["dir"], action["i"], False)
        elif kind == "dup":
            result = await world.deliver(action["dir"], action["i"], True)
        elif kind == "drop":
            queue = world.net[action["dir"]]
            result = (
                chunk_kinds(queue.pop(action["i"]))
                if action["i"] < len(queue)
                else "none"
            )
        elif kind == "send":
            result = await world.send(
                action["stream"],
                action["frags"],
                action["ordered"],
                action.get("rexmit"),
            )
        elif kind == "channel-send":
            result = await world.channel_send(action["frags"])
        elif kind == "channel-close":
            result = await world.channel_close()
        elif kind == "timer":
            result = await world.fire(action["side"], action["timer"])
        elif kind == "drain":
            result = await world.drain()
        else:
            raise ValueError(f"unknown action {kind}")
        return world, {"result": result}
    raise ValueError(f"unknown op {op}")


def main() -> None:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    out = sys.stdout
    sys.stdout = sys.stderr  # nothing but replies on the channel
    world: Optional[World] = None
    reply: dict[str, Any]
    for line in sys.stdin:
        req = json.loads(line)
        try:
            world, reply = loop.run_until_complete(handle(world, req))
        except Exception:
            reply = {"error": traceback.format_exc()}
        out.write(json.dumps(reply) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
