from typing import Optional

from .rtp import RtpPacket
from .utils import uint16_add

MAX_MISORDER = 100


class JitterFrame:
    def __init__(self, data: bytes, timestamp: int) -> None:
        self.data = data
        self.timestamp = timestamp


class JitterBuffer:
    def __init__(
        self, capacity: int, prefetch: int = 0, is_video: bool = False
    ) -> None:
        assert capacity > 0 and capacity & (capacity - 1) == 0, (
            "capacity must be a power of 2"
        )
        self._capacity = capacity
        self._origin: Optional[int] = None
        self._packets: list[Optional[RtpPacket]] = [None for i in range(capacity)]
        self._prefetch = prefetch
        self._is_video = is_video

    @property
    def capacity(self) -> int:
        return self._capacity

    def add(
        self, packet: RtpPacket, *, retransmitted: bool = False
    ) -> tuple[bool, Optional[JitterFrame]]:
        pli_flag = False
        if self._origin is None:
            self._origin = packet.sequence_number
            delta = 0
            misorder = 0
        else:
            delta = uint16_add(packet.sequence_number, -self._origin)
            misorder = uint16_add(self._origin, -packet.sequence_number)

        if misorder < delta:
            # Stale RTX does not indicate a restart of the media stream.
            if misorder >= MAX_MISORDER and not retransmitted:
                self.remove(self.capacity)
                self._origin = packet.sequence_number
                delta = misorder = 0
                if self._is_video:
                    pli_flag = True
            else:
                return pli_flag, None

        if delta >= self.capacity:
            # remove just enough frames to fit the received packets
            excess = delta - self.capacity + 1
            if self.smart_remove(excess):
                self._origin = packet.sequence_number
            if self._is_video:
                pli_flag = True

        pos = packet.sequence_number % self._capacity
        self._packets[pos] = packet

        return pli_flag, self._remove_frame()

    def add_frames(
        self, packet: RtpPacket, *, retransmitted: bool = False
    ) -> tuple[bool, list[JitterFrame]]:
        """
        Add a packet and release any video frames it unblocks in sequence order.
        Audio still releases at most one frame per packet.
        """
        pli_flag, frame = self.add(packet, retransmitted=retransmitted)
        if frame is None:
            return pli_flag, []

        frames = [frame]
        if self._is_video:
            while (frame := self._remove_frame()) is not None:
                frames.append(frame)
        return pli_flag, frames

    def _remove_frame(self) -> Optional[JitterFrame]:
        prefetch = max(self._prefetch, 1)
        ends: list[int] = []
        timestamp = None

        for count in range(self.capacity):
            pos = (self._origin + count) % self._capacity
            packet = self._packets[pos]
            if packet is None or len(ends) >= prefetch:
                break

            if timestamp is not None and packet.timestamp != timestamp:
                # Also accept video senders that do not set the marker bit.
                ends.append(count)

            if self._is_video and packet.marker:
                # A video marker ends a frame; audio markers start talkspurts.
                ends.append(count + 1)
                timestamp = None
            else:
                timestamp = packet.timestamp

        if len(ends) < prefetch:
            return None
        packets = [
            self._packets[(self._origin + i) % self._capacity] for i in range(ends[0])
        ]
        frame = JitterFrame(
            data=b"".join([x._data for x in packets]),  # type: ignore
            timestamp=packets[0].timestamp,
        )
        self.remove(ends[0])
        return frame

    def remove(self, count: int) -> None:
        assert count <= self._capacity
        for i in range(count):
            pos = self._origin % self._capacity
            self._packets[pos] = None
            self._origin = uint16_add(self._origin, 1)

    def smart_remove(self, count: int) -> bool:
        """
        Makes sure that all packages belonging to the same frame are removed
        to prevent sending corrupted frames to the decoder.
        """
        timestamp = None
        for index in range(self._capacity):
            position = self._origin % self._capacity
            packet = self._packets[position]
            if packet is not None:
                if index >= count and timestamp != packet.timestamp:
                    return False
                timestamp = packet.timestamp
            self._packets[position] = None
            self._origin = uint16_add(self._origin, 1)
        return True
