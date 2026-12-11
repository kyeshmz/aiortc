import asyncio
import fractions
import os
import tempfile
from collections import defaultdict
from struct import unpack_from
from unittest.mock import patch

import av
import numpy as np
from aiortc import (
    RTCBundlePolicy,
    RTCConfiguration,
    RTCPeerConnection,
    RTCRtpSender,
    RTCSessionDescription,
    VideoStreamTrack,
)
from aiortc.codecs.h265 import H265Encoder, h265_depayload
from aiortc.contrib.media import MediaPlayer, MediaRelay
from aiortc.mediastreams import MediaStreamError, MediaStreamTrack
from aiortc.rtcrtpparameters import ParametersDict
from aiortc.rtp import RtpPacket, is_rtcp
from aiortc.sdp import SessionDescription
from av.video.stream import VideoStream

from .codecs import CodecTestCase
from .utils import asynctest


class NoisyVideoTrack(VideoStreamTrack):
    def __init__(self) -> None:
        super().__init__()
        self.random = np.random.default_rng(53)

    async def recv(self) -> av.VideoFrame:
        pts, time_base = await self.next_timestamp()
        pixels = self.random.integers(0, 256, (240, 320, 3), dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
        frame.pts = pts
        frame.time_base = time_base
        return frame


class SingleFrameVideoTrack(VideoStreamTrack):
    sent = False

    async def recv(self) -> av.VideoFrame:
        if self.sent:
            self.stop()
            raise MediaStreamError
        self.sent = True
        frame = await super().recv()
        assert isinstance(frame, av.VideoFrame)
        return frame


class H265PeerConnectionTest(CodecTestCase):
    def create_hevc_file(self, path: str) -> None:
        with av.open(path, "w") as container:
            stream = self.ensureIsInstance(
                container.add_stream("libx265", rate=30), VideoStream
            )
            stream.width = 320
            stream.height = 240
            stream.pix_fmt = "yuv420p"
            stream.codec_context.thread_count = 1
            stream.codec_context.options = {
                "preset": "ultrafast",
                "tune": "zerolatency",
                "x265-params": (
                    "pools=none:frame-threads=1:wpp=0:bframes=0:log-level=error"
                ),
            }
            for index, frame in enumerate(self.create_video_frames(320, 240, count=12)):
                luma = frame.planes[0]
                luma.update(bytes([16 + index * 16]) * luma.buffer_size)
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode(None):
                container.mux(packet)

    def prefer_hevc(self, pc: RTCPeerConnection) -> None:
        capabilities = RTCRtpSender.getCapabilities("video")
        for transceiver in pc.getTransceivers():
            transceiver.setCodecPreferences(
                [
                    c
                    for c in capabilities.codecs
                    if c.mimeType in ("video/H265", "video/rtx")
                ]
            )

    async def connect(self, pc1: RTCPeerConnection, pc2: RTCPeerConnection) -> None:
        await pc1.setLocalDescription(await pc1.createOffer())
        await pc2.setRemoteDescription(pc1.localDescription)
        await pc2.setLocalDescription(await pc2.createAnswer())
        await pc1.setRemoteDescription(pc2.localDescription)
        for pc in (pc1, pc2):
            description = SessionDescription.parse(pc.localDescription.sdp)
            for media in description.media:
                codecs = media.rtp.codecs
                self.assertEqual(
                    [c.mimeType for c in codecs], ["video/H265", "video/rtx"]
                )
                self.assertEqual(
                    codecs[0].parameters,
                    {
                        "profile-id": "1",
                        "tier-flag": "0",
                        "level-id": "93",
                        "tx-mode": "SRST",
                        "sprop-max-don-diff": "0",
                    },
                )
                self.assertEqual(codecs[1].parameters, {"apt": 103})
                self.assertTrue(media.ice_candidates)
                self.assertTrue(media.dtls.fingerprints)

    async def receive_frames(
        self, track: MediaStreamTrack, width: int, height: int, count: int = 3
    ) -> list[av.VideoFrame]:
        frames = []
        for i in range(count):
            frame = self.ensureIsInstance(
                await asyncio.wait_for(track.recv(), timeout=5), av.VideoFrame
            )
            self.assertEqual((frame.width, frame.height), (width, height))
            self.assertEqual(frame.pts, i * 3000)
            self.assertEqual(frame.time_base, fractions.Fraction(1, 90000))
            frames.append(frame)
        return frames

    @asynctest
    async def test_bidirectional_decoded_frames(self) -> None:
        pc1 = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        pc2 = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        try:
            for pc in (pc1, pc2):
                pc.addTrack(VideoStreamTrack())
                self.prefer_hevc(pc)
            await self.connect(pc1, pc2)
            await asyncio.gather(
                self.receive_frames(pc1.getReceivers()[0].track, 640, 480),
                self.receive_frames(pc2.getReceivers()[0].track, 640, 480),
            )
            for pc in (pc1, pc2):
                self.assertEqual(pc.connectionState, "connected")
                self.assertEqual(pc.iceConnectionState, "completed")
                self.assertEqual(pc.getSenders()[0].transport.state, "connected")
                stats = await pc.getStats()
                inbound = [s for s in stats.values() if s.type == "inbound-rtp"]
                outbound = [s for s in stats.values() if s.type == "outbound-rtp"]
                self.assertEqual(len(inbound), 1)
                self.assertEqual(len(outbound), 1)
                self.assertGreaterEqual(inbound[0].packetsReceived, 3)
                self.assertGreaterEqual(outbound[0].packetsSent, 3)
        finally:
            await asyncio.gather(pc1.close(), pc2.close())

    @asynctest
    async def test_single_picture_is_delivered(self) -> None:
        sender = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        receiver = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        try:
            sender.addTrack(SingleFrameVideoTrack())
            receiver.addTransceiver("video", direction="recvonly")
            for pc in (sender, receiver):
                self.prefer_hevc(pc)
            await self.connect(sender, receiver)
            await self.receive_frames(
                receiver.getReceivers()[0].track, 640, 480, count=1
            )
        finally:
            await asyncio.gather(sender.close(), receiver.close())

    @asynctest
    async def test_rtx_recovers_lost_hevc_packet(self) -> None:
        pc1 = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        pc2 = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        try:
            pc1.addTrack(NoisyVideoTrack())
            pc2.addTransceiver("video", direction="recvonly")
            for pc in (pc1, pc2):
                self.prefer_hevc(pc)
            transport = pc1.getSenders()[0].transport
            send_rtp = transport._send_rtp
            dropped: list[RtpPacket] = []
            retransmissions: list[RtpPacket] = []
            pictures: dict[int, list[RtpPacket]] = defaultdict(list)

            async def drop_one_packet(data: bytes) -> None:
                if not is_rtcp(data):
                    packet = RtpPacket.parse(data)
                    if packet.payload_type == 103:
                        pictures[packet.timestamp].append(packet)
                        if (
                            not dropped
                            and packet.payload[0] >> 1 == 49
                            and not packet.payload[2] & 0xC0
                        ):
                            dropped.append(packet)
                            return
                    elif packet.payload_type == 104:
                        retransmissions.append(packet)
                await send_rtp(data)

            with patch.object(transport, "_send_rtp", new=drop_one_packet):
                await self.connect(pc1, pc2)
                await self.receive_frames(pc2.getReceivers()[0].track, 320, 240)
            self.assertEqual(len(dropped), 1)
            recovered = [
                packet
                for packet in retransmissions
                if unpack_from("!H", packet.payload)[0] == dropped[0].sequence_number
            ]
            self.assertEqual(len(recovered), 1)
            self.assertEqual(recovered[0].payload[2:], dropped[0].payload)
            self.assertEqual(recovered[0].timestamp, dropped[0].timestamp)
            self.assertNotEqual(recovered[0].ssrc, dropped[0].ssrc)
            self.assertEqual(recovered[0].marker, 0)
            self.assertEqual(
                [packet.marker for packet in pictures[dropped[0].timestamp]],
                [0] * (len(pictures[dropped[0].timestamp]) - 1) + [1],
            )
        finally:
            await asyncio.gather(pc1.close(), pc2.close())

    @asynctest
    async def test_pli_requests_a_new_hevc_keyframe(self) -> None:
        sender = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        receiver = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        try:
            sender.addTrack(VideoStreamTrack())
            receiver.addTransceiver("video", direction="recvonly")
            for pc in (sender, receiver):
                self.prefer_hevc(pc)
            await self.connect(sender, receiver)
            rtp_receiver = receiver.getReceivers()[0]
            track = rtp_receiver.track
            first, second = await self.receive_frames(track, 640, 480, count=2)
            self.assertTrue(first.key_frame)
            self.assertFalse(second.key_frame)
            stats = await receiver.getStats()
            inbound = next(
                stat for stat in stats.values() if stat.type == "inbound-rtp"
            )
            await rtp_receiver._send_rtcp_pli(inbound.ssrc)
            for _ in range(8):
                frame = self.ensureIsInstance(
                    await asyncio.wait_for(track.recv(), timeout=2), av.VideoFrame
                )
                if frame.key_frame:
                    break
            else:
                self.fail("The sender did not emit a keyframe after receiving PLI")
        finally:
            await asyncio.gather(sender.close(), receiver.close())

    @asynctest
    async def test_unrecoverable_loss_resumes_at_a_keyframe(self) -> None:
        sender = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        receiver = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        try:
            sender.addTrack(VideoStreamTrack())
            receiver.addTransceiver("video", direction="recvonly")
            for pc in (sender, receiver):
                self.prefer_hevc(pc)

            transport = sender.getSenders()[0].transport
            send_rtp = transport._send_rtp
            first_timestamp: int | None = None
            lost_sequence: int | None = None

            async def simulate_loss(data: bytes) -> None:
                nonlocal first_timestamp, lost_sequence
                if not is_rtcp(data):
                    packet = RtpPacket.parse(data)
                    if packet.payload_type == 103:
                        if first_timestamp is None:
                            first_timestamp = packet.timestamp
                        elif (
                            packet.timestamp != first_timestamp
                            and lost_sequence is None
                        ):
                            # Drop the second picture's first packet on the wire.
                            lost_sequence = packet.sequence_number
                            return
                    elif (
                        packet.payload_type == 104
                        and unpack_from("!H", packet.payload)[0] == lost_sequence
                    ):
                        return
                await send_rtp(data)

            with patch.object(transport, "_send_rtp", new=simulate_loss):
                await self.connect(sender, receiver)
                track = receiver.getReceivers()[0].track
                [first] = await self.receive_frames(track, 640, 480, count=1)
                self.assertTrue(first.key_frame)
                recovered = self.ensureIsInstance(
                    await asyncio.wait_for(track.recv(), timeout=4), av.VideoFrame
                )
            self.assertIsNotNone(lost_sequence)
            self.assertTrue(recovered.key_frame)
            self.assertGreater(recovered.pts, 90000)
        finally:
            await asyncio.gather(sender.close(), receiver.close())

    @asynctest
    async def test_mediaplayer_compressed_passthrough(self) -> None:
        for extension in ("mp4", "ts"):
            with (
                self.subTest(extension=extension),
                tempfile.TemporaryDirectory() as tmp,
            ):
                path = os.path.join(tmp, "hevc." + extension)
                self.create_hevc_file(path)
                player = MediaPlayer(path, decode=False)
                video = player.video
                assert video is not None
                self.assertIsNone(player.audio)
                configuration = RTCConfiguration(
                    iceServers=[], bundlePolicy=RTCBundlePolicy.MAX_BUNDLE
                )
                pc1 = RTCPeerConnection(configuration)
                pc2 = RTCPeerConnection(configuration)
                try:
                    relay = MediaRelay()
                    for _ in range(2):
                        pc1.addTrack(relay.subscribe(video))
                        pc2.addTransceiver("video", direction="recvonly")
                    for pc in (pc1, pc2):
                        self.prefer_hevc(pc)
                    with patch.object(
                        H265Encoder,
                        "encode",
                        side_effect=AssertionError(
                            "Passthrough must not encode raw frames"
                        ),
                    ):
                        await self.connect(pc1, pc2)
                        first, second = await asyncio.gather(
                            *(
                                self.receive_frames(receiver.track, 320, 240, count=12)
                                for receiver in pc2.getReceivers()
                            )
                        )
                    for index, (frame1, frame2) in enumerate(
                        zip(first, second, strict=True)
                    ):
                        luma1 = frame1.to_ndarray(format="yuv420p")[:240]
                        luma2 = frame2.to_ndarray(format="yuv420p")[:240]
                        np.testing.assert_array_equal(luma1, luma2)
                        self.assertAlmostEqual(
                            float(luma1.mean()), 16 + index * 16, delta=2
                        )
                    self.assertEqual(pc2.connectionState, "connected")
                finally:
                    await asyncio.gather(pc1.close(), pc2.close())
                    video.stop()

    @asynctest
    async def test_mediaplayer_compressed_looping(self) -> None:
        for extension in ("mp4", "ts"):
            with (
                self.subTest(extension=extension),
                tempfile.TemporaryDirectory() as tmp,
            ):
                path = os.path.join(tmp, f"hevc.{extension}")
                self.create_hevc_file(path)
                player = MediaPlayer(path, decode=False, loop=True)
                video = player.video
                assert video is not None
                encoder = H265Encoder()
                try:
                    for index in range(25):
                        packet = self.ensureIsInstance(
                            await asyncio.wait_for(video.recv(), timeout=2), av.Packet
                        )
                        self.assertEqual(packet.dts, packet.pts)
                        payloads, timestamp = encoder.pack(packet)
                        self.assertEqual(timestamp, index * 3000)
                        if index % 12 == 0:
                            data = b"".join(map(h265_depayload, payloads))
                            units = H265Encoder._split_bitstream(data)
                            self.assertTrue(
                                {32, 33, 34}.issubset(u[0] >> 1 for u in units)
                            )
                finally:
                    video.stop()

    @asynctest
    async def test_negotiate_lower_level(self) -> None:
        offerer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        answerer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        try:
            offerer.addTransceiver("video", direction="recvonly")
            sender = answerer.addTrack(NoisyVideoTrack())
            for pc in (offerer, answerer):
                self.prefer_hevc(pc)
            offer = SessionDescription.parse((await offerer.createOffer()).sdp)
            offer.media[0].rtp.codecs[0].parameters["level-id"] = "60"
            await offerer.setLocalDescription(
                RTCSessionDescription(sdp=str(offer), type="offer")
            )
            await answerer.setRemoteDescription(offerer.localDescription)
            await answerer.setLocalDescription(await answerer.createAnswer())
            answer = SessionDescription.parse(answerer.localDescription.sdp)
            self.assertEqual(
                answer.media[0].rtp.codecs[0].parameters,
                {
                    "profile-id": "1",
                    "tier-flag": "0",
                    "level-id": "60",
                    "tx-mode": "SRST",
                    "sprop-max-don-diff": "0",
                },
            )
            self.assertEqual(answer.media[0].rtp.codecs[1].parameters, {"apt": 103})

            transport = sender.transport
            send_rtp = transport._send_rtp
            pictures: dict[int, list[bytes]] = defaultdict(list)

            async def capture(data: bytes) -> None:
                if not is_rtcp(data):
                    packet = RtpPacket.parse(data)
                    if packet.payload_type == 103:
                        pictures[packet.timestamp].append(
                            h265_depayload(packet.payload)
                        )
                await send_rtp(data)

            with patch.object(transport, "_send_rtp", new=capture):
                await offerer.setRemoteDescription(answerer.localDescription)
                await self.receive_frames(offerer.getReceivers()[0].track, 320, 240)
            first_picture = b"".join(next(iter(pictures.values())))
            sps = next(
                unit
                for unit in H265Encoder._split_bitstream(first_picture)
                if unit[0] >> 1 == 33
            )
            rbsp = sps[2:].replace(b"\x00\x00\x03", b"\x00\x00")
            self.assertEqual(rbsp[12], 60)
        finally:
            await asyncio.gather(offerer.close(), answerer.close())

    @asynctest
    async def test_reject_unsupported_sdp(self) -> None:
        cases: list[ParametersDict] = [
            {"profile-id": "2"},
            {"tier-flag": "1"},
            {"sprop-max-don-diff": "1"},
            {"tx-mode": "MRST"},
            {"tx-mode": "MRMT"},
            {"level-id": "invalid"},
        ]
        for parameters in cases:
            for with_audio in (False, True):
                with self.subTest(parameters=parameters, with_audio=with_audio):
                    offerer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
                    answerer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
                    try:
                        offerer.addTrack(VideoStreamTrack())
                        self.prefer_hevc(offerer)
                        if with_audio:
                            offerer.addTransceiver("audio")
                        offer = await offerer.createOffer()
                        parsed = SessionDescription.parse(offer.sdp)
                        parsed.media[0].rtp.codecs[0].parameters.update(parameters)
                        tracks: list[MediaStreamTrack] = []
                        answerer.on("track", tracks.append)
                        await answerer.setRemoteDescription(
                            RTCSessionDescription(sdp=str(parsed), type="offer")
                        )
                        answer = SessionDescription.parse(
                            (await answerer.createAnswer()).sdp
                        )
                        video = answer.media[0]
                        self.assertEqual(video.port, 0)
                        self.assertEqual(video.direction, "inactive")
                        self.assertTrue(answerer.getTransceivers()[0].stopped)
                        if with_audio:
                            self.assertEqual(answer.media[1].kind, "audio")
                            self.assertNotEqual(answer.media[1].port, 0)
                        self.assertEqual(
                            [track.kind for track in tracks],
                            ["audio"] if with_audio else [],
                        )
                    finally:
                        await asyncio.gather(offerer.close(), answerer.close())
