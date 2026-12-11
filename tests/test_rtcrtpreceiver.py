import asyncio
import contextlib
import datetime
import fractions
from collections.abc import AsyncGenerator
from unittest import TestCase
from unittest.mock import AsyncMock, MagicMock, patch

import av
from aiortc.codecs import PCMU_CODEC, get_encoder
from aiortc.exceptions import InvalidStateError
from aiortc.mediastreams import MediaStreamError
from aiortc.rtcrtpparameters import (
    RTCRtpCapabilities,
    RTCRtpCodecCapability,
    RTCRtpCodecParameters,
    RTCRtpDecodingParameters,
    RTCRtpHeaderExtensionCapability,
    RTCRtpReceiveParameters,
    RTCRtpRtxParameters,
)
from aiortc.rtcrtpreceiver import (
    NackGenerator,
    RemoteStreamTrack,
    RTCRtpReceiver,
    RTCRtpSynchronizationSource,
    StreamStatistics,
    TimestampMapper,
)
from aiortc.rtp import (
    RtcpByePacket,
    RtcpPacket,
    RtcpReceiverInfo,
    RtcpRrPacket,
    RtcpSdesPacket,
    RtcpSenderInfo,
    RtcpSrPacket,
    RtpPacket,
)
from aiortc.stats import RTCStatsReport
from aiortc.utils import uint16_add, uint32_add

from .codecs import CodecTestCase
from .utils import ClosedDtlsTransport, asynctest, dummy_dtls_transport_pair, load

VP8_CODEC = RTCRtpCodecParameters(
    mimeType="video/VP8", clockRate=90000, payloadType=100
)


@contextlib.asynccontextmanager
async def create_receiver(kind: str) -> AsyncGenerator[RTCRtpReceiver, None]:
    async with dummy_dtls_transport_pair() as (local_transport, _):
        receiver = RTCRtpReceiver(kind, local_transport)
        assert receiver.transport == local_transport

        try:
            yield receiver
        finally:
            await receiver.stop()


def create_rtp_packets(count: int, seq: int = 0) -> list[RtpPacket]:
    packets = []
    for i in range(count):
        packets.append(
            RtpPacket(
                payload_type=0,
                sequence_number=uint16_add(seq, i),
                ssrc=1234,
                timestamp=i * 160,
            )
        )
    return packets


def create_rtp_video_packets(
    self: CodecTestCase, codec: RTCRtpCodecParameters, frames: int, seq: int = 0
) -> list[RtpPacket]:
    encoder = get_encoder(codec)
    packets = []
    for frame in self.create_video_frames(width=640, height=480, count=frames):
        payloads, timestamp = encoder.encode(frame)
        self.assertEqual(len(payloads), 1)
        packet = RtpPacket(
            payload_type=codec.payloadType,
            sequence_number=seq,
            ssrc=1234,
            timestamp=timestamp,
        )
        packet.payload = payloads[0]
        packet.marker = 1
        packets.append(packet)

        seq = uint16_add(seq, 1)
    return packets


class NackGeneratorTest(TestCase):
    def test_truncate_before_first_packet(self) -> None:
        generator = NackGenerator()
        generator.truncate()
        self.assertEqual(generator.missing, set())
        generator.add(RtpPacket(sequence_number=0))
        self.assertTrue(generator.add(RtpPacket(sequence_number=2)))
        self.assertEqual(generator.missing, {1})

    def test_no_loss(self) -> None:
        generator = NackGenerator()

        for packet in create_rtp_packets(20, 0):
            missed = generator.add(packet)
            self.assertEqual(missed, False)

        self.assertEqual(generator.missing, set())

    def test_with_loss(self) -> None:
        generator = NackGenerator()

        # receive packets: 0, <1 missing>, 2
        packets = create_rtp_packets(3, 0)
        missing = packets.pop(1)
        for packet in packets:
            missed = generator.add(packet)
            self.assertEqual(missed, packet.sequence_number == 2)

        self.assertEqual(generator.missing, set([1]))

        # late arrival
        missed = generator.add(missing)
        self.assertEqual(missed, False)
        self.assertEqual(generator.missing, set())

    def test_with_loss_truncate(self) -> None:
        generator = NackGenerator()
        packets = create_rtp_packets(259, 0)

        generator.add(packets[0])
        generator.add(packets[129])
        self.assertEqual(generator.missing, set(range(1, 129)))

        generator.add(packets[258])
        self.assertEqual(generator.missing, set(range(130, 258)))


class StreamStatisticsTest(TestCase):
    def create_counter(self) -> StreamStatistics:
        return StreamStatistics(clockrate=8000)

    def test_no_loss(self) -> None:
        counter = self.create_counter()
        packets = create_rtp_packets(20, 0)

        # receive 10 packets
        for packet in packets[0:10]:
            counter.add(packet)

        self.assertEqual(counter.max_seq, 9)
        self.assertEqual(counter.packets_received, 10)
        self.assertEqual(counter.packets_lost, 0)
        self.assertEqual(counter.fraction_lost, 0)

        # receive 10 more packets
        for packet in packets[10:20]:
            counter.add(packet)

        self.assertEqual(counter.max_seq, 19)
        self.assertEqual(counter.packets_received, 20)
        self.assertEqual(counter.packets_lost, 0)
        self.assertEqual(counter.fraction_lost, 0)

    def test_no_loss_cycle(self) -> None:
        counter = self.create_counter()

        # receive 10 packets (with sequence cycle)
        for packet in create_rtp_packets(10, 65530):
            counter.add(packet)

        self.assertEqual(counter.max_seq, 3)
        self.assertEqual(counter.packets_received, 10)
        self.assertEqual(counter.packets_lost, 0)
        self.assertEqual(counter.fraction_lost, 0)

    def test_with_loss(self) -> None:
        counter = self.create_counter()
        packets = create_rtp_packets(20, 0)
        packets.pop(1)

        # receive 9 packets (one missing)
        for packet in packets[0:9]:
            counter.add(packet)

        self.assertEqual(counter.max_seq, 9)
        self.assertEqual(counter.packets_received, 9)
        self.assertEqual(counter.packets_lost, 1)
        self.assertEqual(counter.fraction_lost, 25)

        # receive 10 more packets
        for packet in packets[9:19]:
            counter.add(packet)

        self.assertEqual(counter.max_seq, 19)
        self.assertEqual(counter.packets_received, 19)
        self.assertEqual(counter.packets_lost, 1)
        self.assertEqual(counter.fraction_lost, 0)

    @patch("time.time")
    def test_no_jitter(self, mock_time: MagicMock) -> None:
        counter = self.create_counter()
        packets = create_rtp_packets(3, 0)

        mock_time.return_value = 1531562330.00
        counter.add(packets[0])
        self.assertEqual(counter._jitter_q4, 0)
        self.assertEqual(counter.jitter, 0)

        mock_time.return_value = 1531562330.02
        counter.add(packets[1])
        self.assertEqual(counter._jitter_q4, 0)
        self.assertEqual(counter.jitter, 0)

        mock_time.return_value = 1531562330.04
        counter.add(packets[2])
        self.assertEqual(counter._jitter_q4, 0)
        self.assertEqual(counter.jitter, 0)

    @patch("time.time")
    def test_with_jitter(self, mock_time: MagicMock) -> None:
        counter = self.create_counter()
        packets = create_rtp_packets(3, 0)

        mock_time.return_value = 1531562330.00
        counter.add(packets[0])
        self.assertEqual(counter._jitter_q4, 0)
        self.assertEqual(counter.jitter, 0)

        mock_time.return_value = 1531562330.03
        counter.add(packets[1])
        self.assertEqual(counter._jitter_q4, 80)
        self.assertEqual(counter.jitter, 5)

        mock_time.return_value = 1531562330.05
        counter.add(packets[2])
        self.assertEqual(counter._jitter_q4, 75)
        self.assertEqual(counter.jitter, 4)


class RTCRtpReceiverTest(CodecTestCase):
    def test_capabilities(self) -> None:
        # audio
        capabilities = RTCRtpReceiver.getCapabilities("audio")
        self.assertIsInstance(capabilities, RTCRtpCapabilities)
        self.assertEqual(
            capabilities.codecs,
            [
                RTCRtpCodecCapability(
                    mimeType="audio/opus", clockRate=48000, channels=2
                ),
                RTCRtpCodecCapability(
                    mimeType="audio/G722", clockRate=8000, channels=1
                ),
                RTCRtpCodecCapability(
                    mimeType="audio/PCMU", clockRate=8000, channels=1
                ),
                RTCRtpCodecCapability(
                    mimeType="audio/PCMA", clockRate=8000, channels=1
                ),
            ],
        )
        self.assertEqual(
            capabilities.headerExtensions,
            [
                RTCRtpHeaderExtensionCapability(
                    uri="urn:ietf:params:rtp-hdrext:sdes:mid"
                ),
                RTCRtpHeaderExtensionCapability(
                    uri="urn:ietf:params:rtp-hdrext:ssrc-audio-level"
                ),
            ],
        )

        # video
        capabilities = RTCRtpReceiver.getCapabilities("video")
        self.assertIsInstance(capabilities, RTCRtpCapabilities)
        self.assertEqual(
            capabilities.codecs,
            [
                RTCRtpCodecCapability(mimeType="video/VP8", clockRate=90000),
                RTCRtpCodecCapability(mimeType="video/rtx", clockRate=90000),
                RTCRtpCodecCapability(
                    mimeType="video/H264",
                    clockRate=90000,
                    parameters={
                        "level-asymmetry-allowed": "1",
                        "packetization-mode": "1",
                        "profile-level-id": "42001f",
                    },
                ),
                RTCRtpCodecCapability(
                    mimeType="video/H264",
                    clockRate=90000,
                    parameters={
                        "level-asymmetry-allowed": "1",
                        "packetization-mode": "1",
                        "profile-level-id": "42e01f",
                    },
                ),
                RTCRtpCodecCapability(
                    mimeType="video/H265",
                    clockRate=90000,
                    parameters={
                        "profile-id": "1",
                        "tier-flag": "0",
                        "level-id": "93",
                        "tx-mode": "SRST",
                        "sprop-max-don-diff": "0",
                    },
                ),
            ],
        )
        self.assertEqual(
            capabilities.headerExtensions,
            [
                RTCRtpHeaderExtensionCapability(
                    uri="urn:ietf:params:rtp-hdrext:sdes:mid"
                ),
                RTCRtpHeaderExtensionCapability(
                    uri="http://www.webrtc.org/experiments/rtp-hdrext/abs-send-time"
                ),
            ],
        )

        # bogus
        with self.assertRaises(ValueError):
            RTCRtpReceiver.getCapabilities("bogus")

    @asynctest
    async def test_connection_error(self) -> None:
        """
        Close the underlying transport before the receiver.
        """
        async with create_receiver("audio") as receiver:
            receiver._track = RemoteStreamTrack(kind="audio")
            receiver._set_rtcp_ssrc(1234)

            await receiver.receive(RTCRtpReceiveParameters(codecs=[PCMU_CODEC]))

            # receive a packet to prime RTCP
            packet = RtpPacket.parse(load("rtp.bin"))
            await receiver._handle_rtp_packet(packet, arrival_time_ms=0)

            # break connection
            await receiver.transport.stop()

            # give RTCP time to send a report
            await asyncio.sleep(2)

    @patch("aiortc.rtcrtpreceiver.logger.isEnabledFor")
    @asynctest
    async def test_log_debug(self, mock_is_enabled_for: MagicMock) -> None:
        mock_is_enabled_for.return_value = True

        async with create_receiver("audio"):
            pass

    @asynctest
    async def test_receiver_reports_empty_interval_and_delay_bounds(self) -> None:
        intervals: asyncio.Queue[float] = asyncio.Queue()
        release: asyncio.Queue[None] = asyncio.Queue()

        async def wait_interval(delay: float) -> None:
            await intervals.put(delay)
            await release.get()

        async with create_receiver("audio") as receiver:
            receiver._track = RemoteStreamTrack(kind="audio")
            receiver._set_rtcp_ssrc(1234)
            with (
                patch("aiortc.rtcrtpreceiver.asyncio.sleep", side_effect=wait_interval),
                patch("aiortc.rtcrtpreceiver.time.time", return_value=1000) as now,
                patch.object(
                    receiver.transport, "_send_rtp", new_callable=AsyncMock
                ) as send,
            ):
                try:
                    await receiver.receive(RTCRtpReceiveParameters(codecs=[PCMU_CODEC]))
                    await asyncio.wait_for(intervals.get(), timeout=1)
                    release.put_nowait(None)
                    await asyncio.wait_for(intervals.get(), timeout=1)
                    send.assert_not_awaited()

                    await receiver._handle_rtp_packet(
                        RtpPacket(payload_type=0, sequence_number=100, ssrc=5678),
                        arrival_time_ms=0,
                    )
                    await receiver._handle_rtcp_packet(
                        RtcpSrPacket(
                            ssrc=5678,
                            sender_info=RtcpSenderInfo(
                                ntp_timestamp=0xE000123456780000,
                                rtp_timestamp=0,
                                packet_count=1,
                                octet_count=0,
                            ),
                        )
                    )
                    for delay, expected_dlsr in [
                        (-1, 0),
                        (0, 0),
                        (65536, 0),
                        (65537, 0),
                        (0.25, 16384),
                        (65535.5, 0xFFFF8000),
                    ]:
                        with self.subTest(delay=delay):
                            now.return_value = 1000 + delay
                            release.put_nowait(None)
                            await asyncio.wait_for(intervals.get(), timeout=1)
                            send.assert_awaited_once()
                            self.assertEqual(
                                RtcpPacket.parse(send.await_args.args[0]),
                                [
                                    RtcpRrPacket(
                                        ssrc=1234,
                                        reports=[
                                            RtcpReceiverInfo(
                                                ssrc=5678,
                                                fraction_lost=0,
                                                packets_lost=0,
                                                highest_sequence=100,
                                                jitter=0,
                                                lsr=0x12345678,
                                                dlsr=expected_dlsr,
                                            )
                                        ],
                                    )
                                ],
                            )
                            send.reset_mock()
                finally:
                    await receiver.stop()

    @asynctest
    async def test_rtp_and_rtcp(self) -> None:
        async with create_receiver("audio") as receiver:
            receiver._track = RemoteStreamTrack(kind="audio")
            self.assertEqual(receiver.track.readyState, "live")

            await receiver.receive(RTCRtpReceiveParameters(codecs=[PCMU_CODEC]))

            # receive RTP
            for i in range(10):
                packet = RtpPacket.parse(load("rtp.bin"))
                packet.sequence_number += i
                packet.timestamp += i * 160
                await receiver._handle_rtp_packet(packet, arrival_time_ms=i * 20)

            await receiver._handle_rtcp_packet(RtcpSdesPacket())
            ignored_report = await receiver.getStats()
            self.assertEqual(
                sorted(s.type for s in ignored_report.values()),
                ["inbound-rtp", "transport"],
            )
            self.assertEqual(
                ignored_report["inbound-rtp_" + str(id(receiver))].packetsReceived, 10
            )

            # receive RTCP SR
            for rtcp_packet in RtcpPacket.parse(load("rtcp_sr.bin")):
                await receiver._handle_rtcp_packet(rtcp_packet)

            # check stats
            report = await receiver.getStats()
            self.assertIsInstance(report, RTCStatsReport)
            self.assertEqual(
                sorted([s.type for s in report.values()]),
                ["inbound-rtp", "remote-outbound-rtp", "transport"],
            )

            # check sources
            sources = receiver.getSynchronizationSources()
            self.assertEqual(len(sources), 1)
            self.assertIsInstance(sources[0], RTCRtpSynchronizationSource)
            self.assertEqual(sources[0].source, 4028317929)
            with patch("aiortc.rtcrtpreceiver.clock.current_datetime") as now:
                now.return_value = sources[0].timestamp + datetime.timedelta(seconds=10)
                self.assertEqual(receiver.getSynchronizationSources(), sources)
                now.return_value = sources[0].timestamp + datetime.timedelta(seconds=11)
                self.assertEqual(receiver.getSynchronizationSources(), [])

            # check remote track
            frame = self.ensureIsInstance(await receiver.track.recv(), av.AudioFrame)
            self.assertEqual(frame.pts, 0)
            self.assertEqual(frame.sample_rate, 8000)
            self.assertEqual(frame.time_base, fractions.Fraction(1, 8000))

            frame = self.ensureIsInstance(await receiver.track.recv(), av.AudioFrame)
            self.assertEqual(frame.pts, 160)
            self.assertEqual(frame.sample_rate, 8000)
            self.assertEqual(frame.time_base, fractions.Fraction(1, 8000))

            # shutdown
            await receiver.stop()

            # read until end
            with self.assertRaises(MediaStreamError):
                while True:
                    await receiver.track.recv()
            self.assertEqual(receiver.track.readyState, "ended")

            # try reading again
            with self.assertRaises(MediaStreamError):
                await receiver.track.recv()

    @asynctest
    async def test_rtp_missing_video_packet(self) -> None:
        nacks = []
        pli = []

        async def mock_send_rtcp_nack(media_ssrc: int, lost: list[int]) -> None:
            nacks.append((media_ssrc, lost))

        async def mock_send_rtcp_pli(media_ssrc: int) -> None:
            pli.append(media_ssrc)

        async with create_receiver("video") as receiver:
            receiver._send_rtcp_nack = mock_send_rtcp_nack  # type: ignore
            receiver._send_rtcp_pli = mock_send_rtcp_pli  # type: ignore
            receiver._track = RemoteStreamTrack(kind="video")

            await receiver.receive(RTCRtpReceiveParameters(codecs=[VP8_CODEC]))

            # generate some packets
            packets = create_rtp_video_packets(self, codec=VP8_CODEC, frames=514)

            # receive RTP with a gap that overflows the buffer after frame 0 leaves
            await receiver._handle_rtp_packet(packets[0], arrival_time_ms=0)
            await receiver._handle_rtp_packet(packets[513], arrival_time_ms=0)

            # check NACK was triggered
            lost_packets = list(range(385, 513))
            self.assertEqual(nacks[0], (1234, lost_packets))

            # check PLI was triggered
            self.assertEqual(pli, [1234])

    @asynctest
    async def test_rtp_reordered_video_frames(self) -> None:
        async with create_receiver("video") as receiver:
            receiver._track = RemoteStreamTrack(kind="video")
            await receiver.receive(RTCRtpReceiveParameters(codecs=[VP8_CODEC]))

            packets = create_rtp_video_packets(self, codec=VP8_CODEC, frames=5)
            # The access units' presentation times regress across the RTP wrap.
            presentation_times = (0, 9000, 3000, 6000, 12000)
            for packet, pts in zip(packets, presentation_times, strict=True):
                packet.timestamp = uint32_add((1 << 32) - 4500, pts)
            for index in (0, 2, 3, 1):
                await receiver._handle_rtp_packet(packets[index], arrival_time_ms=0)

            # The late packet releases both buffered frames before the stream ends.
            await receiver._handle_rtcp_packet(RtcpByePacket(sources=[1234]))
            await receiver._handle_rtp_packet(packets[4], arrival_time_ms=0)
            for pts in presentation_times[:4]:
                frame = self.ensureIsInstance(
                    await asyncio.wait_for(receiver.track.recv(), timeout=1),
                    av.VideoFrame,
                )
                self.assertEqual(frame.pts, pts)
                self.assertEqual(frame.time_base, fractions.Fraction(1, 90000))
            with self.assertRaises(MediaStreamError):
                await asyncio.wait_for(receiver.track.recv(), timeout=1)

    @asynctest
    async def test_rtp_video_codec_switch_discards_incomplete_frames(self) -> None:
        hevc_codec = RTCRtpCodecParameters(
            mimeType="video/H265", clockRate=90000, payloadType=103
        )
        for switch in ("packet", "answer", "nack", "pli"):
            with self.subTest(switch=switch):
                old_packet = RtpPacket(
                    payload_type=100, sequence_number=1, ssrc=1234, payload=b"\x10old"
                )
                new_packet = RtpPacket(
                    payload_type=103,
                    marker=1,
                    sequence_number=515,
                    ssrc=1234,
                    timestamp=3000,
                    payload=b"\x40\x01new",
                )
                provisional = RTCRtpReceiveParameters(codecs=[VP8_CODEC, hevc_codec])
                final = RTCRtpReceiveParameters(codecs=[hevc_codec])
                decoder = MagicMock()
                decoder.decode.return_value = []
                with patch(
                    "aiortc.rtcrtpreceiver.get_decoder", return_value=decoder
                ) as get_decoder:
                    async with create_receiver("video") as receiver:
                        receiver._track = RemoteStreamTrack(kind="video")
                        await receiver.receive(provisional)
                        await receiver._handle_rtp_packet(old_packet, arrival_time_ms=0)
                        if switch == "answer":
                            await receiver.receive(final)
                        elif switch in ("nack", "pli"):
                            # An answer can be applied while handling an old
                            # packet that has to send feedback.
                            async def apply_answer(*args: object) -> None:
                                await receiver.receive(final)

                            delayed = RtpPacket(
                                payload_type=100,
                                marker=1,
                                sequence_number=514,
                                ssrc=1234,
                                timestamp=1500,
                                payload=b"\x10late",
                            )
                            with patch.object(
                                receiver, f"_send_rtcp_{switch}", new=apply_answer
                            ):
                                await receiver._handle_rtp_packet(
                                    delayed, arrival_time_ms=0
                                )
                        await receiver._handle_rtp_packet(new_packet, arrival_time_ms=0)

                        if switch == "packet":
                            # A delayed packet in the old payload type cannot
                            # switch back even if it is still negotiated.
                            old_packet.marker = 1
                            await receiver._handle_rtp_packet(
                                old_packet, arrival_time_ms=0
                            )
                        else:
                            router = receiver.transport._rtp_router
                            self.assertIsNone(router.route_rtp(old_packet))
                            self.assertIs(router.route_rtp(new_packet), receiver)
                            await receiver.receive(final)

                        await receiver.stop()
                        await receiver.receive(provisional)
                        self.assertNotIn(
                            receiver, receiver.transport._rtp_router.receivers
                        )
                get_decoder.assert_called_once_with(hevc_codec)
                decoder.decode.assert_called_once()
                self.assertEqual(
                    decoder.decode.call_args.args[0].data,
                    b"\x00\x00\x00\x01\x40\x01new",
                )

    @asynctest
    async def test_rtp_video_keeps_buffer_when_another_codec_is_added(self) -> None:
        hevc_codec = RTCRtpCodecParameters(
            mimeType="video/H265", clockRate=90000, payloadType=103
        )
        decoder = MagicMock()
        decoder.decode.return_value = []
        with patch("aiortc.rtcrtpreceiver.get_decoder", return_value=decoder):
            async with create_receiver("video") as receiver:
                receiver._track = RemoteStreamTrack(kind="video")
                await receiver.receive(RTCRtpReceiveParameters(codecs=[VP8_CODEC]))
                await receiver._handle_rtp_packet(
                    RtpPacket(
                        payload_type=100, sequence_number=1, payload=b"\x10first"
                    ),
                    arrival_time_ms=0,
                )
                await receiver.receive(
                    RTCRtpReceiveParameters(codecs=[VP8_CODEC, hevc_codec])
                )
                await receiver._handle_rtp_packet(
                    RtpPacket(
                        payload_type=100,
                        sequence_number=2,
                        marker=1,
                        payload=b"\x00last",
                    ),
                    arrival_time_ms=0,
                )
        decoder.decode.assert_called_once()
        self.assertEqual(decoder.decode.call_args.args[0].data, b"firstlast")

    @asynctest
    async def test_rtp_empty_video_packet(self) -> None:
        async with create_receiver("video") as receiver:
            receiver._track = RemoteStreamTrack(kind="video")

            await receiver.receive(RTCRtpReceiveParameters(codecs=[VP8_CODEC]))

            # receive RTP with empty payload
            packet = RtpPacket(payload_type=100)
            await receiver._handle_rtp_packet(packet, arrival_time_ms=0)

    @asynctest
    async def test_rtp_invalid_payload(self) -> None:
        async with create_receiver("video") as receiver:
            receiver._track = RemoteStreamTrack(kind="video")

            await receiver.receive(RTCRtpReceiveParameters(codecs=[VP8_CODEC]))

            # receive RTP with unknown payload type
            packet = RtpPacket(payload_type=100, payload=b"\x80")
            await receiver._handle_rtp_packet(packet, arrival_time_ms=0)

    @asynctest
    async def test_rtp_unknown_payload_type(self) -> None:
        async with create_receiver("video") as receiver:
            receiver._track = RemoteStreamTrack(kind="video")

            await receiver.receive(RTCRtpReceiveParameters(codecs=[VP8_CODEC]))

            # receive RTP with unknown payload type
            packet = RtpPacket(payload_type=123)
            await receiver._handle_rtp_packet(packet, arrival_time_ms=0)

    @asynctest
    async def test_rtp_disabled(self) -> None:
        async with create_receiver("audio") as receiver:
            self.assertEqual(receiver._enabled, True)
            receiver._track = RemoteStreamTrack(kind="audio")

            await receiver.receive(RTCRtpReceiveParameters(codecs=[PCMU_CODEC]))
            receiver._enabled = False
            self.assertEqual(receiver._enabled, False)

            # receive RTP while disabled.
            packet = RtpPacket(payload_type=0)
            await receiver._handle_rtp_packet(packet, arrival_time_ms=0)

            # check stats
            report = await receiver.getStats()
            self.assertIsInstance(report, RTCStatsReport)
            self.assertEqual(
                sorted([s.type for s in report.values()]),
                ["transport"],
            )

    @asynctest
    async def test_rtp_rtx(self) -> None:
        async with create_receiver("video") as receiver:
            receiver._track = RemoteStreamTrack(kind="video")

            await receiver.receive(
                RTCRtpReceiveParameters(
                    codecs=[
                        VP8_CODEC,
                        RTCRtpCodecParameters(
                            mimeType="video/rtx",
                            clockRate=90000,
                            payloadType=101,
                            parameters={"apt": 100},
                        ),
                    ],
                    encodings=[
                        RTCRtpDecodingParameters(
                            ssrc=1234,
                            payloadType=100,
                            rtx=RTCRtpRtxParameters(ssrc=2345),
                        )
                    ],
                )
            )

            # receive RTX with payload
            packet = RtpPacket(payload_type=101, ssrc=2345, payload=b"\x00\x00")
            await receiver._handle_rtp_packet(packet, arrival_time_ms=0)

            # receive RTX without payload
            packet = RtpPacket(payload_type=101, ssrc=2345)
            await receiver._handle_rtp_packet(packet, arrival_time_ms=0)

    @asynctest
    async def test_rtp_rtx_unknown_ssrc(self) -> None:
        async with create_receiver("video") as receiver:
            receiver._track = RemoteStreamTrack(kind="video")

            await receiver.receive(
                RTCRtpReceiveParameters(
                    codecs=[
                        VP8_CODEC,
                        RTCRtpCodecParameters(
                            mimeType="video/rtx",
                            clockRate=90000,
                            payloadType=101,
                            parameters={"apt": 100},
                        ),
                    ]
                )
            )

            # receive RTX with unknown SSRC
            packet = RtpPacket(payload_type=101, ssrc=1234)
            await receiver._handle_rtp_packet(packet, arrival_time_ms=0)

    @asynctest
    async def test_send_rtcp_nack(self) -> None:
        async with create_receiver("video") as receiver:
            with patch.object(
                receiver.transport, "_send_rtp", new_callable=AsyncMock
            ) as send:
                await receiver._send_rtcp_nack(5678, [7654])
                send.assert_not_awaited()
                receiver._set_rtcp_ssrc(1234)
                await receiver._send_rtcp_nack(5678, [7654])
                send.assert_awaited_once_with(
                    b"\x81\xcd\x00\x03\x00\x00\x04\xd2\x00\x00\x16\x2e\x1d\xe6\x00\x00"
                )

    @asynctest
    async def test_send_rtcp_pli(self) -> None:
        async with create_receiver("video") as receiver:
            with patch.object(
                receiver.transport, "_send_rtp", new_callable=AsyncMock
            ) as send:
                await receiver._send_rtcp_pli(5678)
                send.assert_not_awaited()
                receiver._set_rtcp_ssrc(1234)
                await receiver._send_rtcp_pli(5678)
                send.assert_awaited_once_with(
                    b"\x81\xce\x00\x02\x00\x00\x04\xd2\x00\x00\x16\x2e"
                )

    def test_invalid_dtls_transport_state(self) -> None:
        dtlsTransport = ClosedDtlsTransport()
        with self.assertRaises(InvalidStateError):
            RTCRtpReceiver("audio", dtlsTransport)  # type: ignore


class TimestampMapperTest(TestCase):
    def test_simple(self) -> None:
        mapper = TimestampMapper()
        self.assertEqual(mapper.map(1000), 0)
        self.assertEqual(mapper.map(1001), 1)
        self.assertEqual(mapper.map(1003), 3)
        self.assertEqual(mapper.map(1004), 4)
        self.assertEqual(mapper.map(1010), 10)

    def test_wrap(self) -> None:
        mapper = TimestampMapper()
        self.assertEqual(mapper.map(4294967293), 0)
        self.assertEqual(mapper.map(4294967294), 1)
        self.assertEqual(mapper.map(4294967295), 2)
        self.assertEqual(mapper.map(0), 3)
        self.assertEqual(mapper.map(1), 4)

    def test_reordered(self) -> None:
        mapper = TimestampMapper()
        self.assertEqual(mapper.map(1000), 0)
        self.assertEqual(mapper.map(999), -1)
        self.assertEqual(mapper.map(1003), 3)
        self.assertEqual(mapper.map(1001), 1)
        self.assertEqual(mapper.map(1002), 2)

    def test_reordered_across_wrap(self) -> None:
        mapper = TimestampMapper()
        self.assertEqual(mapper.map(0xFFFFFFFC), 0)
        self.assertEqual(mapper.map(0xFFFFFFFE), 2)
        self.assertEqual(mapper.map(0xFFFFFFFD), 1)
        self.assertEqual(mapper.map(1), 5)
        self.assertEqual(mapper.map(0xFFFFFFFF), 3)
        self.assertEqual(mapper.map(0), 4)
        self.assertEqual(mapper.map(4), 8)
        self.assertEqual(mapper.map(2), 6)
