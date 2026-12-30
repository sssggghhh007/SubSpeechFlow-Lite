import sys
import unittest
from fractions import Fraction
from unittest.mock import MagicMock, patch

from lite.video import _hardware, batches


class Packet(bytes):
    time_base = Fraction(1, 1000)

    def __new__(cls, data, pts):
        return super().__new__(cls, data)

    def __init__(self, data, pts):
        self.pts = pts
        self.size = len(data)


class VideoClockTests(unittest.TestCase):
    def test_source_pts_and_odd_crop(self):
        av = MagicMock()
        packets = [Packet(bytes(range(24)), pts) for pts in (0, 133, 267, 533)]
        packets.append(Packet(b"", None))
        av.open.return_value.__enter__.return_value.demux.return_value = packets
        with patch.dict(sys.modules, {"av": av}), patch("lite.video.subprocess.Popen") as spawn:
            spawn.return_value.wait.return_value = 0
            frames = list(_hardware("test", (1, 1, 4, 4), 8, "vp9", "ffmpeg"))
            args = spawn.call_args.args[0]
            self.assertNotIn("fps=", args[args.index("-vf")+1])
            self.assertEqual(args[args.index("-fps_mode")+1], "passthrough")
        self.assertEqual([t for t, _ in frames], [0, .133, .267, .533])
        self.assertEqual(frames[1][1].tolist(), [[5,6,7],[9,10,11],[13,14,15]])

    def test_bad_first_packet_uses_software(self):
        av = MagicMock()
        av.open.return_value.__enter__.return_value.demux.return_value = [Packet(b"x", 0)]
        stats = {}
        with patch.dict(sys.modules, {"av": av}), patch("lite.video.subprocess.Popen"), \
             patch("lite.video._software", return_value=iter([(0.133, "frame")])):
            result = list(batches("test", (0,0,4,4), 8, "h264", "ffmpeg", stats))
        self.assertEqual(result, [[(.133, "frame")]])
        self.assertEqual(stats["decoder"], "av")
