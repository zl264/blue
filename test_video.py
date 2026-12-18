import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe
from benchmark import scene, verify
from save_video import save_video


class TestVideo(unittest.TestCase):
    def test_bfloat_views(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        from save_video import _stream
        rgb = torch.from_numpy(scene(5, 720)).bfloat16()
        planar = rgb.permute(3,0,1,2).contiguous()
        for mode in ("sdr", "pq"):
            def collect(x, chw):
                out = []
                _stream(x, lambda b: out.append(b.copy()), mode, chw, 1280, 720, 2, (0,1))
                return np.stack(out)
            ref = collect(rgb.float(), False)
            for frames, chw in [(rgb.permute(0,3,1,2), True),
                                (planar.transpose(0,1), True),
                                (planar.permute(1,2,3,0), False)]:
                np.testing.assert_array_equal(collect(frames, chw), ref)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "样片.mp4"

    def test_signed_tensor(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        frames = scene(61, 1080, "float16", True)
        tensor = torch.from_numpy(frames).mul(2).sub(1)
        for mode in ("sdr", "pq", "hlg"):
            save_video(tensor, self.path, mode=mode, value_range=(-1,1))
            result = save_video(tensor, self.path, mode=mode, value_range=(-1,1))
            psnr = verify(self.path, frames, mode, True)
            print(mode, result, psnr, flush=True)
            self.assertGreater(psnr.min(), 40)

    def test_rate(self):
        for mode in ("sdr", "pq"):
            save_video(scene(12,360), self.path, mode=mode, fps="24000/1001")
            result = subprocess.run([get_ffmpeg_exe(), "-hide_banner", "-i", str(self.path),
                                     "-f", "null", "-"], capture_output=True, check=True)
            self.assertIn(b"23.98 fps", result.stderr)

    def test_invalid_shape(self):
        with self.assertRaises(ValueError):
            save_video(np.zeros((61,3,3,3), "f"), self.path)
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
