"""Every frame sampling strategy must return RGB frames. Runs on CPU, without installing vLLM."""
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

VIDEO_PY = Path(__file__).parents[1] / "vllm" / "vllm" / "assets" / "video.py"


def load_video_module():
    """Load video.py on its own, with small stand-ins for the parts of vLLM it imports."""
    def uniform(frames, num_frames):
        if num_frames == -1:
            return frames
        return frames[np.linspace(0, len(frames) - 1, num_frames, dtype=int)]

    stubs = {name: types.ModuleType(name)
             for name in ("vllm", "vllm.assets", "vllm.assets.base", "vllm.multimodal", "vllm.multimodal.video")}
    stubs["vllm"].__path__ = stubs["vllm.assets"].__path__ = stubs["vllm.multimodal"].__path__ = []
    stubs["vllm.assets.base"].get_cache_dir = Path
    stubs["vllm.multimodal.video"].sample_frames_from_video = uniform
    spec = importlib.util.spec_from_file_location("vllm.assets.video", VIDEO_PY)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {**stubs, "vllm.assets.video": module}):
        spec.loader.exec_module(module)
    return module


video = load_video_module()


class RGBFramesTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.path = str(Path(tmp.name) / "red.mp4")
        # A red video with a moving white square, so the motion and sharpness strategies select frames.
        writer = cv2.VideoWriter(cls.path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (128, 96))
        for i in range(40):
            frame = np.full((96, 128, 3), (0, 0, 255), np.uint8)  # OpenCV writes BGR
            frame[40:70, 2 * i:2 * i + 30] = 255
            writer.write(frame)
        writer.release()

    def assert_red(self, frames):
        self.assertGreater(len(frames), 0)
        red, _, blue = np.asarray(frames)[:, :20].reshape(-1, 3).mean(axis=0)
        self.assertGreater(red, 200)
        self.assertLess(blue, 50)

    def test_strategies_return_rgb(self):
        strategies = {
            "baseline": lambda: video.video_to_ndarrays(self.path, 4),
            "uniform": lambda: video._read_and_uniformly_sample_frames(self.path, 4),
            "all_frames": lambda: video.video_to_ndarrays_all_frames(self.path),
            "fixed_rate": lambda: video.video_to_ndarrays_fixed_rate_sampling(self.path, 1.0),
            "motion": lambda: video.sample_frames_by_motion(self.path, 4, motion_threshold=0.01),
            "sharpness": lambda: video.sample_frames_by_sharpness(self.path, 4, sharpness_threshold=1.0),
            "scene_change": lambda: video.sample_frames_by_scene_change_open_cv_version(self.path, max_frames=4),
            "scene_change_decord": lambda: video.sample_frames_by_scene_change_decord_version(
                self.path, max_frames=4)[0],
            "pil_images": lambda: [np.asarray(im) for im in video.video_to_pil_images_list(self.path, 4)],
        }
        for name, sample in strategies.items():
            with self.subTest(strategy=name):
                self.assert_red(sample())

    def test_frames_cached_before_the_colour_fix_are_not_reused(self):
        old_name = "red_uniform_max_frames_4.npy"
        with mock.patch("os.makedirs"), mock.patch("numpy.save"), \
                mock.patch("os.path.exists", lambda p: str(p).endswith(old_name)), \
                mock.patch("numpy.load", return_value=np.zeros((4, 96, 128, 3), np.uint8)):
            self.assert_red(video.video_to_ndarrays_clever_sample(self.path, "uniform", {"max_frames": 4}))


if __name__ == "__main__":
    unittest.main()
