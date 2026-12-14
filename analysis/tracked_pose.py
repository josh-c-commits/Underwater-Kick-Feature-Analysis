"""Run the landmark network inside a MediaPipe Pose .task on a tracked swimmer."""

from __future__ import annotations

from types import SimpleNamespace
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np
from scipy.special import expit

from .landmarks import NUM_LANDMARKS


class TrackedPose:
    """One CPU interpreter per video. The caller supplies upright, square crops."""

    def __init__(self, model_path: str, min_presence: float, include_world: bool):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError as exc:
            raise RuntimeError(
                "Tracked pose requires ai-edge-litert. Run uv sync with Python 3.11."
            ) from exc

        try:
            with ZipFile(model_path) as bundle:
                model = bundle.read("pose_landmarks_detector.tflite")
        except (BadZipFile, KeyError) as exc:
            raise ValueError("Expected a Pose Landmarker .task containing pose_landmarks_detector.tflite.") from exc

        self.interpreter = Interpreter(model_content=model, num_threads=2)
        self.interpreter.allocate_tensors()
        inputs = self.interpreter.get_input_details()
        if (len(inputs) != 1 or tuple(inputs[0]["shape"]) != (1, 256, 256, 3)
                or inputs[0]["dtype"] != np.float32):
            raise ValueError("Expected the Pose Landmarker 256 × 256 RGB float input.")
        self.input_index = inputs[0]["index"]
        # Identify tensors by shape. Output order varies between model exports.
        outputs = {tuple(d["shape"]): d["index"] for d in self.interpreter.get_output_details()
                   if d["dtype"] == np.float32}
        try:
            self.landmark_index = outputs[1, 39 * 5]
            self.presence_index = outputs[1, 1]
            self.world_index = outputs[1, 39 * 3] if include_world else None
        except KeyError as exc:
            raise ValueError("Unexpected Pose Landmarker output tensors in the .task file.") from exc
        self.min_presence = min_presence

    def infer_raw(self, rgb: np.ndarray):
        """One invocation, with no presence or visibility filtering."""

        image = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
        self.interpreter.set_tensor(self.input_index, image[None].astype(np.float32) / 255.0)
        self.interpreter.invoke()
        get = self.interpreter.get_tensor
        score = get(self.presence_index).item()
        raw = get(self.landmark_index).reshape(39, 5)
        world = get(self.world_index).reshape(39, 3) if self.world_index is not None else None
        return score, raw, world

    @staticmethod
    def landmarks(raw):
        # The final six points are internal to the model. Its pose score is a
        # probability, whereas each joint's visibility is a logit.
        raw = raw[:NUM_LANDMARKS]
        return [SimpleNamespace(x=x, y=y, z=z, visibility=v)
                for (x, y, z), v in zip(raw[:, :3].astype(float) / 256, expit(raw[:, 3].astype(float)))]

    def detect(self, rgb: np.ndarray):
        score, raw, world = self.infer_raw(rgb)
        if not np.isfinite(score) or score < self.min_presence:
            return [], []
        pose = self.landmarks(raw)
        worlds = []
        if world is not None:
            xyz = world[:NUM_LANDMARKS]
            worlds.append([SimpleNamespace(x=x, y=y, z=z) for x, y, z in xyz])
        return [pose], worlds
