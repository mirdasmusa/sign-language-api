import os
import time
from typing import Dict, List, Optional

import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.layers import LSTM
from tensorflow.keras.models import load_model

ACTIONS = np.array(["hello", "thanks", "iloveyou"])
SEQUENCE_LENGTH = 30
NUM_KEYPOINTS = 1662


class CompatLSTM(LSTM):
    """Strip legacy Keras 2 arguments (e.g. time_major) when loading older .h5 models in Keras 3."""

    def __init__(self, *args, **kwargs):
        kwargs.pop("time_major", None)
        super().__init__(*args, **kwargs)


def extract_keypoints(results) -> np.ndarray:
    """Extract 1,662 Holistic keypoints (pose, face, left hand, right hand) per frame."""
    pose = (
        np.array(
            [
                [res.x, res.y, res.z, res.visibility]
                for res in results.pose_landmarks.landmark
            ]
        ).flatten()
        if results.pose_landmarks
        else np.zeros(33 * 4)
    )
    face = (
        np.array(
            [[res.x, res.y, res.z] for res in results.face_landmarks.landmark]
        ).flatten()
        if results.face_landmarks
        else np.zeros(468 * 3)
    )
    lh = (
        np.array(
            [[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]
        ).flatten()
        if results.left_hand_landmarks
        else np.zeros(21 * 3)
    )
    rh = (
        np.array(
            [[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]
        ).flatten()
        if results.right_hand_landmarks
        else np.zeros(21 * 3)
    )
    return np.concatenate([pose, face, lh, rh])


class SignLanguageModelService:
    def __init__(self, model_path: str = "action.h5"):
        self.model_path = model_path
        self.model = None
        if os.path.exists(self.model_path):
            self.model = load_model(
                self.model_path,
                custom_objects={"LSTM": CompatLSTM},
                compile=False,
            )

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def predict_from_keypoints(self, sequence: List[List[float]]) -> Dict:
        if self.model is None:
            raise RuntimeError(
                f"Model weights not found at '{self.model_path}'. Place action.h5 in the project root."
            )

        arr = np.asarray(sequence, dtype=np.float32)
        if arr.shape != (SEQUENCE_LENGTH, NUM_KEYPOINTS):
            raise ValueError(
                f"Expected shape ({SEQUENCE_LENGTH}, {NUM_KEYPOINTS}), got {arr.shape}."
            )

        start = time.perf_counter()
        probs = self.model.predict(np.expand_dims(arr, axis=0), verbose=0)[0]
        latency_ms = (time.perf_counter() - start) * 1000.0

        best_idx = int(np.argmax(probs))
        return {
            "action": str(ACTIONS[best_idx]),
            "confidence": float(probs[best_idx]),
            "probabilities": {
                str(label): float(prob) for label, prob in zip(ACTIONS, probs)
            },
            "latency_ms": round(latency_ms, 2),
        }

    def predict_from_video(self, video_path: str) -> Dict:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("Could not open uploaded video file.")

        sequence: List[np.ndarray] = []
        mp_holistic = mp.solutions.holistic

        try:
            with mp_holistic.Holistic(
                min_detection_confidence=0.5, min_tracking_confidence=0.5
            ) as holistic:
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image.flags.writeable = False
                    results = holistic.process(image)
                    keypoints = extract_keypoints(results)
                    sequence.append(keypoints)
        finally:
            cap.release()

        if len(sequence) == 0:
            raise ValueError("No frames could be read from the video.")

        # Pad or take the latest 30 frames
        if len(sequence) < SEQUENCE_LENGTH:
            pad_count = SEQUENCE_LENGTH - len(sequence)
            sequence.extend([np.zeros(NUM_KEYPOINTS)] * pad_count)
        else:
            sequence = sequence[-SEQUENCE_LENGTH:]

        return self.predict_from_keypoints([kp.tolist() for kp in sequence])
