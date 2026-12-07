import os
import tempfile
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from model_service import ACTIONS, NUM_KEYPOINTS, SEQUENCE_LENGTH, SignLanguageModelService

app = FastAPI(
    title="Sign Language to Text API",
    description="Real-time sign language recognition using MediaPipe Holistic & TensorFlow LSTM.",
    version="1.0.0",
)

MODEL_PATH = os.getenv("MODEL_PATH", "action.h5")
service = SignLanguageModelService(model_path=MODEL_PATH)

metrics_state = {
    "total_requests": 0,
    "successful_predictions": 0,
    "failed_predictions": 0,
    "total_latency_ms": 0.0,
}


class KeypointsRequest(BaseModel):
    keypoints: List[List[float]] = Field(
        ...,
        description=f"Sequence of {SEQUENCE_LENGTH} frames, each with {NUM_KEYPOINTS} Holistic keypoints.",
    )


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": service.is_loaded,
        "actions": ACTIONS.tolist(),
    }


@app.get("/metrics")
def get_metrics():
    success = metrics_state["successful_predictions"]
    avg_latency = (
        round(metrics_state["total_latency_ms"] / success, 2) if success > 0 else 0.0
    )
    return {
        "total_requests": metrics_state["total_requests"],
        "successful_predictions": success,
        "failed_predictions": metrics_state["failed_predictions"],
        "avg_latency_ms": avg_latency,
    }


@app.post("/predict-keypoints")
def predict_keypoints(payload: KeypointsRequest):
    metrics_state["total_requests"] += 1
    try:
        result = service.predict_from_keypoints(payload.keypoints)
        metrics_state["successful_predictions"] += 1
        metrics_state["total_latency_ms"] += result.get("latency_ms", 0.0)
        return result
    except ValueError as exc:
        metrics_state["failed_predictions"] += 1
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        metrics_state["failed_predictions"] += 1
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/predict-video")
async def predict_video(file: UploadFile = File(...)):
    metrics_state["total_requests"] += 1
    suffix = os.path.splitext(file.filename or "video.mp4")[1] or ".mp4"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        result = service.predict_from_video(tmp_path)
        metrics_state["successful_predictions"] += 1
        metrics_state["total_latency_ms"] += result.get("latency_ms", 0.0)
        return result
    except ValueError as exc:
        metrics_state["failed_predictions"] += 1
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        metrics_state["failed_predictions"] += 1
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
