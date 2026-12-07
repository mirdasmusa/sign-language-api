# Sign Language to Text API (`sign-language-api`)

A production-ready REST API for real-time sign language action recognition, built with **FastAPI**, **MediaPipe Holistic**, **TensorFlow/Keras**, and **Docker**.

This project converts an end-to-end computer vision graduation project (originally developed as a Jupyter Notebook and awarded an **A / Excellent** grade) into a modular, containerized, and CI-tested inference service.

## Architecture & Model Overview

- **Keypoint Extraction:** Uses `MediaPipe Holistic` to extract **1,662 landmarks per frame**:
  - Pose: `33 × 4 = 132`
  - Face: `468 × 3 = 1,404`
  - Left Hand: `21 × 3 = 63`
  - Right Hand: `21 × 3 = 63`
- **Sequence Modeling:** A stacked **TensorFlow/Keras LSTM** network (`LSTM(64) -> LSTM(128) -> LSTM(64) -> Dense(64) -> Dense(32) -> Softmax(3)`) trained on `(30, 1662)` temporal sequences (`action.h5`).
- **Supported Classes:** `hello`, `thanks`, `iloveyou`

## Project Structure

```text
sign-language-api/
├── .github/
│   └── workflows/
│       └── ci.yml          # GitHub Actions CI pipeline (pytest)
├── app.py                  # FastAPI application & REST endpoints
├── model_service.py        # MediaPipe Holistic & Keras LSTM inference engine
├── test_api.py             # Automated unit & endpoint tests
├── action.h5               # Pre-trained Keras LSTM model weights
├── requirements.txt        # Python dependencies
├── Dockerfile              # Container image definition
└── README.md
```

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service and model readiness check |
| `GET` | `/metrics` | Basic inference counters and latency metrics |
| `POST` | `/predict-keypoints` | Predicts sign action from a `(30, 1662)` keypoint sequence JSON payload |
| `POST` | `/predict-video` | Accepts an uploaded video file, extracts Holistic keypoints, and returns predicted action + confidence |

## Quick Start

### 1. Local Setup

```bash
git clone https://github.com/mirdasmusa/sign-language-api.git
cd sign-language-api

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Run the API server:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Interactive API documentation will be available at `http://localhost:8000/docs`.

### 2. Run with Docker

```bash
docker build -t sign-language-api .
docker run -p 8000:8000 sign-language-api
```

### 3. Running Tests

```bash
pytest -v
```

Automated tests in `test_api.py` are also triggered automatically on every push and pull request via **GitHub Actions** (`.github/workflows/ci.yml`).

## Credits

Developed by **Mirdas Musa Omer**  
B.Sc. (Honours) in Electronic Systems Engineering — Bayan University  
[LinkedIn](https://www.linkedin.com/in/mrdas-musa-64771923b/)
