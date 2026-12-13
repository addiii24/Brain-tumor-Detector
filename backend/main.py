import base64
from pathlib import Path

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from inference import TumorPredictor, read_gray

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / 'best.pth'
THRESHOLD = 0.3
MAX_BYTES = 10 * 1024 * 1024

app = FastAPI(title='Brain Tumor API')
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        'http://localhost:5173', 'http://127.0.0.1:5173',
        'http://localhost:5174', 'http://127.0.0.1:5174',
        'http://localhost:3000',
    ],
    allow_methods=['*'],
    allow_headers=['*'],
)

predictor = TumorPredictor(str(MODEL_PATH), thr=THRESHOLD)


def to_data_url(img) -> str:
    ok, buf = cv2.imencode('.png', img)
    if not ok:
        raise HTTPException(500, 'Result image encode nahi hui')
    return 'data:image/png;base64,' + base64.b64encode(buf).decode()


@app.get('/health')
def health():
    return {'status': 'ok', 'threshold': THRESHOLD}


@app.post('/predict')
def predict(file: UploadFile = File(...)):
    if file.content_type not in ('image/png', 'image/jpeg'):
        raise HTTPException(400, 'Sirf PNG ya JPG upload karo')
    data = file.file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, 'File 10MB se badi hai')
    try:
        gray = read_gray(data)
    except ValueError as e:
        raise HTTPException(400, str(e))

    r = predictor.predict(gray)
    return {
        'tumor_found': r['tumor_found'],
        'tumor_type': r['tumor_type'],
        'type_confidence': r['type_confidence'],
        'type_probs': r['type_probs'],
        'circles': r['circles'],
        'overlay': to_data_url(r['overlay']),
        'disclaimer': 'Sirf educational/research use ke liye, medical diagnosis nahi.',
    }