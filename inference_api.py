"""Standalone FastAPI inference service for best.pt.

Run:   python inference_api.py            (listens on http://127.0.0.1:8000)
Use:   set AUTOASSESS_INFERENCE_URL=http://127.0.0.1:8000 before `python app.py`.
POST /predict  (multipart field "file", optional form field "conf")
  -> {"model", "detections":[{"class_id","class_name","confidence","box":[x1,y1,x2,y2]}],
      "annotated_image_base64": "<jpeg>"}
"""
import base64
import io
import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

from autoassess.ml.detector import run_yolo

WEIGHTS = Path(os.environ.get("AUTOASSESS_WEIGHTS", Path(__file__).parent / "models" / "best.pt"))
model = YOLO(str(WEIGHTS))
CLASSES = [model.names[i] for i in sorted(model.names)]
app = FastAPI(title="DamagaAugumentAI best.pt inference API")


@app.get("/health")
def health():
    return {"model_loaded": True, "model": WEIGHTS.name, "classes": CLASSES}


@app.post("/predict")
async def predict(file: UploadFile = File(...), conf: float = Form(0.25)):
    data = await file.read()
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(413, "Image larger than 10 MB.")
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Not a valid image.")
    conf = min(max(conf, 0.01), 0.95)
    dets = run_yolo(model, image, 640, conf, 0.45, 30)
    plotted = model.predict(image, conf=conf, imgsz=640, device="cpu", verbose=False)[0].plot()[:, :, ::-1]
    buf = io.BytesIO(); Image.fromarray(plotted).save(buf, "JPEG", quality=88)
    return {"model": WEIGHTS.name, "confidence_threshold": conf,
            "detections": [{"class_id": CLASSES.index(d["label"]), "class_name": d["label"],
                            "confidence": d["confidence"], "box": d["box"]} for d in dets],
            "annotated_image_base64": base64.b64encode(buf.getvalue()).decode()}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
