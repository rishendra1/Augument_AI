# DamagaAugumentAI — Vehicle Damage Detection with best.pt

Upload a car photo → (optional) change lighting, tilt, contrast and sharpness → your **custom YOLOv8 `best.pt`** model draws boxes around damage → the app lists every damaged part with confidence, area and severity → it estimates repair cost in **₹ or $**. Login, history and per-user data are kept.

## 1. Run in PyCharm (Windows)
Open the `AutoAssess_v9` folder (the one with `app.py`), then in the PyCharm Terminal:
```powershell
py -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000 , register, upload a photo. Later runs: activate the venv and `python app.py`.
Tests: `python -m pytest -q`

## 2. Optional: separate prediction API (FastAPI `/predict`)
Terminal 1: `python inference_api.py` (http://127.0.0.1:8000, docs at /docs)
Terminal 2:
```powershell
$env:AUTOASSESS_INFERENCE_URL="http://127.0.0.1:8000"
$env:AUTOASSESS_CONFIDENCE="0.25"
python app.py
```
The dashboard badge shows **Connected to best.pt (local)**, **Connected to best.pt API**, or offline. When offline, uploads are disabled — no fake results.
`POST /predict` (form field `file`, optional `conf`) returns `detections` (class_id, class_name, confidence, box [x1,y1,x2,y2]) and `annotated_image_base64`.

## 3. The model
- File: `models/best.pt` (your uploaded `best_2.pt`, unchanged; SHA-256 `3c3467ef…e269d95f`)
- YOLOv8s detection, 640 px, trained 50 epochs from yolov8s.pt
- Classes: Broken part, Corrosion, Cracked, Dent, Flaking, Missing part, Paint chip, Scratch
- Validation scores saved inside the checkpoint by training: precision 73.3%, recall 29.5%, mAP@0.50 32.8%, mAP@0.50:0.95 24.1%. These are the checkpoint's own validation results, not an independent DamagaAugumentAI re-evaluation. The model can still miss damage.
- Default confidence threshold 25% (changeable per upload on the dashboard).

## 4. Augmentation
Lighting presets (Night 0.45×, Overcast 0.8×, Normal, Sun glare 1.45×) or brightness slider, camera tilt −30°…+30°, contrast, sharpness. Applied on the server before detection. The result page shows **Original vs Augmented vs Detected**, each downloadable.

## 5. Severity and repair cost (rule-based, not AI-predicted)
- Severity from box share of the photo: < 2% Minor, 2–10% Moderate, ≥ 10% Severe.
- Cost per region = class base range × severity multiplier (Minor 1.0, Moderate 1.5, Severe 2.25). Total = sum of regions.
- Default base ranges (₹, illustrative): Broken part 5,000–25,000 · Corrosion 3,000–15,000 · Cracked 3,000–12,000 · Dent 2,000–8,000 · Flaking 1,500–6,000 · Missing part 6,000–30,000 · Paint chip 800–3,000 · Scratch 1,500–6,000.
- **Repair rates** page: edit every rate, multipliers, currency (₹/$) and ₹-per-$ rate per user. Old results keep their saved estimate.
- Disclaimer: rough AI-assisted estimate, not an official workshop or insurance quote.

## 6. Project layout
`app.py` · `inference_api.py` · `autoassess/` (auth, db, views, augment, repair_cost, detection_images, ml/detector.py) · `templates/` · `static/` · `models/` · `reports/best_metrics.json` · `repair_rates.json` · `tests/`

## 7. Limitations
Detects visible damage only; can miss or mislabel. No damage found ≠ undamaged. Severity is size-based, not depth. Cost ignores vehicle model, parts, labour, paint, taxes, hidden damage.
