# AutoAssess rules
- One detector only: models/best.pt (user-supplied YOLOv8s, 8 classes). Class order in models/best.json must match the checkpoint; the loader refuses a mismatch.
- Inference runs in-process by default; AUTOASSESS_INFERENCE_URL switches to inference_api.py. Both share run_yolo() so outputs are identical.
- Never show demo/fabricated detections when the model or API is unavailable — disable uploads and show the reason.
- Augmentation is applied on the server (autoassess/augment.py) before detection; boxes are in augmented-image coordinates.
- Repair cost is a rule-based calculator (base rate x size-based severity multiplier, per region), not a trained price model. Each analysis stores a snapshot of its estimate; user rate edits only affect new analyses.
- Reported model metrics come from the checkpoint's own training validation and must be labelled as such.
