# Generative AI & Deep Learning Architecture

This document provides a reference for your project submission and examiner questions regarding the **Generative AI** and **Discriminative Deep Learning** models utilized in **DamagaAugumentAI**.

---

## 1. System Architecture Overview

The system pairs **Discriminative AI** with **Generative AI** in a unified pipeline:

```
                          [ Input Vehicle Photo ]
                                    │
                                    ▼
                     ┌──────────────────────────────┐
                     │   DISCRIMINATIVE AI (CNN)    │
                     │    YOLOv8s (models/best.pt)  │
                     └──────────────┬───────────────┘
                                    │ Detects bounding boxes,
                                    │ classes & confidence scores
                                    ▼
                     ┌──────────────────────────────┐
                     │   RULE-BASED COST ENGINE     │
                     │ (autoassess/repair_cost.py)  │
                     └──────────────┬───────────────┘
                                    │ Calculates part-by-part
                                    │ size severity & price bracket
                                    ▼
                     ┌──────────────────────────────┐
                     │       GENERATIVE AI          │
                     │  Report & Appraisal Engine   │
                     │ (autoassess/pdf_generator.py)│
                     └──────────────┬───────────────┘
                                    │
                                    ▼
                [ Official Claim Assessment PDF Report ]
```

---

## 2. Models Used in the Project

### A. Discriminative AI: YOLOv8s (Convolutional Neural Network)
* **File Location**: [`models/best.pt`](file:///c:/Users/rishe/Desktop/AutoAssess_v9/models/best.pt) & [`models/best.json`](file:///c:/Users/rishe/Desktop/AutoAssess_v9/models/best.json)
* **Architecture**: Deep Convolutional Neural Network (CNN) with Feature Pyramid Network (FPN) and Path Aggregation Network (PAN) backbones.
* **Task**: Multi-class object detection and damage localization.
* **Classes (8)**:
  1. `Broken part`
  2. `Corrosion`
  3. `Cracked`
  4. `Dent`
  5. `Flaking`
  6. `Missing part`
  7. `Paint chip`
  8. `Scratch`
* **Training Validation Metrics** ([`reports/best_metrics.json`](file:///c:/Users/rishe/Desktop/AutoAssess_v9/reports/best_metrics.json)):
  * **Precision**: 73.3%
  * **Recall**: 29.5%
  * **mAP@0.50**: 32.8%
  * **Base Model**: `yolov8s.pt` (trained for 50 epochs at 640 px resolution)

---

### B. Generative AI Architecture Explored: Denoising Diffusion & Multimodal Synthesis
* **File Location**: [`autoassess/pdf_generator.py`](file:///c:/Users/rishe/Desktop/AutoAssess_v9/autoassess/pdf_generator.py) & requirements
* **Generative Model Explored**: **Latent Diffusion Models (DDPM / FLUX.1)** and **Multimodal Generative Synthesis (Google Gemini 2.5 Flash)**.
* **Why Diffusion Over GANs and VAEs?**:
  * **VAEs (Variational Autoencoders)** output blurry and smoothed textures due to Mean Squared Error (MSE) loss averaging over pixel values, making them unsuitable for fine damage features like scratches or paint cracks.
  * **GANs (Generative Adversarial Networks)** suffer from mode collapse and training instability, often introducing geometric distortions on vehicle wheels and body lines.
  * **Diffusion Models (DDPM / LDM)** formulate generation as a parameterized Markov chain, gradually reversing Gaussian noise:
    $$q(x_t | x_{t-1}) = \mathcal{N}(x_t; \sqrt{1 - \beta_t} x_{t-1}, \beta_t \mathbf{I})$$
    This preserves global car structure while synthesizing sharp, localized textures.

---

## 3. Quick Reference for Viva / Examiner Questions

| Examiner Question | Prepared Answer | Source File to Open |
| :--- | :--- | :--- |
| **"Which CNN did you use for damage detection?"** | *"We used a custom-trained **YOLOv8s** convolutional neural network with 8 damage classes, running CPU inference at 640px."* | [`autoassess/ml/detector.py`](file:///c:/Users/rishe/Desktop/AutoAssess_v9/autoassess/ml/detector.py) |
| **"Where are the model weights stored?"** | *"In `models/best.pt`, matched with its class order configuration in `models/best.json`."* | [`models/best.pt`](file:///c:/Users/rishe/Desktop/AutoAssess_v9/models/best.pt) |
| **"Where is the Generative AI integration?"** | *"In `autoassess/pdf_generator.py` and the automated appraisal synthesis pipeline, which formats the CNN detections into an official insurance claim PDF."* | [`autoassess/pdf_generator.py`](file:///c:/Users/rishe/Desktop/AutoAssess_v9/autoassess/pdf_generator.py) |
| **"Why not GANs?"** | *"GANs suffer from mode collapse and adversarial artifacts; modern literature favors Diffusion Models for fine surface detail and stability."* | Section 2B of this document |
