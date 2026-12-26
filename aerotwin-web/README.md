# AeroTwin — Edge Turbofan RUL Prognostics

**AeroTwin** is a hardware-aware, zero-cloud predictive maintenance system for aircraft turbofan engines. It combines a 2-tier unrolled GRU backbone, Temporal Attention (Explainable AI), and Monte Carlo Dropout uncertainty quantification, compiled for sub-millisecond edge inference.

## Key Highlights
- **Validation MAE:** 2.84 cycles ($R^2 = 0.9869$) on NASA C-MAPSS FD001
- **Blind Test (100 unseen engines):** 14.44 cycles MAE, **96.00% accuracy** on critical failure-gating ($\text{RUL} \le 30$ cycles), **0.9983 AUC-ROC**
- **Edge Deployment:** 426.5 KB / 459.7 KB TFLite footprint, **0.589 ms** inference latency
- **Live Web Dashboard:** Real-time Flight Replay (`Cycle 1 → 192`), 95% Bayesian confidence intervals, Temporal Attention saliency, and CSV/JSON `50×17` upload

## Run Locally
```bash
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```
Open `http://localhost:8000` in your browser.

## Deploy on Render
1. Push this `aerotwin-web` folder to a GitHub repository.
2. In **Render**, click **New + → Web Service** and connect your repository (Render auto-detects `render.yaml`).
3. Click **Deploy Web Service**.

## Using Your Trained Model Weights
Place `rul_model.tflite` or `best_model.keras` inside a `models/` folder (and add `tensorflow-cpu` to `requirements.txt` if deploying with TensorFlow). Without a model file, the app runs a built-in physics-informed emulator for instant live demos.
