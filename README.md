# 🛡️ SentinelVision — Face Anti-Spoofing Dashboard

Real-time liveness detection powered by a **YOLO + Moondream** hybrid pipeline, served through a Streamlit dashboard.

## Quick Start

```bash
# 1. Clone & enter
git clone https://github.com/<your-org>/SentinelVision.git
cd SentinelVision

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Drop model weights into models/
#    - yolo_face.pt   (YOLOv8 face + phone-edge detector)

# 5. Launch
streamlit run streamlit_app.py
```

## Architecture

| Component | Role |
|---|---|
| **YOLOv8** | Face detection + "Phone Edge" spoof indicator |
| **Moondream** | VLM reasoning — Moiré patterns & specular reflections |
| **Streamlit** | Interactive dashboard UI |
| **Plotly** | Color-coded liveness gauge |

### Liveness Score Formula

```
S_total = (0.4 × YOLO_Conf) + (0.6 × Moondream_Reasoning)
```

## Project Structure

```
SentinelVision/
├── .github/workflows/ci.yml
├── notebooks/
├── data/sample/
├── models/          ← drop weights here
├── src/
│   └── liveness_engine.py
├── streamlit_app.py
├── requirements.txt
└── README.md
```

## Team

- **Esteban** — YOLO training & weights
- **David** — Moondream fine-tuning & reasoning prompts
