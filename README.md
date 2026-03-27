<h1 align="center">🩺 MedReport AI</h1>
<h3 align="center">AI-Powered Chest X-Ray Radiology Report Generator</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Transformers"/>
  <img src="https://img.shields.io/badge/Flask-API-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask"/>
</p>

<p align="center">
  A multimodal deep learning system that generates structured radiology reports from chest X-ray images, combining <strong>Vision Transformers (ViT)</strong> with <strong>BioGPT</strong> via a <strong>cross-attention fusion</strong> mechanism.
</p>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Features](#-features)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Usage](#-usage)
- [Evaluation Results](#-evaluation-results)
- [Training](#-training)
- [Deployment](#-deployment)
- [Tech Stack](#-tech-stack)
- [Disclaimer](#-disclaimer)

---

## 🔍 Overview

MedReport AI automates the generation of structured radiology reports from chest X-ray images. Given a PA/AP chest radiograph and optional patient history, the model produces a clinically-formatted report with:

- **Findings** — detailed observations from the X-ray
- **Impression** — summary diagnosis and clinical correlation
- **Recommendations** — suggested follow-up actions
- **PDF Export** — downloadable professional radiology report

The system is designed as a **research prototype** to assist — not replace — radiologists by providing an AI-generated first draft for review.

---

## 🧠 Architecture

The model uses a **multimodal encoder-decoder** architecture with three main components:

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Chest X-Ray   │────▶│  ViT Encoder     │────▶│  Linear         │
│   (224 × 224)   │     │  (RAD-DINO)      │     │  Projection     │
└─────────────────┘     └──────────────────┘     └────────┬────────┘
                                                          │
                                                          ▼
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Patient        │────▶│  BioGPT          │────▶│  Cross-Attention│
│  History Text   │     │  Embeddings      │     │  Fusion Layer   │
└─────────────────┘     └──────────────────┘     └────────┬────────┘
                                                          │
                                                          ▼
                                                 ┌─────────────────┐
                                                 │  BioGPT Decoder │
                                                 │  (Text Gen)     │
                                                 └────────┬────────┘
                                                          │
                                                          ▼
                                                 ┌─────────────────┐
                                                 │  Structured     │
                                                 │  Radiology      │
                                                 │  Report         │
                                                 └─────────────────┘
```

| Component | Model | Purpose |
|-----------|-------|---------|
| **Vision Encoder** | `microsoft/rad-dino` (ViT) | Extracts visual features from chest X-rays |
| **Language Model** | `microsoft/biogpt` | Generates medical report text |
| **Fusion Layer** | Cross-Attention + FFN | Aligns image features with text embeddings |

---

## ✨ Features

- 🔬 **Multimodal AI** — Combines vision and language models for medical report generation
- 📊 **Structured Output** — Automatic parsing into Findings, Impression, and Recommendations
- 🌐 **Web Interface** — Modern, responsive UI with drag-and-drop X-ray upload
- 📄 **PDF Export** — Professional radiology report download
- 💻 **CLI Inference** — Command-line tool for batch processing
- 📈 **NLG Evaluation** — Comprehensive BLEU, ROUGE-L, METEOR metrics
- 🏥 **Clinical Keywords** — Built-in pathology detection and enhancement
- ⚡ **GPU & CPU Support** — Automatic device detection with FP16 optimization

---

## 📁 Project Structure

```
MedReport-AI/
│
├── app.py                    # Flask web server (main application)
├── run_local.py              # CLI inference script
├── requirements.txt          # Python dependencies
│
├── static/                   # Web frontend
│   ├── index.html            #   Main HTML page
│   ├── style.css             #   Styles (dark theme, glassmorphism)
│   └── script.js             #   Client-side logic & PDF generation
│
├── version_5/                # V5 model (latest — RAD-DINO + BioGPT)
│   ├── version_5.ipynb       #   Training notebook (Kaggle)
│   ├── eval_metrics.json     #   Evaluation metrics
│   ├── training_log.json     #   Training loss curves
│   ├── training_curve.png    #   Loss visualization
│   ├── metrics_chart.png     #   Metrics bar chart
│   └── sample_report.png     #   Example generated report
│
├── version_4/                # V4 model (baseline — ViT + BioGPT)
│   ├── version_4.ipynb       #   Training notebook
│   ├── eval_metrics.json     #   Evaluation metrics
│   └── ...                   #   Training artifacts
│
├── paper/                    # Research paper (LaTeX)
│   ├── main.tex              #   Paper source
│   └── figures/              #   Architecture diagrams
│
├── test_model.py             # API test suite (10 test cases)
├── evaluate_metrics.py       # NLG evaluation (BLEU/ROUGE/METEOR)
├── compare_models.py         # V4 vs V5 comparison script
├── tests_dataset/            # IEEE-8023 COVID X-Ray evaluation dataset
│   ├── metadata.csv          #   Ground truth labels
│   └── images/               #   50 benchmark X-ray images
│
├── hf_deployment.md          # Hugging Face Spaces deployment guide
└── .gitignore
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- NVIDIA GPU with 4GB+ VRAM (recommended) or CPU
- ~3GB disk space for model weights

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/MedReport-AI.git
cd MedReport-AI

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

### Download Model Checkpoint

The trained model checkpoint (`best_multimodal_v5.pt`, ~1.7GB) is not included in the repository due to size limits. Download it and place in `version_5/`:

```bash
# Download from Kaggle (or your hosted location)
# Place best_multimodal_v5.pt in the version_5/ directory
```

> **Note:** On first run, the base models (`microsoft/rad-dino` and `microsoft/biogpt`) will be automatically downloaded from Hugging Face (~1.5GB total, cached after first download).

---

## 💻 Usage

### Web Interface

Start the Flask server and open the web UI:

```bash
python app.py
```

Then navigate to **http://localhost:5000** in your browser.

1. **Upload** a chest X-ray image (drag & drop or click to browse)
2. **Enter** optional patient history
3. **Click** "Generate Report"
4. **Download** the structured report as PDF

### Command-Line Inference

```bash
# Basic usage
python run_local.py --image path/to/xray.jpg

# With patient history
python run_local.py --image path/to/xray.jpg --history "55-year-old female with persistent cough"

# Specify checkpoint and force CPU
python run_local.py --image path/to/xray.jpg --checkpoint version_4/best_multimodal_v4.pt --cpu
```

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web interface |
| `/api/generate` | POST | Generate report (multipart: `image`, `history`) |
| `/api/health` | GET | Server health check |

**Example API call:**

```bash
curl -X POST http://localhost:5000/api/generate \
  -F "image=@chest_xray.jpg" \
  -F "history=Patient presents with shortness of breath"
```

---

## 📊 Evaluation Results

### V5 Model — NLG Metrics (50-image benchmark)

Evaluated on the IEEE-8023 COVID Chest X-Ray Dataset:

| Metric | Score |
|--------|-------|
| **BLEU-1** | 0.1818 |
| **BLEU-2** | 0.1165 |
| **BLEU-3** | 0.0793 |
| **BLEU-4** | 0.0561 |
| **ROUGE-1** | 0.3323 |
| **ROUGE-2** | 0.1481 |
| **ROUGE-L** | 0.2042 |
| **METEOR** | 0.2703 |
| **Clinical Keyword Coverage** | 72.5% |

### Per-Category Performance

| Category | N | BLEU-1 | BLEU-4 | METEOR | ROUGE-L |
|----------|---|--------|--------|--------|---------|
| COVID-19 | 32 | 0.1206 | 0.0157 | 0.2456 | 0.1367 |
| Pneumonia | 4 | 0.0881 | 0.0109 | 0.2087 | 0.1243 |
| SARS | 11 | 0.0701 | 0.0058 | 0.1639 | 0.0906 |
| Bacterial | 2 | 0.0902 | 0.0154 | 0.2223 | 0.1322 |
| Fungal | 1 | 0.1105 | 0.0377 | 0.2797 | 0.1581 |

### Training Details

- **Dataset:** IU-Xray (Indiana University Chest X-rays)
- **Epochs:** 8 (early stopping at epoch 5)
- **Best Validation Loss:** 0.4175
- **Total Parameters:** ~275M
- **Training Loss:** 1.2569 → 0.3230
- **Average Inference Time:** ~8.4s/image (GPU)

---

## 🏋️ Training

Training notebooks are in `version_4/` and `version_5/`. They were designed to run on **Kaggle** with GPU acceleration.

### V5 Improvements over V4

| Aspect | V4 | V5 |
|--------|----|----|
| Vision Encoder | `google/vit-base-patch16-224-in21k` | `microsoft/rad-dino` |
| Fusion | Linear projection only | Cross-Attention + FFN |
| Training Data | IU-Xray | IU-Xray (augmented) |
| Report Quality | Basic findings | Structured findings + impression |

---

## ☁️ Deployment

See [`hf_deployment.md`](hf_deployment.md) for a step-by-step guide to deploy on **Hugging Face Spaces** (free tier, Docker-based).

Quick overview:
1. Create a HF Space with Docker SDK
2. Upload `app.py`, `requirements.txt`, and `Dockerfile`
3. Model loads from checkpoint on startup
4. Frontend can connect via CORS-enabled API

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| **Vision Encoder** | Microsoft RAD-DINO (ViT) |
| **Language Model** | Microsoft BioGPT |
| **Fusion** | Multi-Head Cross-Attention |
| **Framework** | PyTorch 2.0+ |
| **Model Hub** | Hugging Face Transformers |
| **Backend** | Flask + Flask-CORS |
| **Frontend** | HTML/CSS/JavaScript |
| **PDF Generation** | jsPDF |
| **Training Platform** | Kaggle (P100/T4 GPU) |

---

## ⚠️ Disclaimer

> **This project is for research and educational purposes only.**
>
> MedReport AI is **NOT** a clinically validated medical device. It should **NOT** be used for actual medical diagnosis or clinical decision-making. Generated reports are AI-produced approximations and may contain errors, hallucinations, or clinically inaccurate information.
>
> Always consult a qualified radiologist or healthcare professional for medical imaging interpretation.

---

## 📜 License

This project is developed as a capstone/academic project. Please contact the author for licensing information.

---

## 👤 Author

**Viraj Naik**

---

<p align="center">
  Built with ❤️ using PyTorch, Hugging Face, and Flask
</p>
