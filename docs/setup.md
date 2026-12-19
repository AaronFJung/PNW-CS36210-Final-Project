# Getting started

[← Back to the README](../README.md)

## Install

### Windows

```powershell
winget install Python.Python.3.12
winget install Gyan.FFmpeg
git clone https://github.com/AaronFJung/PNW-CS36210-Final-Project.git
cd PNW-CS36210-Final-Project
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch==2.16.0+cu132 torchvision==0.29.1+cu132 --index-url https://download.pytorch.org/whl/cu132 # NVIDIA GPU only
pip install -r requirements.txt
pip install --no-deps albumentations==2.0.8 albucore==0.0.24
```

### macOS

```bash
brew install python@3.12 ffmpeg
git clone https://github.com/AaronFJung/PNW-CS36210-Final-Project.git
cd PNW-CS36210-Final-Project
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps albumentations==2.0.8 albucore==0.0.24
```

## Run

```bash
jupyter notebook
```

Run `1_data.ipynb`, `2_yolo.ipynb`, `3_classifiers.ipynb` and `4_results.ipynb` in that order. The trained YOLO models are included, so YOLO doesn't retrain unless you delete `versions/*/model.pt`. Mapillary is optional: without it, `1_data.ipynb` skips its charts.

## Open the app

With the venv active, on Windows or macOS:

```bash
python tools/app.py
```