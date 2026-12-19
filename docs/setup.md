# Setup

[← Back to the README](../README.md) · [Overview](overview.md)

## 1. Install

Python 3.12. You also need [ffmpeg](https://ffmpeg.org/) for the drive app's clips:

```bash
winget install ffmpeg          # Windows
brew install ffmpeg            # macOS
sudo apt install ffmpeg        # Debian / Ubuntu
```

Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132   # with an NVIDIA GPU, before the rest
pip install -r requirements.txt
pip install --no-deps albumentations==2.0.8 albucore==0.0.24
```

macOS / Linux:

```bash
python3 -m venv .venv          # Debian / Ubuntu: first run sudo apt install python3.12-venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu    # Linux without an NVIDIA GPU, before the rest (saves about 5 GB)
pip install -r requirements.txt
pip install --no-deps albumentations==2.0.8 albucore==0.0.24
```

- **The last line** is needed for `2_yolo.ipynb` and `3_classifiers.ipynb`. Keep the versions as they are: a newer albucore fails with `No module named 'numkong'`. `--no-deps` stops them from adding a second copy of OpenCV.
- **On Windows**, pip's own torch can't use the GPU, so the first pip line installs the CUDA build. Pick the CUDA version that matches your driver on [pytorch.org](https://pytorch.org/get-started/locally/). To check that it worked, run `python -c "import torch; print(torch.cuda.is_available())"`. It should print `True`.
- **`pip check`** says albumentations and albucore need `opencv-python-headless`. You can ignore that: `opencv-python` gives them the same `cv2`.

## 2. Run the notebooks, in order

Start Jupyter with `jupyter lab`.

| Notebook | What it does |
|---|---|
| `1_data.ipynb` | Downloads ARTS (about 16 GB of disk space) and the two drive videos from Google Drive. Counts speed limit signs, and shows why we chose ARTS over Mapillary |
| `2_yolo.ipynb` | Builds the YOLO photos, trains v1 and v2, runs YOLO on the drives, makes the YOLO chart |
| `3_classifiers.ipynb` | Makes the crops, splits them by sign, trains the four classifiers, reads the drives, makes the classifier chart |
| `4_results.ipynb` | Honda Sensing vs. the classifiers table |

- **Saved outputs:** cells keep their saved outputs.
- **YOLO models:** the trained models (`versions/v1/model.pt`, `versions/v2/model.pt`) are in the repo, so YOLO doesn't need retraining. To retrain a version, delete its `versions/vN/model.pt` and `versions/vN/training/training.*` first.
- **Classifiers:** their file (`versions/v2/classifiers.joblib`, 67 MB) isn't in the repo, so run `3_classifiers.ipynb` to rebuild it.
- **Mapillary** is optional. To run its comparison in `1_data.ipynb`:
  1. Sign in at [mapillary.com/dataset/trafficsign](https://www.mapillary.com/dataset/trafficsign).
  2. Download `mtsd_fully_annotated_annotation.zip`.
  3. Unzip it into `data/mtsd_fully_annotated_annotation/`.

### Hardware

Running the notebooks with the saved models works on any computer. Retraining YOLO needs an NVIDIA GPU. We trained on a laptop with an RTX 4070 Laptop GPU (8 GB) and 32 GB of RAM. The notebooks use `imgsz=1280, batch=8`. Without a GPU, training at that size ran out of memory on a 16 GB machine within 2 minutes. If yours runs out of memory, lower `batch`.

## 3. Watch the drives in the app

```bash
python tools/app.py            # pick a drive and a version
python tools/app.py day v2     # open one right away
```

The app only views saved results, so run `2_yolo.ipynb` first.

| Control | What it does |
|---|---|
| Space | Play or pause |
| Left / Right | Previous or next event |
| Shift + Left / Right | Back or forward 3 seconds |
| C / H | Go to the sign in the picture / Honda Sensing's latest reading |
| V | Change version |
| R, or the eye | Show or hide the classifier results (hidden at first) |
| F, or the magnifying glass | Type a sign ID and press Enter to go to that sign |
| S | Label a real sign: press when you can first see it, and again when it's gone |
| G | Save a clip (needs ffmpeg): press where it starts, and again where it ends. Turn on "Include controls" to also record the buttons under the timeline |
| Esc | Cancel the label or clip |
| Drag the end of a sign | Change when it can be seen, on this drive only |
| Right-click a sign or bookmark | Change or delete it |
| Scroll on the timeline | Zoom in or out (sideways moves it) |
