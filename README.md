# Rain, Night, and Speed Limits

**Can simple machine learning keep up with Honda Sensing?**

YOLO finds US speed limit signs in two dashcam drives (day and night) recorded on a comma four. Each sign becomes a 26×32 grayscale crop. Four scikit-learn classifiers (kNN, decision tree, logistic regression and a small neural network) read the speed, and a majority vote over the sign's frames gives one answer per sign. We compare that with what Honda Sensing's dashboard showed. A rain drive was planned but not recorded.

## Results

YOLO on the 30 signs a person can see on both drives:

| | v1 day | v2 day | v1 night | v2 night |
|---|---|---|---|---|
| Spotted at least once | 30 | 30 | 17 | 30 |
| Spotted at least half the time | 30 | 30 | 4 | 23 |
| Average time spotted | 88% | 91% | 23% | 68% |

Signs read right, out of 30 (using YOLO v2's boxes):

| Reader | Day | Night |
|---|---|---|
| Honda Sensing | 30 | 29 |
| Neural network | 24 | 20 |
| Logistic regression | 24 | 15 |
| Decision tree | 24 | 12 |
| kNN | 15 | 8 |

The best possible for the classifiers is 26. Four of the 30 signs are 20 mph, and ARTS has no 20 mph signs to learn from.

**Answer:** Honda wins. The neural network comes closest.

![YOLO results](versions/v2/charts/yolo_results.png)
![Classifier results](versions/v2/charts/classification_results.png)

## Setup

Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

To train YOLO v2 (`2_yolo.ipynb`) and the classifiers (`3_classifiers.ipynb`), also run:

```bash
pip install --no-deps albumentations albucore
pip install scipy pydantic simsimd stringzilla
```

Training YOLO needs a GPU.

## Notebooks (run in order)

| Notebook | What it does |
|---|---|
| `1_data.ipynb` | Downloads ARTS (about 16 GB of disk space) and the two drive videos from Google Drive. Counts speed limit signs, and shows why we chose ARTS over Mapillary |
| `2_yolo.ipynb` | Builds the YOLO photos, trains v1 and v2, runs YOLO on the drives, makes the YOLO chart |
| `3_classifiers.ipynb` | Makes the crops, splits them by sign, trains the four classifiers, reads the drives, makes the classifier chart |
| `4_results.ipynb` | Honda Sensing vs. the classifiers table |

Cells keep their saved outputs. The slow steps (training, running YOLO on the drives) skip themselves when their saved results already exist.

The trained YOLO models (`versions/v1/model.pt`, `versions/v2/model.pt`) are in the repo, so YOLO doesn't need retraining. The classifiers file (`classifiers.joblib`, 67 MB) is not, so run `3_classifiers.ipynb` to rebuild it.

## Report and slides

The final report is [docs/report.pdf](docs/report.pdf) and the slides are [docs/slides.pdf](docs/slides.pdf). The slides' videos don't play in the PDF.

## Data

**ARTS (Automotive Repository of Traffic Signs)**: photos of US road signs from Vermont. Used for all training. [Project page](https://swshah.w3.uvm.edu/vail/datasets.php)

F. ALmutairy, T. Alshaabi, J. Nelson, S. Wshah, "ARTS: Automotive Repository of Traffic Signs for the United States," *IEEE Transactions on Intelligent Transportation Systems*, 22(1):457-465, 2021.

**Mapillary Traffic Sign Dataset**: only used for comparison (not for training). Needs a free account. C. Ertler et al., "The Mapillary Traffic Sign Dataset for Detection and Classification on a Global Scale," ECCV 2020.

**Drive data** (`data/drive/`): `signs.yaml` has hand-made labels for 36 signs, with GPS and when each is in view. Each drive folder has `road_gps.csv`, `road_honda.csv` (what Honda's dash showed) and `road_annotations.yaml`. `1_data.ipynb` downloads the videos. The drives are only for testing and are never trained on.

## Drive app

```bash
python tools/app.py            # pick a drive and a version
python tools/app.py day v2     # open one right away
```

It only views saved results, so run `2_yolo.ipynb` first. Clips need ffmpeg.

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
| G | Save a clip: press where it starts, and again where it ends |
| Esc | Cancel the label or clip |
| Drag the end of a sign | Change when it can be seen, on this drive only |
| Right-click a sign or bookmark | Change or delete it |
| Scroll on the timeline | Zoom in or out (sideways moves it) |

## Folders

| Folder | What's in it |
|---|---|
| `1_data` ... `4_results` | The notebooks |
| `docs` | The final report and slides |
| `versions/v1`, `versions/v2` | `training/` (training scores per epoch, left-out photos), `drives/` (YOLO boxes in `<drive>.csv`, classifier answers in `<drive>_speeds.csv`), `charts/` |
| `data/drive` | `signs.yaml`, plus GPS, Honda readings and annotations for each drive. The videos go here when `1_data.ipynb` downloads them |
| `tools` | `app.py` (viewer and label editor), `annotations.py` (makes the annotation and GPS files from comma logs), `cereal/` (log format), `fonts/` |

## Tools used

Ultralytics YOLO (yolo26n), scikit-learn, Albumentations, OpenCV, PyQt6, pandas, matplotlib.
