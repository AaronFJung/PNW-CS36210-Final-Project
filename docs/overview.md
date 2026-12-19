# Overview

[← Back to the README](../README.md) · [Setup](setup.md)

The full write-up is in the [report](report.pdf).

## The pipeline

1. **Find the signs.** YOLO (yolo26n, fine-tuned on ARTS) finds US speed limit signs in every frame of two dashcam drives recorded on a comma four: one in the day and one at night.
2. **Crop them.** Each sign becomes a 26×32 grayscale crop.
3. **Read the speed.** Four scikit-learn classifiers read it from the crop: kNN, a decision tree, logistic regression and a small neural network.
4. **Vote.** A majority vote over the sign's frames gives one answer per sign.
5. **Compare.** We check that answer against what Honda Sensing's dashboard showed. A rain drive was planned but not recorded.

There are two YOLO versions. **v1** trains on the ARTS photos that have speed limit signs. **v2** adds photos of signs that look like speed limits, and makes some training photos darker, blurrier, grainier or blockier, so it can find signs at night.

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

![YOLO results](../versions/v2/charts/yolo_results.png)
![Classifier results](../versions/v2/charts/classification_results.png)

## Data

**ARTS (Automotive Repository of Traffic Signs)**: photos of US road signs from Vermont, used for all training. [Project page](https://swshah.w3.uvm.edu/vail/datasets.php)

F. ALmutairy, T. Alshaabi, J. Nelson, S. Wshah, "ARTS: Automotive Repository of Traffic Signs for the United States," *IEEE Transactions on Intelligent Transportation Systems*, 22(1):457-465, 2021.

**Mapillary Traffic Sign Dataset**: only used for comparison (not for training). Its labels need a free account (see [Setup](setup.md)).

C. Ertler et al., "The Mapillary Traffic Sign Dataset for Detection and Classification on a Global Scale," ECCV 2020.

**Drive data** (`data/drive/`):
- `signs.yaml` has hand-made labels for 36 signs, with each sign's GPS position and when it's in view.
- Each drive folder has `road_gps.csv`, `road_honda.csv` (what Honda's dash showed) and `road_annotations.yaml`.
- `1_data.ipynb` downloads the videos. The drives are only for testing and are never trained on.

## Folders

| Folder | What's in it |
|---|---|
| `1_data` ... `4_results` | The notebooks |
| `docs` | This overview, the setup guide, the final report and slides. `figures/` has example pictures made for the report and slides |
| `versions/v1`, `versions/v2` | Made by the notebooks: `model.pt`, `training/` (training scores per epoch), `drives/` (YOLO boxes in `<drive>.csv`, classifier answers in `<drive>_speeds.csv`), `charts/` |
| `data` | `left_out_photos.txt` (24 ARTS photos left out of v2 and the classifiers, picked by hand). ARTS and the YOLO photos go here when the notebooks make them |
| `data/drive` | `signs.yaml`, plus GPS, Honda readings and annotations for each drive. The videos go here when `1_data.ipynb` downloads them |
| `tools` | `app.py` (viewer and label editor), `annotations.py` (makes the annotation and GPS files from comma logs), `cereal/` (log format), `fonts/`, `comma-download/` (steps for downloading a comma drive) |

## Tools used

Ultralytics YOLO (yolo26n), scikit-learn, Albumentations, OpenCV, PyQt6, pandas, matplotlib.
