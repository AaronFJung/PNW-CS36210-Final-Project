# Rain, Night, and Speed Limits

**Can simple machine learning keep up with Honda Sensing?** CS 36210 Intro to AI final project.

YOLO finds US speed limit signs in two dashcam drives, one in the day and one at night. Four simple classifiers then read the speed, and we compare them with what Honda Sensing's dashboard showed.

| Signs read right, out of 30 | Day | Night |
|---|---|---|
| Honda Sensing | 30 | 29 |
| Neural network | 24 | 20 |
| Logistic regression | 24 | 15 |
| Decision tree | 24 | 12 |
| kNN | 15 | 8 |

**Answer:** Honda wins! The Neural Network comes in 2nd.

- [Setup](docs/setup.md): install, run the notebooks, use the drive app
- [Overview](docs/overview.md): the pipeline, all the results, data and folders
- [Report](docs/report.pdf) and [slides](docs/slides.pdf) (the slides' videos don't play in the PDF)
