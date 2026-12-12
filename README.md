# 🚦 Traffic Signs Detection with YOLOv5

Detects and classifies **12 types of traffic signs** in road images and dashcam frames. Each detected sign gets a bounding box, a class label and a confidence score.

The model is **YOLOv5s**, trained on a custom-labelled dataset in **Google Colab** (Tesla T4 GPU). I built this as a university project during my bachelor's degree.

<p align="center">
  <img src="ipynb%20,%20images%20and%20other%20files/val_batch0_pred.jpg" width="90%" alt="Sample predictions on validation images">
</p>

---

## ✨ Features

- Multi-class object detection of 12 common traffic signs
- Trained at a high input resolution (**1280 px**), which helps with small, distant signs
- The whole pipeline (setup → training → evaluation → inference) is in one Colab notebook
- Full training logs: loss curves, PR/F1 curves, confusion matrix and TensorBoard events

## 🏷️ Classes

| ID | Class | ID | Class |
|---:|---|---:|---|
| 0 | `stop` | 6 | `noParking` |
| 1 | `Bump` | 7 | `noStopping` |
| 2 | `crossing` | 8 | `noUTurn` |
| 3 | `maxSpeed` | 9 | `noWaiting` |
| 4 | `noEntry` | 10 | `slipperyRoad` |
| 5 | `noOvertaking` | 11 | `UnevenRoad` |

## 📂 Dataset

Custom dataset in YOLO format (one `.txt` label file per image):

| Split | Images |
|---|---:|
| Train | 898 |
| Validation | 250 (324 labelled signs) |
| Test | 50 |

```
trafficSigns/
├── train/  images/  labels/
├── val/    images/  labels/
└── test/   images/  labels/
```

`data.yaml`:

```yaml
train: ../trafficSigns/train/images
val: ../trafficSigns/val/images
test: ../trafficSigns/test/images

nc: 12
names: ['stop', 'Bump', 'crossing', 'maxSpeed', 'noEntry', 'noOvertaking',
        'noParking', 'noStopping', 'noUTurn', 'noWaiting', 'slipperyRoad', 'UnevenRoad']
```

> The dataset and trained weights are not included in this repository because of their size.

## ⚙️ Training setup

| Parameter | Value |
|---|---|
| Model | YOLOv5s (`custom_yolov5s.yaml`, `nc: 12`) |
| Image size | 1280 |
| Batch size | 16 |
| Epochs | 250 (≈ 3.6 h on a Tesla T4) |
| Optimizer | SGD, lr0 = 0.01, momentum = 0.937, weight decay = 5e-4 |
| Augmentation | Mosaic, HSV jitter, translate, scale, horizontal flip |
| Initial weights | Checkpoint from an earlier training run (fine-tuning) |

The full hyperparameters are in [`hyp.yaml`](ipynb%20,%20images%20and%20other%20files/hyp.yaml) and the run options are in [`opt.yaml`](ipynb%20,%20images%20and%20other%20files/opt.yaml).

## 📊 Results

Validation set (250 images, 324 signs):

| | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| **Best epoch (206)** | 0.688 | 0.654 | **0.675** | **0.536** |
| Final epoch (249) | 0.637 | 0.672 | 0.648 | 0.511 |

<details>
<summary><b>Per-class results (final epoch)</b></summary>

| Class | Labels | P | R | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|
| stop | 26 | 0.604 | 0.654 | 0.661 | 0.523 |
| Bump | 29 | 0.609 | 0.621 | 0.610 | 0.408 |
| crossing | 30 | 0.738 | 0.563 | 0.632 | 0.439 |
| maxSpeed | 35 | 0.360 | 0.543 | 0.471 | 0.362 |
| noEntry | 23 | 0.592 | 0.870 | 0.740 | 0.574 |
| noOvertaking | 33 | 0.797 | 0.713 | 0.774 | 0.661 |
| noParking | 4 | 0.353 | 1.000 | 0.711 | 0.608 |
| noStopping | 39 | 0.674 | 0.692 | 0.615 | 0.522 |
| noUTurn | 30 | 0.721 | 0.467 | 0.551 | 0.442 |
| noWaiting | 31 | 0.642 | 0.638 | 0.603 | 0.486 |
| slipperyRoad | 24 | 0.677 | 0.611 | 0.679 | 0.509 |
| UnevenRoad | 20 | 0.874 | 0.694 | 0.723 | 0.594 |

</details>

**Observations**

- `noOvertaking`, `noEntry` and `UnevenRoad` are detected most reliably.
- `maxSpeed` is the hardest class. Speed-limit signs look alike, and the class has to cover every speed value.
- `noParking` has only 4 validation samples, so its numbers are not statistically meaningful.

### Training curves

<p align="center">
  <img src="ipynb%20,%20images%20and%20other%20files/results.png" width="90%" alt="Training results">
</p>

<p align="center">
  <img src="ipynb%20,%20images%20and%20other%20files/PR_curve.png" width="45%" alt="PR curve">
  <img src="ipynb%20,%20images%20and%20other%20files/confusion_matrix.png" width="45%" alt="Confusion matrix">
</p>

## 🚀 How to run

The easiest way is to open the notebook in Google Colab with a GPU runtime:
[`Trainin_yolo_on_Custom_Object.ipynb`](ipynb%20,%20images%20and%20other%20files/Trainin_yolo_on_Custom_Object.ipynb)

To run it locally:

**1. Set up YOLOv5**

```bash
git clone https://github.com/ultralytics/yolov5
cd yolov5
pip install -r requirements.txt
```

**2. Add the dataset and config.** Put the dataset next to the `yolov5` folder, copy `data.yaml` into `yolov5/data/`, and create `models/custom_yolov5s.yaml` from `yolov5s.yaml` with `nc: 12`.

**3. Train**

```bash
python train.py --img 1280 --batch 16 --epochs 250 \
  --data ./data/data.yaml --cfg ./models/custom_yolov5s.yaml \
  --weights yolov5s.pt --cache
```

**4. Run detection**

```bash
python detect.py --weights runs/train/exp/weights/best.pt \
  --img 1280 --conf 0.4 --source path/to/images
```

Annotated images are saved to `runs/detect/exp/`.

**5. Monitor training (optional)**

```bash
tensorboard --logdir runs/train
```

> The notebook was written for the 2021 version of YOLOv5 (PyTorch 1.9). Newer YOLOv5 releases may need small changes to the commands.

## 📁 Repository structure

```
.
├── README.md
└── ipynb , images and other files/
    ├── Trainin_yolo_on_Custom_Object.ipynb   # full Colab pipeline
    ├── hyp.yaml, opt.yaml                    # hyperparameters & run options
    ├── results.txt, results.png              # per-epoch metrics
    ├── PR/P/R/F1 curves, confusion_matrix.png
    ├── train_batch*.jpg, val_batch*_{labels,pred}.jpg
    ├── *.svg                                 # loss & metric plots
    └── events.out.tfevents.*                 # TensorBoard log
```

## 🔮 Possible improvements

- Collect more data, especially for `noParking` and `maxSpeed`
- Split `maxSpeed` into separate classes per value, or add a second stage that reads the number
- Try larger models (YOLOv5m/l) or newer detectors (YOLOv8 and later)
- Export to ONNX/TensorRT for real-time inference on video

## 🛠️ Tech stack

Python · PyTorch · YOLOv5 (Ultralytics) · Google Colab · TensorBoard

## 🙏 Acknowledgements

- [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5)
