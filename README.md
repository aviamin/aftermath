# AfterMath

Classifying hurricane damage to buildings from before-and-after satellite images, with Grad-CAM to show what the model looks at.

![Python](https://img.shields.io/badge/python-3.10+-blue?style=flat-square)
![PyTorch](https://img.shields.io/badge/model-ResNet18%20Siamese-orange?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)

## Overview

After a hurricane, responders need to know which buildings are damaged and how badly. AfterMath takes a pre-storm and a post-storm satellite crop of one building and predicts one of four classes: `no-damage`, `minor-damage`, `major-damage`, or `destroyed`.

The model is a siamese network. One ImageNet-pretrained ResNet18 processes both crops with shared weights, the two feature vectors are concatenated, and a small head classifies the result.

```
Before crop -\
              >-- shared ResNet18 --> concat features --> FC head --> damage class
After crop  -/
```

It is trained on the [xBD dataset](https://xview2.org) (Hurricanes Harvey, Florence, and Matthew) and tested on **Hurricane Michael**, which is held out entirely. This tests whether the model generalizes to a storm it has never seen.

## Results

**Macro-F1: 0.312** on Hurricane Michael (22,454 buildings), compared with 0.197 for a baseline that always predicts `no-damage`.

```
              precision    recall  f1-score   support

   no-damage       0.72      0.65      0.68     14588
minor-damage       0.29      0.39      0.33      5207
major-damage       0.14      0.03      0.05      1902
   destroyed       0.13      0.35      0.18       757

    accuracy                           0.53     22454
   macro avg       0.32      0.35      0.31     22454
weighted avg       0.55      0.53      0.53     22454
```

The model is strongest on `no-damage` and does reasonably on `destroyed`, the rarest class, probably because a destroyed building looks very different afterward. It mostly confuses `major-damage` with `minor-damage` (recall 0.03). Two causes:

- **Class imbalance.** Major damage and destroyed buildings are a small minority in every training storm.
- **Domain shift.** Hurricane Michael's damage looks different from the training storms.

In short, it detects damage clearly better than the baseline, but it can't yet reliably grade how severe the damage is.

### Training runs

The first run overfit, so I made three runs and changed one setting at a time:

| | v1 (baseline) | v2 (+ weight decay) | v3 (final) |
|---|---|---|---|
| Augmentation + normalization | no | yes | yes |
| Weight decay | — | yes | no |
| Epochs before early stop | 8 | 16 | 15 |
| Best val loss | 0.7801 | 0.7253 | **0.7240** |
| Train/val gap, final epoch | 1.09 | 0.16 | 0.18 |
| **Macro-F1 (held-out)** | 0.297 | 0.272 | **0.312** |

- **v1** had no augmentation or input normalization. Validation loss bottomed out at epoch 2 and rose after that.
- **v2** added flips, rotations, ImageNet normalization, and weight decay. This fixed the overfitting, but held-out macro-F1 got worse.
- **v3** removed weight decay and kept the rest. It had the best curve and the best score.

The takeaway is that a healthier loss curve doesn't guarantee a better model. Changing one thing at a time showed that the weight decay was hurting the minority classes.

### Class distribution

![Class distribution](docs/class_distribution.png)

`no-damage` and `minor-damage` dominate every storm. That's why the loss is class-weighted and why macro-F1, which weights every class equally, is the main metric instead of accuracy.

### Training curves (v3)

![Training curves](docs/training_curves.png)

### Confusion matrix (Hurricane Michael)

![Confusion matrix](docs/confusion_matrix.png)

![Confusion matrix (normalized)](docs/confusion_matrix_normalized.png)

The normalized view shows most of the `major-damage` row landing in the `minor-damage` column.

### Per-class metrics

![Per-class precision/recall/F1](docs/per_class_metrics.png)

### Grad-CAM

![Grad-CAM samples](docs/gradcam_samples.png)

Heatmaps for both images across all four classes, including wrong predictions. The model focuses on damage in the after image, not on lighting or vegetation in the before image.

## Training

Training ran on a free Kaggle GPU (T4 x2) in [`aviamin/aftermath-full-training`](https://www.kaggle.com/code/aviamin/aftermath-full-training), using the full split: 33,600 training rows and 8,400 validation rows. The best validation loss was 0.7240 at epoch 9, and early stopping ended training at epoch 15. The checkpoint (`models/best.pt`) isn't in git. The Kaggle log is saved in [`docs/kaggle_training_log.txt`](docs/kaggle_training_log.txt), and `notebooks/03_model.ipynb` reproduces the weights on any CUDA machine.

## Dataset

**xBD**: Gupta et al., xView2 Challenge ([xview2.org](https://xview2.org)). It contains pre- and post-disaster satellite imagery from about 18 disasters. This project uses the four hurricanes.

Download it (free registration required) and place the events at:

```
data/raw/hurricane-harvey/
data/raw/hurricane-florence/
data/raw/hurricane-matthew/
data/raw/hurricane-michael/
```

Each folder holds xBD's standard `images/` and `labels/` subfolders.

## Quick start

```bash
git clone https://github.com/aviamin/aftermath.git
cd aftermath
pip install -r requirements.txt -r requirements-dev.txt
```

Run the notebooks in order:

1. `01_eda.ipynb`: data exploration and class distribution
2. `02_data_prep.ipynb`: building crop extraction and pairing
3. `03_model.ipynb`: model definition and training
4. `04_evaluation.ipynb`: held-out evaluation
5. `05_gradcam.ipynb`: Grad-CAM on both branches

Tests: `pytest -v`

## Built with

Python · PyTorch · torchvision · scikit-learn · pandas · NumPy · OpenCV · Shapely · matplotlib · seaborn

## License

MIT
