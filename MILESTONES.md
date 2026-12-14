# SurfaceGuard AI — Project Milestones

## Project overview

SurfaceGuard AI segments industrial surface defects from inspection images. For each image, the model predicts a pixel mask for each of four categories: `defect_a`, `defect_b`, `defect_c`, and `defect_d`.

The dataset contains 11,393 training images, 3,000 test images, and 45,572 training annotation rows. Images are processed at 128 × 800 pixels. Each annotation mask is stored as run-length encoding (RLE).

The work was completed in a Kaggle notebook using a Tesla T4 GPU. Training and evaluation metrics were logged to Weights & Biases (W&B).

---

## Milestone 1 — Data Understanding, Defect Exploration & Metrics

### Work completed

- Inspected the training annotations, image identifiers, defect categories, and sample submission format.
- Explored class imbalance. The positive training masks were:
  - `defect_a`: 1,081
  - `defect_b`: 313
  - `defect_c`: 4,100
  - `defect_d`: 1,707
- Loaded and visualized industrial images and their defect masks.
- Decoded RLE annotations into pixel-level masks for model training and visualization.
- Preserved the elongated image shape by resizing images to 128 × 800.
- Treated the four defect categories as independent outputs, allowing the model to predict more than one category for an image.
- Reviewed Dice, pixel F1, false-positive behavior, and the competition’s weighted score.

### Key observation

The categories are imbalanced: `defect_b` has far fewer positive masks than `defect_c`. This motivated class-aware sampling and per-pixel segmentation evaluation.

---

## Milestone 2 — Building the Segmentation Pipeline & First Submission

### Work completed

- Created a training and validation split with 10,025 training images and 1,368 validation images.
- Built a PyTorch data pipeline for image and mask batches.
- Applied image augmentations, including flips and mild brightness or contrast changes, while keeping masks aligned with their images.
- Used W&B to record model runs and validation metrics.
- Trained a baseline U-Net and converted model predictions to binary masks.
- Encoded predicted masks into the competition’s RLE submission format.
- Generated a CSV with the required submission columns and checked its row count and null values.

### Submission format

The generated file follows the sample submission structure:

`ID, image_id, defect_type, mask_rle`

An empty RLE string represents an empty predicted mask.

---

## Milestone 3 — Transfer Learning & Stronger Segmentation Models

### Work completed

Compared three U-Net segmentation models:

1. A custom U-Net trained from scratch.
2. A U-Net with an ImageNet-pretrained ResNet34 encoder.
3. A U-Net with an ImageNet-pretrained EfficientNet-B0 encoder.

The pretrained encoders provide useful visual features learned from ImageNet. The model has four output channels, one per defect category, and uses independent sigmoid probabilities for the multi-label masks.

### Validation comparison

| Model | Validation proxy | Positive Dice | Pixel F1 | Empty accuracy |
|---|---:|---:|---:|---:|
| Scratch U-Net | 0.5180 | 0.4550 | 0.4924 | 0.6650 |
| ResNet34 U-Net | 0.6261 | 0.4998 | 0.6447 | 0.9208 |
| EfficientNet-B0 U-Net | 0.6499 | 0.5379 | 0.6990 | 0.9110 |

The validation proxy combines segmentation overlap and empty-mask behavior. It is a local estimate and should not be reported as the official Kaggle score.

### Result

EfficientNet-B0 U-Net had the strongest validation proxy among these three runs and was selected for the deployment demo.

---

## Milestone 4 — Training Improvements & Model Optimization

### Work completed

- Used class-aware sampling to improve exposure to images containing less frequent defects.
- Combined binary cross-entropy and Dice loss to train the segmentation masks.
- Used AdamW with a learning-rate schedule.
- Used mixed-precision training on the Kaggle GPU to reduce memory use and speed up training.
- Saved the best checkpoint based on validation performance.
- Compared validation Dice, pixel F1, empty accuracy, and the weighted validation proxy across model runs.
- Monitored training and validation loss to observe model learning and potential overfitting.

### Validation results

The EfficientNet-B0 U-Net achieved a validation proxy of 0.6499, positive Dice of 0.5379, pixel F1 of 0.6990, and empty accuracy of 0.9110 in the recorded run.

---

## Milestone 5 — Post-Processing & Ensembling

### Work completed

- Converted output probabilities to binary masks using a threshold.
- Removed very small predicted masks using a minimum-area rule to reduce isolated noise.
- Encoded the final masks as column-major RLE for the competition CSV.
- Checked that the generated CSV had the expected number of rows and no null values.
- Selected the strongest model from the current notebook’s validation comparison for its generated submission file.

### Current notebook scope

The current final notebook pipeline uses the selected EfficientNet-B0 checkpoint with thresholding and small-mask filtering. It does not apply test-time augmentation or blend multiple models in that final pipeline.

---

## Deployment

The model demo is deployed with Streamlit Community Cloud. It accepts an uploaded industrial image and displays the predicted defect masks.

**Deployment link:**  
https://dl-23f1002177-notebook-t32026-pmjsy2ibxnjrqbdwzxb24w.streamlit.app/

---

## Notes on results

- The local validation proxy and the Kaggle leaderboard score are different measurements.
- Kaggle evaluates predictions on its hidden test annotations; the validation split is used during model development.
- The final Kaggle score should be taken from the Kaggle submissions page, not inferred from the local validation proxy.
