# SurfaceGuard AI: Industrial Surface Anomaly Segmentation

**Deep Learning and Generative AI Project — T3 2026**  
**Student:** Udaykumar K  
**Roll number:** 23f1002177

## Project overview

This project builds a computer-vision pipeline to detect and segment four types of industrial surface defects. Given an image, the system predicts a separate pixel mask for each defect category.

The project uses the Kaggle competition dataset and produces predictions in the required run-length encoding (RLE) submission format.

## Problem

This is a multi-label image-segmentation task. An image may contain no defect, one defect category, or multiple defect categories. The four categories are:

- `defect_a`
- `defect_b`
- `defect_c`
- `defect_d`

The training CSV contains an RLE mask for each image-category pair. RLE masks use column-major ordering.

## Dataset

The competition data is mounted as a Kaggle input; it is not stored in this repository.

- **Training images:** 11,393
- **Training annotation rows:** 45,572
- **Test images:** 3,000
- **Image dimensions:** 128 × 800 pixels
- **Categories:** 4

Positive training-image counts observed in the notebook:

| Category | Images containing the category |
|---|---:|
| defect_a | 1,081 |
| defect_b | 313 |
| defect_c | 4,100 |
| defect_d | 1,707 |

The notebook explores category frequencies and co-occurrence, decodes and visualizes masks, and creates training and validation splits.

## Models

Three U-Net configurations were trained and compared:

1. **Scratch U-Net** — custom U-Net trained from randomly initialized weights.
2. **ResNet34 U-Net** — U-Net with an ImageNet-pretrained ResNet34 encoder.
3. **EfficientNet-B0 U-Net** — U-Net with an ImageNet-pretrained EfficientNet-B0 encoder.

Each model predicts four output masks, one for each defect category.

## Training configuration

- Training/validation split: 9,684 / 1,709 images
- Epochs per model: 5
- Batch size: 16
- Optimizer: AdamW
- Learning rate: 0.0003
- Learning-rate schedule: OneCycleLR
- Loss: binary cross-entropy plus Dice loss
- Augmentation: horizontal and vertical flips, mild brightness/contrast changes
- Hardware: Kaggle Tesla T4 GPU
- Mixed precision: enabled on GPU
- Experiment tracking: Weights & Biases (W&B)

Defect-containing images were sampled more often during training to help address class imbalance.

## Validation results

| Model | Positive-pair Dice | Pixel F1 | Empty-mask accuracy | Validation proxy |
|---|---:|---:|---:|---:|
| Scratch U-Net | 0.4550 | 0.4924 | 0.6650 | 0.5180 |
| ResNet34 U-Net | 0.4998 | 0.6447 | 0.9208 | 0.6261 |
| EfficientNet-B0 U-Net | 0.5379 | 0.6990 | 0.9110 | 0.6499 |

EfficientNet-B0 U-Net achieved the highest positive-pair Dice and pixel F1 among these experiments. The validation proxy is a local comparison measure; it is **not** the official Kaggle score.

## Kaggle result

The author reports that a trained-model submission crossed the project cutoff of 0.65. The exact score should be taken from the corresponding scored submission on the Kaggle submissions page.

The notebook also generated `submission_level1_models.csv` with 12,000 rows, matching the sample-submission structure and containing no null values. This generated file should not be considered scored unless it was submitted to Kaggle.

## Experiment tracking

W&B project: [DL-genAI-2026-T3](https://forge.coreweave.com/wandb/23f1002177-indian-institute-of-technology-madras/DL-genAI-2026-T3)

The project records the three model configurations and their training and validation metrics. It also contains a connection-check run and a repeated ResNet34 run.

## Reproducing the notebook

1. Open the Kaggle notebook linked to this project.
2. Add the competition data as a notebook input.
3. Select a GPU accelerator and enable internet access.
4. Add `WANDB_API_KEY` and `WANDB_BASE_URL` through Kaggle Secrets. Do not put secret values in notebook code or GitHub.
5. Run the notebook cells in order.

## Limitations and future work

- The validation split is smaller than the training set and may not fully represent the hidden test distribution.
- Defect categories are imbalanced, especially `defect_b`.
- The local validation proxy is not an exact reproduction of the competition’s hidden scorer.
- Future work could include implementing the official metric locally, evaluating additional architectures, tuning category-specific thresholds on validation data, and examining false-positive and false-negative examples.

## References

- Ronneberger, O., Fischer, P., and Brox, T. “U-Net: Convolutional Networks for Biomedical Image Segmentation.” [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)
- He, K., Zhang, X., Ren, S., and Sun, J. “Deep Residual Learning for Image Recognition.” [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
- Tan, M. and Le, Q. “EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.” [PMLR, 2019](https://proceedings.mlr.press/v97/tan19a.html)
- [Segmentation Models PyTorch documentation](https://segmentation-models-pytorch.readthedocs.io/)
- [Weights & Biases SDK](https://wandb.ai/site/sdk/)
