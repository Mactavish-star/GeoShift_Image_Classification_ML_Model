# GeoShift: Region-Aware Multispectral Image Classification

A classification pipeline for 64×64 multispectral land-cover imagery, built to hold up under geographic distribution shift. It uses a ConvNeXt-Tiny backbone with a Vision Transformer head.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Solution Summary](#2-solution-summary)
3. [Development Log: What Did Not Work](#3-development-log-what-did-not-work)
4. [Methodology](#4-methodology)
5. [Training Procedure](#5-training-procedure)
6. [Inference and Post-Processing](#6-inference-and-post-processing)
7. [Getting Started](#7-getting-started)
8. [Configuration Reference](#8-configuration-reference)
9. [Results](#9-results)
10. [Error Analysis](#10-error-analysis)
11. [Key Findings](#11-key-findings)
12. [Limitations](#12-limitations)
13. [Reproducibility](#13-reproducibility)
14. [Summary](#14-summary)

---

## 1. Overview

### 1.1 Task

GeoShift is a six-class land-cover classification problem on small multispectral image patches.

| Class ID | Class         |
| -------: | ------------- |
| 0        | Forest        |
| 1        | Shrubland     |
| 2        | Grassland     |
| 3        | Cropland      |
| 4        | Built-up      |
| 5        | Water/Wetland |

### 1.2 Input Data

Each sample is a 64×64 image with four spectral bands: Blue, Green, Red and Near Infrared (NIR).

### 1.3 Evaluation Metric

The primary metric is **Macro-F1**.

### 1.4 Core Challenge

The competition is built around **geographic distribution shift**. A model has to generalise to regions that may not appear in the training data, so fitting the training distribution is not enough.

### 1.5 Design Principle

Every stage of the pipeline is designed to reflect this shift: validation, feature representation, augmentation and inference.

---

## 2. Solution Summary

### 2.1 Core Components

| Component                    | Description                                                                      |
| ---------------------------- | -------------------------------------------------------------------------------- |
| Region-aware validation      | StratifiedGroupKFold with geographic region as the grouping variable            |
| Multispectral representation | Blue, Green, Red and NIR bands plus derived NDVI and NDWI indices               |
| Spatial feature reasoning    | ConvNeXt-Tiny features converted to spatial tokens and processed by a Transformer |
| Shift-oriented augmentation  | Geometric and radiometric transformations that simulate regional variation       |
| Ensemble inference           | EMA weights, 8-way test-time augmentation and a five-fold ensemble               |

### 2.2 Pipeline Stages

1. Load raw data and extract region identifiers.
2. Split the data into five folds with StratifiedGroupKFold.
3. For each fold, compute normalisation statistics from the training samples only.
4. Train the ConvNeXt + ViT model with augmentation.
5. Track an EMA copy of the model and keep the best EMA checkpoint.
6. Generate out-of-fold (OOF) predictions and run error analysis.
7. Tune class-bias offsets on the OOF predictions.
8. Predict on the test set with 8-way test-time augmentation.
9. Average the predictions across folds.
10. Write the submission files.

### 2.3 Source Location

The final implementation is in `src/geoshift_convnext_vit_v2.py`.

---

## 3. Development Log: What Did Not Work

I worked on this problem for about a week, and many early decisions based on intuition turned out to be wrong. This section records those failures, because they shaped the final model as much as the successes did. Each entry gives the initial approach, the problem found and the change made.

### 3.1 Random 80/20 Validation

**Initial approach.** A conventional random train/validation split.

**Problem.** Samples from the same geographic region can land in both sets. The validation set then contains regional characteristics the model has already seen, which gives an over-optimistic estimate of generalisation in a geographic-shift problem.

**Change.** The pipeline now uses StratifiedGroupKFold with geographic region as the group. Training and validation regions never overlap in any fold. The code extracts region identifiers explicitly and passes them as groups.

**Lesson.** In GeoShift, the validation strategy is part of the model design.

### 3.2 Standard CNN with Global Average Pooling

**Initial approach.** A conventional CNN followed by global average pooling (GAP).

**Problem.** The task depends on two kinds of information:

| Type              | Examples                                                                   |
| ----------------- | -------------------------------------------------------------------------- |
| Local information | Textures, edges, spectral patterns, small spatial structures               |
| Spatial context   | Arrangement of vegetation, land-cover boundaries, relationships between areas |

A CNN with GAP compresses spatial information aggressively before classification, which discards most of the spatial context.

**Change.** Convolutional features are converted into spatial tokens and processed by a Transformer.

### 3.3 Original ConvNeXt + ViT Arrangement

**Initial approach.** The full ConvNeXt backbone feeding the Transformer head.

**Problem.** With a 64×64 input, the full backbone produces a 2×2 feature map, which gives the Transformer only 4 tokens. It has almost no spatial structure to model. The deeper backbone also adds capacity that makes it easier to learn region-specific signatures instead of transferable features.

**Change.** The backbone stops after ConvNeXt stage 3, which produces a 4×4 feature map and 16 spatial tokens.

**Alternative tested.** Setting `stem_stride = 2` raises the feature map to 8×8, or 64 tokens. This is available as the `hires` preset.

### 3.4 RGB-Only Representation

**Initial approach.** Treating the input as ordinary RGB imagery.

**Problem.** This discards the NIR band, which carries information that RGB does not.

**Change.** The model takes all four bands directly and can optionally add two physically meaningful spectral indices (see Section 4.1).

### 3.5 Standard Augmentation

**Initial approach.** Ordinary image augmentation, which mainly covers spatial variation.

**Problem.** Geographic shift also changes illumination, sensor response, scene brightness, per-band intensity and regional imaging conditions. A model that relies on these radiometric properties can learn region-specific shortcuts.

**Change.** A radiometric augmentation stage was added to simulate this variation (see Section 4.2).

### 3.6 Weighted Cross-Entropy

**Initial approach.** Weighted cross-entropy to handle class imbalance.

**Problem.** The metric is Macro-F1, so the goal is balanced per-class decision boundaries rather than simple reweighting.

**Change.** The default loss is now logit-adjusted cross-entropy with label smoothing. Weighted cross-entropy remains available for comparison (see Section 4.5).

### 3.7 Learning-Rate Plateau Bug

**Initial approach.** A cosine schedule combined with plateau-based learning-rate reduction.

**Problem.** Each epoch recomputed the learning rate from the base cosine schedule, which overwrote any plateau reduction. The intended reduction never persisted.

**Change.** A persistent multiplier was introduced:

```text
LR = base_LR × cosine_factor × plateau_scale
```

`plateau_scale` is reduced whenever validation Macro-F1 stops improving and keeps its value across epochs. The bug and the fix are documented in the source.

---

## 4. Methodology

### 4.1 Input Features

When `use_indices = True`, the model receives six channels.

| Channel | Source  | Purpose                                         |
| ------- | ------- | ----------------------------------------------- |
| Blue    | Raw     | Visible spectrum                                |
| Green   | Raw     | Visible spectrum                                |
| Red     | Raw     | Visible spectrum                                |
| NIR     | Raw     | Vegetation and water response                   |
| NDVI    | Derived | Explicit vegetation signal                      |
| NDWI    | Derived | Separating water and wet land-cover conditions |

The indices are computed as follows, where ε is a small constant for numerical stability:

```text
NDVI = (NIR - Red) / (NIR + Red + ε)
NDWI = (Green - NIR) / (Green + NIR + ε)
```

The indices are constructed directly in the training pipeline.

### 4.2 Shift-Oriented Augmentation

All augmentation is applied to tensors on the GPU.

| Category       | Techniques                                                                          |
| -------------- | ----------------------------------------------------------------------------------- |
| Geometric      | Full 8-way dihedral group (four rotations, each with or without a horizontal flip); random zoom and translation crops |
| Radiometric    | Global gain jitter, per-channel gain jitter, additive per-channel bias, Gaussian noise, clipping |
| Regularisation | Low-probability MixUp and CutMix, applied after the image-level transformations     |

The aim is to reduce dependence on superficial regional characteristics.

### 4.3 Model Architecture

| Stage | Component                  | Output                                    |
| ----: | -------------------------- | ----------------------------------------- |
| 1     | Input                      | 64 × 64 × 6 (B, G, R, NIR, NDVI, NDWI)    |
| 2     | Modified ConvNeXt-Tiny stem | Multispectral stem features              |
| 3     | ConvNeXt stages 1 to 3     | 4 × 4 × 384 feature map                   |
| 4     | Tokenisation               | 16 spatial tokens                         |
| 5     | LayerNorm and linear projection | Projected tokens                      |
| 6     | CLS token and positional embeddings | 17-token sequence                 |
| 7     | Transformer encoder        | 2 layers                                  |
| 8     | LayerNorm and MLP head     | 6 class logits                            |

The feature-map shape is determined at runtime from the selected ConvNeXt stages rather than hard-coded.

### 4.4 Pretrained Weight Adaptation

The pretrained ConvNeXt stem expects three RGB channels, while this input has four or six. The first convolution is therefore replaced and initialised as follows:

| Input channel | Initialisation                        |
| ------------- | ------------------------------------- |
| Blue, Green, Red | Matching pretrained RGB filters    |
| NIR           | Mean of the pretrained filters        |
| NDVI, NDWI    | Small initial weights                 |

This keeps the useful pretrained representations without treating the multispectral input as an entirely new problem.

### 4.5 Loss Function

| Mode             | Setting                       | Status       |
| ---------------- | ----------------------------- | ------------ |
| Logit-adjusted CE with label smoothing | `loss_mode = "logit_adjusted"` | Default      |
| Weighted CE      | `loss_mode = "weighted_ce"`   | Experimental |

Both modes live in the same training code for controlled comparison.

---

## 5. Training Procedure

### 5.1 Per-Fold Workflow

Each fold follows the same steps:

1. Split the data by region.
2. Compute normalisation statistics from the training samples only.
3. Build the model.
4. Initialise the optimiser.
5. Train with augmentation.
6. Update the EMA model.
7. Evaluate validation Macro-F1.
8. Save the best EMA checkpoint.
9. Generate OOF predictions.
10. Generate test probabilities.

The training loop uses mixed precision when CUDA is available, along with gradient clipping, EMA and early stopping.

### 5.2 Exponential Moving Average

The pipeline keeps an exponential moving average of the model weights and validates with the EMA model instead of the instantaneous weights. This gives a more stable view of the model across updates. The EMA decay is warmed up during early training so that the full decay is not applied to randomly initialised weights.

### 5.3 Learning-Rate Strategy

Different parts of the network use different learning rates.

| Parameter group | Value |
| --------------- | ----: |
| Backbone        | 1e-4  |
| Stem            | 2e-4  |
| Transformer head | 5e-4 |
| Weight decay    | 0.05  |
| Layer-wise LR decay (LLRD) | 0.85 |

Layer-wise decay makes earlier backbone layers change more conservatively than later ones. This protects the pretrained features while the task-specific Transformer head learns faster. The optimiser creates separate parameter groups for the stem, each backbone layer and the head.

### 5.4 Cross-Validation

| Setting        | Value               |
| -------------- | ------------------- |
| Method         | StratifiedGroupKFold |
| Folds          | 5                   |
| Group          | Geographic region   |
| Stratification | Target class        |

Each validation fold contains only regions unseen during that fold's training. For example, fold 0 might train on regions R01 to R20 and validate on R21 to R23. The exact allocation is generated from the supplied metadata.

---

## 6. Inference and Post-Processing

### 6.1 Out-of-Fold Predictions

After each fold is trained, predictions on its validation samples are saved as `oof_fold0.npz`, `oof_fold1.npz` and so on. These are combined into a complete OOF prediction set covering the full training data, which supports:

- validation analysis under the grouped split (largely, though not perfectly, unbiased)
- confusion-matrix analysis
- per-class performance analysis
- region-wise error analysis
- class-bias tuning

### 6.2 Test-Time Augmentation

Each test image is evaluated under all eight dihedral views:

| View | Transformation      |
| ---: | ------------------- |
| 1    | Original            |
| 2    | Rotate 90°          |
| 3    | Rotate 180°         |
| 4    | Rotate 270°         |
| 5    | Horizontal flip     |
| 6    | Flip and rotate 90° |
| 7    | Flip and rotate 180° |
| 8    | Flip and rotate 270° |

The final probability for each sample is the mean over all eight views.

### 6.3 Fold Ensembling

Each of the five fold models produces test probabilities. The final prediction is their mean, which reduces dependence on any single region split.

### 6.4 OOF Class-Bias Tuning

Class-specific offsets are added to the log-probabilities:

```text
adjusted_score(class) = log(P(class)) + bias(class)
```

The bias values are chosen by searching for the highest OOF Macro-F1. Two submissions are produced:

| File                       | Description                |
| -------------------------- | -------------------------- |
| `submission_v2_nobias.csv` | Ensemble without bias tuning |
| `submission_v2_bias.csv`   | Ensemble with tuned class biases |

**Caution:** this is an in-sample optimisation on the OOF predictions, so the measured gain may not fully transfer to the leaderboard.

---

## 7. Getting Started

### 7.1 Requirements

```bash
pip install numpy pandas scikit-learn torch torchvision
```

For the competition environment, install the exact versions pinned in `requirements.txt`.

### 7.2 Dataset Layout

Place the following files in the `data/` directory:

| File                    | Contents                           |
| ----------------------- | ---------------------------------- |
| `train_images.npy`      | Training images, shape (N, 4, 64, 64) |
| `train_labels.npy`      | Training labels                    |
| `train.csv`             | Training metadata, including region |
| `test_images.npy`       | Test images, shape (N_test, 4, 64, 64) |
| `test.csv`              | Test metadata                      |
| `sample_submission.csv` | Submission format                  |

The code validates the image shapes on load.

### 7.3 Configure the Data Directory

Set the data path in the configuration dictionary at the top of the script:

```python
CFG = dict(
    data_dir="data",
    ...
)
```

Avoid hard-coded personal paths in the repository version.

### 7.4 Run a Smoke Test

```bash
python src/geoshift_convnext_vit_v2.py smoke
```

This builds a small synthetic dataset in the expected format and runs the full training and submission flow. A successful run ends with:

```text
SMOKE TEST PASSED — pipeline runs end-to-end.
```

### 7.5 Run Training

| Purpose                | Command                                                    |
| ---------------------- | ---------------------------------------------------------- |
| Full five-fold training | `python src/geoshift_convnext_vit_v2.py train`            |
| Single fold            | `python src/geoshift_convnext_vit_v2.py train --folds 0`   |
| Selected folds         | `python src/geoshift_convnext_vit_v2.py train --folds 0 1 2` |
| Limited epochs         | `python src/geoshift_convnext_vit_v2.py train --epochs 5`  |

Full training covers data loading, region extraction, five-fold cross-validation, checkpointing, OOF generation, test prediction, ensembling and submission creation. Running selected folds or fewer epochs is useful for debugging, hardware benchmarking, configuration checks and quick ablations.

### 7.6 Experiment Presets

Select a preset with `--preset <name>`, for example `python src/geoshift_convnext_vit_v2.py train --preset hires`.

| Preset     | Description                                   |
| ---------- | --------------------------------------------- |
| `tuned`    | Default tuned model                           |
| `hires`    | Stem stride 2, giving an 8×8 map and 64 tokens |
| `perimage` | Per-image normalisation                       |
| `gap`      | GAP classifier instead of the Transformer head |
| `regbal`   | Region-balanced sampling                      |
| `tau05`    | Lower logit-adjustment temperature            |

### 7.7 Regenerate Test Predictions

Once fold checkpoints exist:

```bash
python src/geoshift_convnext_vit_v2.py predict
```

This loads the saved checkpoints, generates test probabilities with the configured TTA, rebuilds the ensemble and writes the submission files.

### 7.8 Output Files

Outputs are written to a run directory such as `v2_tuned/`.

| File                                  | Description                                  |
| ------------------------------------- | -------------------------------------------- |
| `fold0.pth` to `fold4.pth`            | Best EMA checkpoint per fold                 |
| `history_fold0.csv` to `history_fold4.csv` | Per-epoch training history              |
| `oof_fold0.npz` to `oof_fold4.npz`    | Out-of-fold predictions per fold             |
| `oof_confusion_matrix.csv`            | Confusion matrix from combined OOF predictions |
| `oof_region_accuracy.csv`             | Accuracy per geographic region               |
| `test_probs_fold0.npy` to `test_probs_fold4.npy` | Test probabilities per fold         |
| `test_probs_ensemble.npy`             | Averaged ensemble probabilities              |
| `submission_v2_nobias.csv`            | Submission without bias tuning               |
| `submission_v2_bias.csv`              | Submission with bias tuning                  |
| `ensemble_meta.json`                  | Ensemble metadata                            |

Each checkpoint stores the model configuration, fold, best epoch, validation score and the normalisation statistics needed for inference.

---

## 8. Configuration Reference

The main configuration is the `CFG` dictionary at the top of the training script.

| Parameter        | Default    | Description                         |
| ---------------- | ---------- | ----------------------------------- |
| `num_classes`    | 6          | Number of output classes            |
| `n_folds`        | 5          | Cross-validation folds              |
| `epochs`         | 30         | Maximum training epochs             |
| `batch_size`     | 128        | Training batch size                 |
| `lr_backbone`    | 1e-4       | Backbone learning rate              |
| `lr_stem`        | 2e-4       | Stem learning rate                  |
| `lr_head`        | 5e-4       | Transformer head learning rate      |
| `weight_decay`   | 0.05       | AdamW weight decay                  |
| `drop_path`      | 0.3        | Stochastic depth rate               |
| `backbone_stages` | 3         | ConvNeXt stages used                |
| `head_type`      | `"vit"`    | Classifier head type                |
| `vit_dim`        | 384        | Transformer embedding dimension     |
| `vit_heads`      | 6          | Attention heads                     |
| `vit_layers`     | 2          | Transformer encoder layers          |
| `use_indices`    | True       | Add NDVI and NDWI channels          |
| `norm_mode`      | `"global"` | Normalisation mode                  |
| `mixup_prob`     | 0.20       | MixUp probability                   |
| `cutmix_prob`    | 0.10       | CutMix probability                  |
| `test_tta`       | True       | Enable 8-way test-time augmentation |

---

## 9. Results

| Approach              | Validation Strategy | OOF Macro-F1 | Notes                          |
| --------------------- | ------------------- | -----------: | ------------------------------ |
| Baseline CNN          | Random split        | 0.53328      | Region leakage risk            |
| ConvNeXt baseline     | Random split        | 0.65286      | Stronger backbone              |
| Region-aware ConvNeXt | Grouped CV          | 0.68571      | More realistic estimate        |
| ConvNeXt + ViT        | Grouped CV          | 0.77727      | Spatial token reasoning        |
| + NDVI/NDWI           | Grouped CV          | 0.60839      | Spectral indices added         |
| + Shift augmentation  | Grouped CV          | 0.73963      | Radiometric augmentation added |
| Final ensemble        | Grouped CV          | 0.77256      | TTA and fold ensemble          |

Scores from the random split and the grouped CV are not directly comparable, because the random split allows regional leakage.

---

## 10. Error Analysis

The pipeline already computes a confusion matrix and per-region accuracy from the OOF predictions. The analysis covers:

| Area                    | Question addressed                             |
| ----------------------- | ---------------------------------------------- |
| Per-class performance   | What are the precision, recall and F1 for each class? |
| Confusion matrix        | Which classes are systematically confused?     |
| Region-wise performance | Which geographic regions are hardest?          |
| Training vs validation  | Does the model overfit the training regions?   |
| Failure examples        | Which predictions are confidently wrong or low-confidence, and which confusions recur? |

### 10.1 Interpreting Failures

Each misclassification can be attributed to one or more likely causes:

1. Spectral ambiguity
2. Spatial ambiguity
3. Class imbalance
4. Region-specific appearance
5. Insufficient spatial resolution
6. Annotation ambiguity

This separates model failures from limits in the information the input contains. A misclassified sample does not necessarily mean the architecture is inadequate, since some classes genuinely overlap in their spectral and spatial signatures.

---

## 11. Key Findings

| Finding                       | Explanation                                                                 |
| ----------------------------- | --------------------------------------------------------------------------- |
| Geographic validation matters | A random split does not test the competition's geographic generalisation requirement. |
| Spatial representation matters | Giving the Transformer more than a handful of tokens makes attention meaningful. |
| Spectral information matters  | NIR and derived indices carry information unavailable to RGB-only models.   |
| Radiometric robustness matters | The model should not over-rely on illumination or region-specific intensity. |
| Optimisation details matter   | Learning-rate scheduling, EMA and regularisation materially affect stability. |
| Inference matters             | Fold ensembling and TTA add robustness beyond a single trained model.       |

---

## 12. Limitations

| Limitation                  | Detail                                                                    |
| --------------------------- | ------------------------------------------------------------------------- |
| Computational cost          | Five-fold training with TTA costs far more than a single model.           |
| OOF bias tuning             | The class-bias search is fitted on OOF predictions and can overstate the real gain. |
| Dataset dependence          | The best features and augmentations may differ on another multispectral dataset. |
| Limited spatial resolution  | At 64×64 pixels, some classes may remain inherently ambiguous.            |
| Geographic grouping quality | The validity of grouped evaluation depends on the quality of the region metadata. |

---

## 13. Reproducibility

The training script uses a fixed random seed, offset by fold index. For every reported experiment, record:

| Item                | Item                  |
| ------------------- | --------------------- |
| Git commit          | Random seed           |
| Python version      | Preset                |
| PyTorch version     | Fold IDs              |
| Torchvision version | Epoch count           |
| GPU or accelerator  | OOF Macro-F1          |
|                     | Leaderboard score     |

---

## 14. Summary

The final solution did not come from making the network larger. It came from an iterative cycle: build a model, observe where it fails, identify the cause, change the methodology or architecture, and re-evaluate under region-aware validation.

The resulting system combines six elements:

1. Region-aware evaluation
2. Multispectral representation
3. Spatial feature reasoning
4. Shift-oriented augmentation
5. Robust optimisation
6. Ensemble inference

### Recommended Reading Order

For reviewers: this README, then the methodology (Section 4), then the source code, then the experiments and error analysis, and finally the results.
