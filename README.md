# MSRNet: Multi-Scale Recurrent Encoder-Decoder Network

PyTorch code accompanying **MSRNet: Multi-Scale Recurrent Encoder-Decoder Network for Retinal Vessel Segmentation**.

[Overview](#overview) | [Demo](#interactive-demo) | [Method](#method) | [Installation](#installation) | [Data Preparation](#data-preparation) | [Training](#training) | [Evaluation](#evaluation) | [Inference](#inference) | [Repository Structure](#repository-structure) | [Validation](#validation) | [Citation](#citation) | [License](#license)

## Overview

MSRNet combines a four-scale VGG16 encoder, multiscale recurrent encoding, coordinate-aware attention, interactive feature enhancement and a flow-guided recurrent decoder for binary retinal vessel segmentation. The package includes five-output deep supervision, field-of-view (FOV) masks, subject-group splitting, training resumption, original-size evaluation, tiled inference and an offline interactive demonstration.

The supplied manuscript is the method reference. [IMPLEMENTATION.md](IMPLEMENTATION.md) maps its equations and figures to this code and records architectural and protocol details that the PDF leaves unspecified. Real dataset weights and benchmark measurements are not bundled.

## Interactive demo

Run a complete example without downloading data or pretrained weights:

```bash
python -m pip install -r requirements.txt
python demo.py
```

Open `artifacts/demo/MSRNet_Demo.html`. Adjust vessel threshold and overlay opacity, select one of four stage predictions or the fused output, and toggle prediction/reference visibility. The report embeds float32 model probabilities, input pixels and JavaScript, so it works offline.

![MSRNet synthetic retinal vessel demonstration](docs/demo_preview.png)

A prepared [offline demo](demo.html) is included. Download the HTML file and open it locally; GitHub's file viewer displays source. The default demo trains all parameters of a compact complete model for 120 updates on six procedurally generated fundus-like examples and predicts a new synthetic scene. It demonstrates software behavior, not clinical utility or DRIVE/STARE/CHASE_DB1/HRF accuracy. See [DEMO.md](DEMO.md).

## Method

| Component | Purpose | Source |
| --- | --- | --- |
| VGG16 encoder | Four feature scales at strides 4, 8, 16 and 32 | [model.py](msrnet/model.py) |
| MSRE | Parallel multiscale convolutions and spatial/channel attention | [modules.py](msrnet/modules.py) |
| CAAM | Height/width coordinate pooling with residual SE gates | [modules.py](msrnet/modules.py) |
| IFEM | Cross-scale interaction, asymmetric convolutions and normalization-based attention | [modules.py](msrnet/modules.py) |
| RCAD | Learned flow warping, shared convolutional recurrence and CBAM | [modules.py](msrnet/modules.py) |
| Deep supervision | Sum of BCE plus signed-distance boundary loss on four stages and fusion | [losses.py](msrnet/losses.py) |

The decoder predicts a two-channel displacement field in pixel units and uses differentiable bilinear sampling to warp the previous state. It shares a learned recurrent cell across four scales. All five heads receive the loss in Eqs. (22)-(25); the fixed boundary coefficient is 0.01.

## GPU training and validation

See [GPU.md](GPU.md) for CUDA wheel installation, device diagnostics, dataset requirements, smaller-batch starting profiles, training/validation commands and memory troubleshooting. The shared entry points are `python gpu.py doctor`, `python gpu.py train ...` and `python gpu.py validate ...`. This GPU update was statically reviewed; no local model training or GPU execution was performed.

## Installation

Use Python 3.10+ with matching PyTorch/TorchVision builds. Local validation used Python 3.12.16, PyTorch 2.5.1+cpu and TorchVision 0.20.1+cpu.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv/Scripts/Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Runtime dependencies are in `requirements.txt`; development requirements also install pytest. CUDA users should first install the appropriate PyTorch build. CUDA execution has not been verified locally. [THIRD_PARTY.md](THIRD_PARTY.md) records dependency and method references.

## Data Preparation

Manifests are JSON lists. Paths resolve relative to the manifest file:

```json
[
  {"image":"images/01.png","mask":"masks/01.png","fov":"fovs/01.png","group":"subject_01"}
]
```

Inputs are RGB floats in `[0,1]`. Vessel and FOV masks must be grayscale binary `0/1` or `0/255`; 255 denotes foreground, not an ignore label. FOV is a separate validity mask. Missing FOVs mean the complete image is valid for training, and require an explicit whole-image scope during evaluation. Image, label and FOV dimensions must match.

Preserve patient/source groups before cropping or augmenting. Both eyes from one subject must share a `group`. Training rejects overlapping image paths, label paths or groups between train and validation. Data are not included.

### DRIVE

The adapter reads the standard `training/` and `test/` layout, including `images/`, `1st_manual/` and `mask/`. It uses first-observer annotations and retains the official split:

```bash
python prepare_data.py drive --root data/DRIVE --output data/DRIVE/manifests
python prepare_data.py split --manifest data/DRIVE/manifests/train_all.json --val-fraction 0.2 --output data/DRIVE/splits
```

This reserves a validation subset from the training images. The PDF describes a random 20/20 split without identifiers; this adapter does not recreate that unprovided random split.

### Generic data and subject folds

```bash
python prepare_data.py manifest --images data/CHASE_DB1/images --masks data/CHASE_DB1/labels --mask-suffix _1stHO --mask-extension .png --group-pattern "Image_([0-9]+)" --output data/CHASE_DB1/all.json
python prepare_data.py split --manifest data/CHASE_DB1/all.json --output data/CHASE_DB1/splits
python prepare_data.py folds --manifest data/STARE/all.json --folds 4 --output data/STARE/folds
python prepare_data.py split --manifest data/STARE/folds/fold_0/trainval_all.json --output data/STARE/folds/fold_0/splits
```

The CHASE example assumes image stems such as `Image_01L`, and groups left/right eyes using the numeric subject ID. Adapt the expression to the actual filenames. The generic adapter matches relative filenames, with configurable mask suffix/extension. Add `--fovs`, `--fov-suffix` and `--fov-extension` for available FOV maps. `--groups groups.json` accepts a mapping from relative image filename to patient/source group. Without a mapping or expression, each image stem becomes its group; this does not establish patient independence.

The folds command writes disjoint `trainval_all.json` and `test.json` for each held-out fold. Create validation from `trainval_all`, never from that fold's final test data. Test groups occur in exactly one fold. Fold balancing uses group counts. Use the same folds for compared models.

| Dataset | Split described by the supplied PDF | Image dimensions listed in the PDF |
| --- | --- | --- |
| DRIVE | 20 training / 20 testing | 568x584 |
| STARE | Four-fold evaluation over 20 images | 700x605 |
| CHASE_DB1 | 20 training / 8 testing | 900x960 |
| HRF | 30 training / 15 testing | 2824x4288 |

The loader uses actual file dimensions; it does not enforce these reported sizes. For CHASE_DB1 and HRF, supply your chosen or official train/test identifiers; the generic split command creates a validation holdout and is not an exact reconstruction of the article's random partitions. FOV masks are never inferred from vessel annotations.

## Training

```bash
python run.py train --config configs/paper.json --train data/DRIVE/splits/train.json --val data/DRIVE/splits/val.json --output runs/drive --device cuda
python run.py train --config configs/paper.json --train data/DRIVE/splits/train.json --val data/DRIVE/splits/val.json --output runs/drive --resume runs/drive/last.pt --device cuda
```

The paper settings are SGD, momentum 0.9, learning rate 0.001, weight decay 0.001, cosine annealing, batch size 8 and 1000 epochs. The release selects a 512-pixel input, 32-channel fusion features and per-update cosine decay; these details are not specified by the PDF. Online transforms include mirror flips, affine transformations and random crops. The article also mentions sample synthesis without a recipe; no assumed synthesis procedure is enabled in paper training.

Training excludes pixels outside any supplied FOV. Signed distances are recomputed after paired spatial transforms. `best.pt` is selected by validation loss; `last.pt` includes model, optimizer, epoch, Python/NumPy/PyTorch RNG states, loader generator and run signature. Resume requires the same configuration, manifests, epoch limit, batch size and worker count. Local exact-recovery verification uses `--workers 0` and epoch boundaries.

VGG weights are initialized randomly by default; the supplied manuscript does not identify a pretrained checkpoint. Optional `--encoder-weights weights/vgg16.pth` strictly loads compatible torchvision VGG16 feature weights from a local state dictionary. Classification layers are ignored. No weight download occurs automatically; real external pretrained weights have not been verified in this package.

A CPU workflow with generated examples:

```bash
python prepare_data.py demo --output data/demo --size 64
python run.py train --config configs/cpu.json --train data/demo/train.json --val data/demo/val.json --output runs/cpu
python run.py evaluate --checkpoint runs/cpu/best.pt --manifest data/demo/test.json --size 64 --output outputs/cpu
```

## Evaluation

```bash
python run.py evaluate --checkpoint runs/drive/best.pt --manifest data/DRIVE/manifests/test.json --size 512 --scope fov --output outputs/evaluation --device cuda
```

Evaluation restores logits to each original image size before sigmoid and thresholding. Metrics are accumulated over all selected pixels in the complete split: Acc, sensitivity (Se), specificity (Sp), F1, MCC and ROC AUC. The default threshold is 0.5. There is no per-image prediction normalization. Undefined ratios and single-class AUC are `null`. Values are fractions, not percentages.

`--scope fov` is the default and requires an FOV for every record. Use `--scope all` explicitly to measure the entire image. Record the scope when comparing results: including the dark background can change accuracy and specificity. Threshold selection should use validation data only.

Exact ROC AUC is the default and retains valid scores/labels in memory. For large HRF runs, `--auc-bins 65536` computes bounded-memory histogram AUC; the JSON records `AUC_mode=histogram_65536`. This mode is an approximation and should be reported as such.

## Inference

```bash
python run.py predict --checkpoint runs/drive/best.pt --image data/example.tif --fov data/example_fov.png --size 512 --output outputs/example --device cuda
python run.py predict --checkpoint runs/drive/best.pt --image data/hrf_example.jpg --size 512 --tile 512 --overlap 128 --output outputs/tiled --device cuda
```

Exports include the original input, 8-bit probability image, float32 probability array, binary vessels and overlay. Optional `--fov` suppresses saved predictions outside the provided view. Tiling averages overlapping original-resolution logits before sigmoid and covers all image edges; it changes the model context relative to whole-image resizing. `--threshold` controls binarization, and `--threads` defaults to 2. Reference vessel labels are not required for inference.

## Repository Structure

```text
msrnet/            Encoder, four core modules, loss, data, metrics and inference
configs/           Paper training and compact CPU configurations
tests/             Formula, gradient, FOV, metrics and workflow checks
run.py             Train, evaluate and predict
prepare_data.py    DRIVE adapter, generic manifests, groups and held-out folds
demo.py            Synthetic training and offline probability explorer
demo.html          Prepared interactive demonstration
docs/              Preview, demo summary and full-model execution profile
IMPLEMENTATION.md  Equation mappings and explicit implementation choices
DEMO.md            Controls, commands and interpretation
VALIDATION.md      Completed checks and experimental scope
CITATION.cff       Software citation metadata
CITATION.bib       Manuscript title without invented publication metadata
```

## Validation

Completed CPU checks cover pixel-unit flow warping and gradients, coordinate/normalization attention, five-output deep supervision, signed-distance loss, paired FOV transforms, subject separation, ROC ties, epoch recovery, tiled original-size inference and the demo. See [VALIDATION.md](VALIDATION.md). This source package has not reproduced the paper's real-dataset scores or its parameter/FLOP table.

## Citation

The provided PDF does not list article authors, a confirmed publication year, journal or DOI. [CITATION.bib](CITATION.bib) records its verified title only. Add verified publication metadata before using it in a manuscript bibliography. [CITATION.cff](CITATION.cff) identifies the software project rather than inventing an article author list.

## License

A software license has not been assigned in this package. The rights holder can add the intended code license before distribution. Dependency licenses remain applicable to their respective projects.
