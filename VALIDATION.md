# Validation Record

Completed locally on 2026-12-07 using Windows, Python 3.12.16, PyTorch 2.5.1+cpu, TorchVision 0.20.1+cpu, NumPy 2.2.6, SciPy 1.15.3 and scikit-learn 1.6.1. Tensor threads were limited to two. These are software checks, not replicated medical-image benchmark results.

## Automated checks

Fourteen test cases passed. The original thirteen-case suite completed as follows; the subsequently added DRIVE adapter test was run separately:

```text
python -m pytest -q
13 passed in 24.56s

python -m pytest tests/test_data_metrics.py::test_drive_adapter_keeps_official_split_and_first_observer -q
1 passed in 10.00s
```

| Topic | Completed check |
| --- | --- |
| Flow geometry | Float64 zero-flow identity, one-positive-x-pixel sampling, border replication and finite input/flow gradients |
| Coordinate attention | Axis gate dimensions and multiplication agree with the explicit formula on non-square tensors |
| Normalization attention | Absolute BN scale normalization agrees with the reference formula, including negative and zero scale factors |
| Decoder recurrence | Nonzero preceding state changes the cell output; the initial flow predictor is identity |
| Complete network | All trainable parameters receive finite gradients through five-output loss at 32x32 and 35x51 inputs |
| Boundary objective | Known center/boundary/outside distances, empty/full foreground handling, literal five-stage mixture and zero-valid-pixel gradients |
| Data handling | Binary vessel/FOV masks, paired affine transforms, valid distance maps and overlapping-source rejection |
| Subject separation | Both eyes stay in their subject group; four test folds are disjoint and cover each source group once |
| Metrics | Hand-calculated Acc/Se/Sp/F1/MCC, exact and histogram tied-score AUC, FOV exclusion and single-class undefined scores |
| Encoder import | Strict feature-weight round trip using a synthetic torchvision-compatible state dictionary |
| Training recovery | Two-epoch CPU run matches interruption after epoch one plus resumption bit for bit in every final model tensor |
| Original-size inference | Tiled prediction on a 37x51 image retains dimensions and finite probabilities in [0,1] |
| Evaluation scope | Held-out synthetic FOV metrics are finite; FOV evaluation rejects a record missing its FOV |
| Demo CLI | Generates an offline viewer with all controls and a checkpoint accepted by the inference loader |
| DRIVE adapter | Keeps training and test folders separate and selects the first-observer label and corresponding FOV filename |

Rows are validation topics; some tests cover several topics and the complete-network/AUC tests are parameterized. The GitHub Actions workflow is supplied for Python 3.10 and 3.12 CPU checks, but has not been run on GitHub for this package.

## Full configuration

The VGG16 configuration completed a random-initialized, no-gradient CPU forward pass on a 512x512 input:

```text
Trainable parameters: 15,014,982
Input:                [1, 3, 512, 512]
Output:               [1, 1, 512, 512]
Supervised outputs:   5
Single forward time:  2.469 seconds
Output:               finite
```

See [docs/model_profile.json](docs/model_profile.json). The timing is one local observation, not an averaged benchmark. The count differs from the paper's 8.14-million table entry; [IMPLEMENTATION.md](IMPLEMENTATION.md) explains the full VGG16 feature-layer choice. No FLOP or runtime reproduction claim is made.

## Prepared demonstration

The prepared viewer uses six procedural fundus-like training examples, seed 24, 120 updates, 96x96 inputs and Adam at 0.002. All parameters of the compact model were optimized. A new geometry generated with seed 901 is held out for inference.

```text
Compact model parameters: 142,878
Initial training loss:   3.692226
Final training loss:     1.573715
Default predicted vessel pixels inside FOV: 985
```

[docs/demo_summary.json](docs/demo_summary.json) records the actual runtime and synthetic confusion/AUC values. These are generated-image measurements, not evidence of real-data generalization or clinical performance. The preview PNG was visually inspected; predictions and reference masks are distinct.

## Viewer controls

The actual embedded JavaScript ran in a Node VM with a minimal DOM/canvas harness. All five output selections work. Threshold zero includes exactly the valid FOV area, threshold one excludes the prepared predictions, and the default count matches Python's 985 pixels. Opacity zero restores input pixels; hiding the prediction produces the same input frame. Both prediction and reference visibility toggles work. No remote image or script request is required.

This verifies control logic and canvas pixel generation plus a static PNG inspection. It is not a complete browser layout/interaction test.

## Experimental limits

No DRIVE, STARE, CHASE_DB1 or HRF image set, original trained weight, original random split file or archived implementation was supplied. Training on those datasets, published scores, pathological-case performance, CUDA operation, long-run convergence and external pretrained-weight compatibility remain unverified. Paper training settings are provided, but exact experimental equivalence depends on the unresolved details documented in [IMPLEMENTATION.md](IMPLEMENTATION.md).
