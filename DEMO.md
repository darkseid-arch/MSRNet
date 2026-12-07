# Interactive Demo

Download [demo.html](demo.html) and open it locally. All code, input pixels, reference image and five float32 probability maps are embedded. GitHub's file viewer displays HTML source rather than running the demo.

## Controls

- **Output:** select the fused map or stages 1-4, ordered from coarse to fine.
- **Threshold:** binarize actual probabilities at the selected value.
- **Opacity:** blend predicted vessels over the input image.
- **Prediction visibility:** hide/show the overlay without changing probabilities.
- **Reference visibility:** hide/show the synthetic target.

Thresholding and the displayed vessel-pixel count use the embedded FOV, including at threshold zero. Changing controls does not run the neural network in the browser.

## Regenerate

```bash
python -m pip install -r requirements.txt
python demo.py --steps 120 --size 96 --output artifacts/demo
```

Default computation uses CPU, two threads and seed 24. It trains the full compact VGG-shaped encoder, MSRE, CAAM, IFEM, shared flow/RNN decoder and all heads. Six procedural vessel geometries are used for training; seed 901 generates the held-out scene. The preview and overlay come from actual forward predictions, not copied labels. Adam at 0.002 is selected for the short demo; paper training uses SGD as documented in the main README.

```text
MSRNet_Demo.html    Self-contained interactive viewer
demo_preview.png   Input/prediction/reference preview
summary.json       Settings, training losses, duration and synthetic metrics
demo.pt            Compact checkpoint usable by run.py predict
input.png          Synthetic fundus-like input
ground_truth.png   Procedural vessel target
fov.png            Circular view mask
probability.npy    Float32 fused probabilities, zeroed outside FOV
probability.png    Quantized visualization
vessels.png        Binary predicted vessels at threshold 0.5
overlay.png        Input with vessel overlay
stage_1.npy ...    Four stage maps and final map (stage_5)
```

Use the generated checkpoint with the regular prediction entry point:

```bash
python run.py predict --checkpoint artifacts/demo/demo.pt --image artifacts/demo/input.png --fov artifacts/demo/fov.png --size 96 --output outputs/demo_prediction
```

The prepared synthetic loss and scores are in [docs/demo_summary.json](docs/demo_summary.json). They demonstrate executable training/inference on generated images. They do not measure real fundus image accuracy, pathological-case robustness or clinical performance. No patient images, real dataset labels or real-data trained weights are included. Prepared HTML and PNG assets are distributed; the checkpoint can be regenerated and is excluded from the source archive.
