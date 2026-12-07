# Implementation Notes

The supplied 18-page manuscript defines MSRE, CAAM, IFEM and a recurrent decoder, but does not specify all channel widths, stage connections, preprocessing or split identifiers. This document distinguishes that specification from explicit choices made for this executable package. An archived implementation and experimental checkpoint were not supplied for comparison.

## Encoder and feature routing

The backbone is torchvision-compatible **VGG16 without batch normalization in its backbone convolutions**. The classification layers are not instantiated. Pooling outputs after VGG blocks 2-5 yield channels `[128,256,512,512]` at strides `[4,8,16,32]`, consistent with the four labeled spatial scales in Fig. 2. The PDF also describes four backbone stages and draws five backbone tensors; their exact boundaries are not fully identified.

Each scale is projected to a shared width of 32. Four MSRE blocks process fine-to-coarse features, adding the resized preceding recurrent feature before each later block. CAAM then processes each scale. At the IFEM input, a learned four-way softmax aligns and combines all CAAM scales for each destination scale. These phase-level connections interpret the dashed interactions in Fig. 2; the article does not provide their exact tensor equations. Set `cross_scale=false` to disable IFEM cross-scale mixing. Encoder recurrent additions remain enabled.

The decoder processes IFEM features coarse-to-fine, using one shared RCAD cell with a zero initial state. Four 1x1 heads predict stage logits, and a learned 1x1 projection of their concatenation predicts the fused output. Fusion weights start at one quarter each. `shared_decoder=false` uses separate cells as an optional implementation variant. Stage heads and width projections are not shared.

Images are converted to RGB floats and normalized by ImageNet mean/std inside the model when `normalize=true`. Right/bottom replication padding reaches a multiple of 32; full-resolution logits are cropped back to the original network input shape. The PDF does not give normalization, input resolution or hidden width. `paper.json` chooses 512-pixel inputs and width 32. `demo` keeps the same 2/2/3/3/3 VGG convolution counts with widths `[8,16,24,32,32]`; it is a compact architecture, not pretrained VGG16.

The complete paper configuration here has **15,014,982 trainable parameters**. The PDF reports 8.14 million. Full VGG16 feature layers alone contain about 14.7 million, so this release does not claim to recover that table's exact backbone truncation or parameter count. FLOPs and the reported inference speed have not been reproduced.

## MSRE: Eqs. (1)-(6), Fig. 3

The module applies a 1x1 convolution, BN and ReLU, then independent parallel 3x3 convolutions. Their outputs and the stem are concatenated. A 1x1 projection of this concatenation and an additional 3x3 branch form a second three-part concatenation with the first branch. The undefined `F_b1` term in Eq. (3) is interpreted as the first branch feature. Eq. (3) indicates a 1x1 middle projection, while Fig. 3 labels a related middle operation 3x3; this implementation follows the equation for that projection.

Spatial attention uses channel-wise average/max maps, a 7x7 convolution and sigmoid; channel attention uses spatial average pooling, a two-layer 1x1 bottleneck and sigmoid. They run in parallel, are added and projected before the input residual is added. Spatial pooling is across channels to preserve HxW attention; interpreting the prose as global spatial pooling would remove this localization. Hidden attention widths are at least four channels.

Convolutions denoted `Conv` in `modules.py` include BN/ReLU; attention logits use plain convolutions and sigmoid as appropriate. Singleton training features use running BN statistics to support small software-test inputs.

## CAAM: Eqs. (7)-(12), Fig. 4

Width and height averages produce tensors of shape `BxCxHx1` and `BxCx1xW`. They are transposed/aligned and concatenated along the coordinate axis, then projected and split back into the two axes. Unlike a global channel gate, both retain their position-dependent coordinate.

Fig. 4 includes BN and swish, whereas Eq. (9) says ReLU. The default uses BN plus hard-swish; `coordinate_activation=relu` selects the equation's alternative. The reduction ratio is 16, with a minimum bottleneck width of four. Each axis expands back to C channels, passes through a residual SE unit as drawn in Fig. 4, then sigmoid. SE is `u + u*sigmoid(MLP(GAP(u)))`; the outer coordinate gates multiply the original feature exactly as Eq. (12). Reduction ratios and the explicit SE residual choice are recorded release settings.

## IFEM: Eqs. (13)-(16), Fig. 5

A 1x1 projection feeds three parallel 3x3, 1x3 and 3x1 convolutions, each followed by BN. Their feature maps are added rather than concatenated, implementing the asymmetric receptive-field fusion of Eqs. (13)-(14).

Normalization-based attention applies BN to this sum and builds channel importance from its learned BN scale. It uses `abs(gamma)/max(sum(abs(gamma)),1e-6)` and returns `feature * sigmoid(BN(feature)*importance)`. The text specifies feature gating; Fig. 5 places a skip multiplication before sigmoid. This implementation follows the text's feature-weighting interpretation. Eq. (16) writes a signed scale ratio; absolute values avoid cancellation/zero denominators and the normalized weights remain differentiable.

The manuscript mentions a sparsity penalty but gives no coefficient in the final objective. Paper training therefore uses no extra sparsity term. `training.nam_l1` can explicitly add a mean absolute BN-scale penalty if an experiment requires it; its default is zero.

## RCAD: Eqs. (17)-(21), Fig. 6

The previous hidden state is bilinearly resized to the current skip feature size. A 3x3 feature transform plus a 3x3 two-channel predictor estimates flow from concatenated state/skip features. Its final layer starts at zero, so the initial flow is identity. Displacements are unconstrained and measured in destination-grid pixels, ordered `(x,y)`.

`warp_pixels` performs backward sampling at `p + flow(p)` using bilinear `grid_sample`, `align_corners=false`, border padding and pixel-center normalization. The normalization is `2*(coordinate+0.5)/size-1`; one positive x pixel samples the next column. A reference test checks zero flow, one-pixel translation, boundary behavior and gradients. Coordinate arithmetic preserves float64 in the reference test.

The recurrent update is `ReLU(K_state(warp(hidden)) + K_skip(skip))`, followed by channel-then-spatial CBAM. The channel gate uses shared average/max MLPs, and the spatial gate uses average/max channel maps and 7x7 convolution. The cell implements a convolutional RNN over **feature scales**, not video time; it is neither a GRU nor an LSTM. The PDF does not identify the recurrent gate type or all parameter-sharing details, so the additive recurrence follows Eq. (18) and shared parameters follow Eqs. (20)-(21).

## Deep supervision and boundary objective

The output contains four stage predictions ordered coarse-to-fine, followed by the fused result. Each is restored to the network input dimensions. Eqs. (22)-(25) are implemented as the **sum** of five losses, each `0.99*BCEWithLogits + 0.01*boundary`. BCE and boundary terms are means over valid FOV pixels; there is no Dice loss or automatic positive-class reweighting.

Eq. (24) and its prose mix a boundary-quality symbol with binary ground-truth indicators without defining a trainable distance construction. This release uses the signed-distance surface formulation associated with cited boundary loss [66]: multiply the continuous foreground probability by a ground-truth signed-distance map and average. Using only a fixed binary indicator on both sides would not supply the intended prediction gradient. The [boundary-loss reference](https://github.com/LIVIAETS/boundary-loss) documents continuous probability/distance-map multiplication.

Distances use Euclidean pixel units after image/label/FOV transforms. For foreground mask M, the map is `EDT(~M)*(~M) - (EDT(M)-1)*M`; outer pixels are positive, inner boundary pixels zero, and deeper foreground negative. FOV-invalid pixels are excluded. Empty foreground and foreground occupying the whole valid region use zero distance supervision because no meaningful two-class interface is present; BCE still trains them. An entirely invalid example contributes zero. Distances are not divided by image size, so input-size changes also affect the boundary-term scale. The boundary term can legitimately be negative.

## Training, data and evaluation

The manuscript states SGD, momentum 0.9, initial learning rate 0.001, weight decay 0.001, cosine annealing, batch size 8 and 1000 epochs. The release uses per-update cosine decay with minimum zero and seed 42. Paper training is float32. Gradient clipping is optional and disabled unless configured. No particular pretrained checkpoint is stated; initialization is random unless `--encoder-weights` is supplied. The local loader is tested with a synthetic compatible state dictionary, not a downloaded external model.

For training, random crops are taken if both source dimensions are large enough; smaller inputs are resized. Paired affine transforms use angles +/-20 degrees, translations +/-5%, scale 0.9-1.1 and horizontal shear +/-10 degrees, followed by independent mirror flips. Image interpolation is bilinear, masks nearest-neighbor, and introduced borders invalid. These augmentation ranges are release choices. The PDF mentions sample synthesis without a reproducible recipe; no unspecified synthetic-image generation is applied to real-data training. Procedural demo synthesis is a separate software example.

DRIVE preparation retains its available official training/test folders and first observer. The PDF describes random 20/20 partitions without IDs. STARE fold construction is group-based, with inner validation held out separately. CHASE left/right eyes should be grouped by subject; HRF partitions and stratification require user-supplied source metadata. The generic utility does not reconstruct the unpublished random split identifiers.

Training and validation use supplied FOV masks; absent masks explicitly mean whole-image supervision. Evaluation defaults to FOV scope and rejects missing FOVs instead of silently including black background. Whole-image results require `--scope all`. Neither the PDF's FOV evaluation policy nor threshold selection is fully specified. This code fixes threshold 0.5 unless explicitly supplied, accumulates a dataset-level confusion matrix, and computes AUC from raw probabilities without per-image min/max scaling. Undefined denominators and single-class AUC are null. Histogram AUC is optional and labeled approximate by `AUC_mode`; exact AUC retains arrays in memory.

Evaluation/prediction resize logits to original dimensions before sigmoid. Optional overlapping tiles average logits before sigmoid. These two input protocols have different context and are not numerically interchangeable. Stored 8-bit probability images are visual exports; metric computation uses the float probabilities.

Checkpoint recovery stores epoch, optimizer and RNG/generator states. The signature includes config, worker count, manifests and their hashes; it does not hash every referenced image. Saved epoch-boundary continuation is verified exactly on CPU with zero workers. Other devices/library versions need separate checks.

The source PDF has a generic LaTeX class header and no article author list, DOI or confirmed venue/year. The release preserves its title without treating comparison-table years or local folder dates as publication metadata. The implementation choices above must be considered when comparing this package to archived experimental results.
