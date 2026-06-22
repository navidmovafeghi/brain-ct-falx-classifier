# Brain CT Falx-Level Slice Classifier

A deep learning pipeline that localizes the **falx cerebri level** in axial brain CT
slices, classifying each slice as **Above**, **Falx-visible**, or **Below**. This
slice-level classification is the upstream stage for automated **midline-shift
estimation** in a brain-CT triage system.

Built on the IAAA Brain CT (BCT) dataset. The full, illustrated pipeline report —
dataset analysis, task definition, evaluation protocol, and five iterative
experiments — is in [`pipeline_report.html`](pipeline_report.html) (open it in a
browser). The Jupyter notebooks for preprocessing and every experiment are under
[`notebooks/`](notebooks/) (outputs cleared; reported results are summarized below
and in the report).

---

## Repository structure

```
.
├── pipeline_report.html              # Full illustrated report (open in a browser)
├── notebooks/
│   ├── 01-preprocessing.ipynb        # DICOM → (3, 256, 256) tensor pipeline
│   ├── exp1-baseline.ipynb           # EfficientNet-B0 baseline (92.57% bal. acc.)
│   ├── exp2-regularized.ipynb        # Staged fine-tuning + stronger regularization
│   ├── exp3-moderate-regularization.ipynb
│   ├── exp4-falx-recall-recovery.ipynb   # Recall-aware checkpointing (Falx recall 0.94)
│   └── exp5-2p5d-brain-window.ipynb  # 2.5D neighboring-slice input representation
└── README.md
```

GitHub renders notebooks directly, so each experiment's code is viewable in the
browser. Notebook outputs are cleared for a clean diff and smaller repo; the metrics
and plots are captured in the pipeline report.

---

## Results at a glance

| Metric | Result |
| --- | --- |
| Balanced accuracy (best checkpoint) | **92.57%** |
| Raw accuracy | 92.64% |
| Falx-visible recall (best, recall-aware run) | **0.94** |
| Above ↔ Below cross-boundary errors | **0** |
| Train–val generalization gap (after staged fine-tuning) | ~4% (from ~8%) |

Evaluated on a held-out validation set of 1,005 slices from 36 series, using a
leakage-safe split.

---

## Problem

Brain CT series are stacks of axial slices. The falx cerebri is only anatomically
visible in a contiguous middle band of each series, and midline-shift measurement is
only meaningful on those slices. The model must identify that band reliably while
never confusing superior (Above) and inferior (Below) regions — an anatomical
ordering failure that would be unsafe downstream.

## Dataset

- **IAAA Brain CT (BCT)** dataset: 320 unique patients, 338 CT series, 7,508 axial slices.
- Two distinct scanner sources with **different z-coordinate conventions**, so
  absolute z-position cannot be used as a feature — the model learns from image
  content only.
- Slice-level falx labels derived from annotation keypoints: Above 38.9% /
  Falx-visible 37.2% / Below 23.9%.

## Preprocessing pipeline

DICOM → model-ready tensors `(3, 256, 256) float32`:

1. Morphological **body segmentation** (dynamic closing kernel) to isolate the head.
2. **XY spacing normalization** to 0.5 mm/pixel (linear interpolation).
3. **Background masking** to -2048 HU (air) so background does not skew statistics.
4. **Series-consistent bounding-box crop** to preserve inter-slice alignment.
5. **3-channel HU windowing** — brain (WL 40 / WW 80), subdural (WL 80 / WW 200),
   soft tissue (WL 40 / WW 380) — analogous to RGB, enabling ImageNet transfer learning.
6. **Tissue-only z-score normalization** (per slice, per channel).
7. **Aspect-ratio-preserving pad + resize** to 256×256.

## Model & training

- **EfficientNet-B0** backbone, ImageNet pretrained, custom dropout + linear head (3 classes).
- **AdamW**, cosine LR schedule, cross-entropy with label smoothing, AMP fp16 on a T4 GPU.
- **Series-level, scanner-source–stratified split** to prevent slice-adjacency
  leakage (verified zero series overlap between train and validation).
- Anatomically safe augmentation only (horizontal flip, small rotation, mild
  noise/translation) — no vertical flip or color jitter.

## Experiments

| Exp | Change | Val Bal Acc | Key finding |
| --- | --- | --- | --- |
| 1 | EfficientNet-B0 baseline, full fine-tuning, dropout 0.3 | **0.9257** | Strong baseline; errors only at adjacent boundaries; ~8% overfitting gap. |
| 2 | Staged fine-tuning, dropout 0.5, differential LR | 0.9213 | Cut overfitting gap to 4.02%; Falx recall dropped to 0.89. |
| 3 | Moderate regularization, dropout 0.4, mild class weights | 0.9244 | Recovered accuracy at a 4.05% gap; Falx recall 0.89. |
| 4 | Recall-aware checkpointing, Falx-weighted loss | 0.8969 | **Falx recall up to 0.94**; over-predicted Falx, Below recall fell. |
| 5 | 2.5D neighboring-slice input (prev/center/next brain windows) | *in progress* | Tests through-plane anatomical context with no preprocessing rerun. |

The experiments form a controlled ablation: each run changes one axis
(regularization, loss weighting, or input representation) against the same split and
preprocessing, so improvements are directly attributable.

## Key engineering decisions

- **Balanced accuracy** as the checkpoint metric (not raw accuracy) so the smaller
  Below class is not hidden.
- **Series-level splitting** because adjacent slices are highly correlated; slice-level
  splitting would give falsely optimistic metrics.
- **Recall-aware checkpointing** when the downstream task (midline shift) is more
  sensitive to missed falx slices than to overall accuracy.

---

*Full details, confusion matrices, and per-experiment diagnosis are in the
[pipeline report](pipeline_report.html).*
