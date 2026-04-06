# AI for Virtual Reconstruction of Ruins

This repository contains a practical baseline system for digitally reconstructing damaged heritage structures from site imagery and structural remains.

## What the system does

The pipeline turns partial visual evidence into **plausible architectural interpretations**:

1. **Evidence extraction** from an RGB image (edges + contours).
2. **Structural mask estimation** for standing remains.
3. **Gap completion** using morphological closure and optional bilateral symmetry.
4. **Hypothesis generation** with confidence scores:
   - conservative (minimal completion)
   - balanced (recommended)
   - ambitious (maximal completion)
5. **Outputs**:
   - overlay visualizations
   - reconstructed masks
   - machine-readable JSON report

## Why this design

For archaeological reconstruction, one “ground truth” rarely exists. This baseline therefore returns multiple ranked interpretations instead of a single deterministic answer.

## Quickstart

```bash
python scripts/reconstruct_ruins.py \
  --image data/input_images/ruin.jpg \
  --out-dir outputs/reconstruction \
  --site-name "Unknown Roman Temple" \
  --use-symmetry
```

## Command options

- `--image`: path to input image (required)
- `--out-dir`: output directory (default: `outputs/reconstruction`)
- `--site-name`: metadata label stored in JSON report
- `--min-area`: filter tiny fragments from mask (default: `120` px)
- `--close-kernel`: closure kernel size for wall completion (default: `9`)
- `--use-symmetry`: enable symmetry-based completion hypothesis

## Output artifacts

For an input image named `ruin.jpg`, outputs include:

- `ruin_edges.png` – edge evidence
- `ruin_base_mask.png` – detected remains mask
- `ruin_conservative_mask.png`
- `ruin_balanced_mask.png`
- `ruin_ambitious_mask.png`
- `ruin_overlay.png` – colorized overlay of hypotheses on original image
- `ruin_report.json` – metadata + scores + geometric summary

## Notes

- This baseline is CPU-friendly and does not require large model downloads.
- Existing deep-learning scripts are kept in `scripts/` and can be integrated later for stronger priors.
