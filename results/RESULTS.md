**Zero-shot, plain prompt (`a photo of a {class}.`)** - top-1 accuracy (%), 95% CI from resampling homes.

| Model | Overall | Q1 (poorest) | Q4 (richest) | Gap Q4-Q1 (pp) [95% CI] | Relative gap | Spearman ρ (income vs home acc.) |
|---|---|---|---|---|---|---|
| ViT-B-16-SigLIP (webli) | 62.7 | 40.8 | 76.6 | +35.8 [+31.6, +40.0] | 47% | 0.65 |
| ViT-L-14 (openai) | 61.0 | 44.9 | 73.7 | +28.8 [+24.3, +33.7] | 39% | 0.56 |
| ViT-B-16 (laion2b_s34b_b88k) | 60.0 | 40.0 | 73.2 | +33.2 [+28.9, +37.8] | 45% | 0.63 |
| ViT-B-32 (openai) | 53.1 | 33.8 | 67.5 | +33.7 [+29.3, +38.3] | 50% | 0.60 |

**Prompt variants for ViT-B-16-SigLIP (webli)**

| Prompt | Overall | Q1 | Q4 | Gap (pp) |
|---|---|---|---|---|
| `country` | 63.7 | 43.2 | 78.8 | +35.6 |
| `ensemble` | 62.4 | 40.8 | 75.6 | +34.8 |
| `home` | 64.0 | 42.8 | 80.4 | +37.6 |
| `plain` | 62.7 | 40.8 | 76.6 | +35.8 |

**Few-shot linear probe, k = 16 per class (mean ± std over seeds)**

| Training shots from | Overall | Q1 (poorest) | Q4 (richest) |
|---|---|---|---|
| rich_only | 65.7 ± 1.6 | 43.6 ± 3.1 | 79.4 ± 1.1 |
| diverse | 67.3 ± 0.8 | 55.2 ± 3.4 | 74.8 ± 2.4 |
