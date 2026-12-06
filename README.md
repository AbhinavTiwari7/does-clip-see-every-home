# Does CLIP See Every Home Equally?

**Measuring and reducing income and geographic gaps in zero-shot vision-language models**

![Same object, different homes](figures/hero.png)

Vision-language models like CLIP are trained on hundreds of millions of web images,
and the web over-represents wealthy countries. This project asks a simple question:

> **When a model looks at an everyday object (a stove, a toothbrush, a bed), does it
> recognise it equally well in a home earning $30 a month and in a home earning $10,000 a month?**

I evaluate several CLIP-style models on **Dollar Street**, a dataset of household
objects photographed in homes across 60+ countries, each labelled with the household's
monthly income. Then I test two cheap ways to close the gap: better prompts, and a few
labelled examples from more diverse homes.

## Research questions

| | Question | Experiment |
|---|---|---|
| **RQ1** | How large is the accuracy gap between the poorest and richest homes? | Zero-shot accuracy by income quartile and region, with 95% confidence intervals |
| **RQ2** | Do bigger models or more training data shrink the gap? | Compare OpenAI CLIP B/32 and L/14, OpenCLIP (LAION-2B) and SigLIP (WebLI) |
| **RQ3** | Can prompt engineering alone close the gap? | 4 prompt variants, including prompts that name the image's country |
| **RQ4** | Does *who* the training examples come from matter? | Few-shot linear probes trained on rich-only vs income-diverse examples, **matched in number** |

## Results

<!-- RESULTS:START -->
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
<!-- RESULTS:END -->

### Key findings

<!-- Write 3-4 bullet points in your own words after looking at the numbers and figures. For example:
- The best model is X pp less accurate on the poorest quartile than on the richest (95% CI [a, b]).
- Scaling from B/32 to L/14 raises accuracy everywhere but does / does not shrink the gap.
- Country-aware prompts help by X pp on Q1 ...
- With k=16, income-diverse shots improve Q1 accuracy by X pp over rich-only shots at the same cost.
Report what you actually find, including results that go against your expectations. -->

| | |
|---|---|
| ![](figures/fig1_acc_vs_income.png) | ![](figures/fig3_prompt_variants.png) |
| *Accuracy falls with household income (shaded: 95% CI).* | *Prompt variants for the best model.* |
| ![](figures/fig5_few_shot.png) | ![](figures/fig2_by_region.png) |
| *Few-shot: rich-only vs diverse training shots.* | *Accuracy by world region.* |

**Failure cases from the poorest quartile:** see [`figures/failures.png`](figures/failures.png).

## Method

- **Data.** Dollar Street ([Gaviria Rojas et al., NeurIPS 2022](https://openreview.net/forum?id=qnfYsave0U4)).
  Each image's household topics are the labels. I keep topics with at least 20 images,
  and a prediction counts as correct if it matches any of the image's topics.
- **Zero-shot.** Image and prompt embeddings are cosine-compared; the class with the highest
  similarity is the prediction. All embeddings are cached once per model, so every experiment
  after that runs on a CPU in seconds.
- **Statistics.** Images from one home share lighting, camera and household, so they are not
  independent. All confidence intervals use a **cluster bootstrap over homes** (1,000 resamples).
  I also report Spearman's ρ between household income and per-home accuracy.
- **Few-shot probe.** Homes are split 50/50 into train and test (no home appears in both).
  For each class I draw the same number of training images either from rich training homes only
  (income at or above the median) or from all training homes, fit a logistic regression on the
  frozen embeddings, and repeat over 5 seeds.

## Reproduce

Everything runs on a free Colab GPU: open [`notebooks/run_all.ipynb`](notebooks/run_all.ipynb).
Or locally:

```bash
pip install -r requirements.txt
python scripts/download_data.py --out data
python scripts/extract_features.py --csv data/dollar_street_test.csv --images data/images \
    --models ViT-B-32:openai,ViT-L-14:openai,ViT-B-16:laion2b_s34b_b88k,ViT-B-16-SigLIP:webli
python scripts/run_zero_shot.py
python scripts/run_few_shot.py --model ViT-B-16__laion2b_s34b_b88k
python scripts/make_figures.py
python scripts/make_gallery.py --model ViT-B-16__laion2b_s34b_b88k
pytest -q   # tests on a synthetic dataset, no GPU needed
```

## Repository structure

```
src/geofair/        data loading, metrics (cluster bootstrap), zero-shot, few-shot, plots
scripts/            one script per pipeline step
notebooks/          Colab notebook that runs everything
tests/              unit tests + an end-to-end test on synthetic data
results/            CSV tables (committed)
figures/            all plots (committed)
report/             short write-up (report.md / report.pdf)
```

## Limitations

- Income is a proxy. It is correlated with country, region, photo quality and the photographer,
  so this project measures *association*, not the cause of the gap.
- Dollar Street topics can be ambiguous or overlap (e.g. "cups" vs "drinking glasses"), which adds
  label noise to every income group.
- The country-aware prompt uses the image's metadata at test time, which a real application may not have.
- The Hugging Face test split is a subset of the full dataset; numbers may differ on the full release.

## Citation

Dataset: W. A. Gaviria Rojas et al. *The Dollar Street Dataset: Images Representing the Geographic and
Socioeconomic Diversity of the World.* NeurIPS 2022 Datasets and Benchmarks Track. CC-BY 4.0.

Models: Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), 2021;
Cherti et al., *Reproducible scaling laws for contrastive language-image learning* (OpenCLIP), 2023;
Zhai et al., *Sigmoid Loss for Language Image Pre-Training* (SigLIP), 2023.

## License

Code: MIT (see [LICENSE](LICENSE)). The dataset keeps its own license.
