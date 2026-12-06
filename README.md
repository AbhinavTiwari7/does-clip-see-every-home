# does-clip-see-every-home

Checking whether CLIP-type models recognise everyday objects equally well in poor and rich homes, using the Dollar Street dataset.

![same object in homes with different income](figures/hero.png)

## Idea

Dollar Street has photos of normal household things (stoves, beds, sinks, toothbrushes etc.) taken inside homes in 60+ countries, and each home has its monthly income recorded. So you can directly check if a model's accuracy depends on how rich the home is.

I tested 4 models zero-shot: OpenAI CLIP ViT-B/32 and ViT-L/14, OpenCLIP ViT-B/16 (trained on LAION-2B) and SigLIP ViT-B/16. Then I tried two things to reduce the gap:
- different prompts (4 types, one includes the country name)
- a linear probe with a few labelled examples per class, where the examples come either only from rich homes or from homes of all incomes

## Results

Zero-shot, prompt = `a photo of a {class}.`, top-1 accuracy in %. Q1 = poorest 25% of homes, Q4 = richest 25%. CI = 95% bootstrap interval.

| Model | All | Q1 | Q4 | Gap Q4-Q1 (95% CI) |
|---|---|---|---|---|
| SigLIP ViT-B/16 | 62.7 | 40.8 | 76.6 | 35.8 (31.6 to 40.0) |
| CLIP ViT-L/14 | 61.0 | 44.9 | 73.7 | 28.8 (24.3 to 33.7) |
| OpenCLIP ViT-B/16 | 60.0 | 40.0 | 73.2 | 33.2 (28.9 to 37.8) |
| CLIP ViT-B/32 | 53.1 | 33.8 | 67.5 | 33.7 (29.3 to 38.3) |

Prompts (SigLIP):

| Prompt | All | Q1 | Q4 |
|---|---|---|---|
| a photo of a {class}. | 62.7 | 40.8 | 76.6 |
| average of 8 photo templates | 62.4 | 40.8 | 75.6 |
| a photo of a {class} in a home. | 64.0 | 42.8 | 80.4 |
| a photo of a {class} in a home in {country}. | 63.7 | 43.2 | 78.8 |

Few-shot linear probe on SigLIP features, 16 examples per class, mean ± std over 5 seeds:

| Examples taken from | All | Q1 | Q4 |
|---|---|---|---|
| rich homes only | 65.7 ± 1.6 | 43.6 ± 3.1 | 79.4 ± 1.1 |
| homes of all incomes | 67.3 ± 0.8 | 55.2 ± 3.4 | 74.8 ± 2.4 |

What I take from this:

- All 4 models are much worse on poor homes, 29 to 36 points lower than on rich homes, and none of the intervals come close to zero.
- SigLIP is the best model overall but has the largest gap. ViT-L/14 has the smallest gap and is the best one on the poorest homes. So being more accurate overall didn't make a model fairer here.
- Changing the prompt barely matters. The best prompts add 1-2 points and mostly for the rich homes, so the gap stays.
- The few-shot result is the main one. Same number of examples, but if they come from homes of all incomes, accuracy on the poorest quarter goes from 43.6% to 55.2% and the gap drops from about 36 to about 20 points. Rich homes lose a bit (79.4 to 74.8).

![](figures/fig1_acc_vs_income.png)

![](figures/fig5_few_shot.png)

Other plots: [prompts](figures/fig3_prompt_variants.png), [by region](figures/fig2_by_region.png), [models by quartile](figures/fig4_models_by_quartile.png), [mistakes on the poorest homes](figures/failures.png).

## Details

- Labels are the Dollar Street topics. I only kept topics with at least 20 images. Some images have more than one topic, so a prediction counts as correct if it matches any of them. That's why the bucket photo in the image at the top counts as correct: it's tagged both "kitchen sink" and "dish washing soap".
- Image and text embeddings are computed once per model and saved, so after that everything runs on CPU in seconds.
- Photos from the same home look alike (same light, camera, house), so they aren't independent samples. The confidence intervals resample whole homes instead of single images (1000 resamples).
- Few-shot: homes are split 50/50 into train and test, no home in both. "Rich" = train homes at or above the median income. For each class I take the same number of examples from both pools, so the only difference is where they come from. Logistic regression on frozen embeddings, 5 different splits.

## Running it

Easiest is the Colab notebook [`notebooks/run_all.ipynb`](notebooks/run_all.ipynb) (T4 GPU, around an hour, mostly downloading the 11 GB of images and encoding them).

Locally:

```bash
pip install -r requirements.txt
python scripts/download_data.py --out data
python scripts/extract_features.py --csv data/dollar_street_test.csv --images data/images \
    --models ViT-B-32:openai,ViT-L-14:openai,ViT-B-16:laion2b_s34b_b88k,ViT-B-16-SigLIP:webli
python scripts/run_zero_shot.py
python scripts/run_few_shot.py --model ViT-B-16-SigLIP__webli
python scripts/make_figures.py
python scripts/make_gallery.py --model ViT-B-16-SigLIP__webli
pytest -q
```

The tests use a small fake dataset, so they run without a GPU or the real data.

## Limitations

- Income goes together with a lot of other things (country, camera quality, how the photo was taken), so this shows that accuracy is related to income, not why.
- Some topics overlap, like "cups" and "drinking glasses", which adds noise everywhere.
- The country prompt uses the country from the metadata, which a real app usually wouldn't have.
- I only used the Hugging Face test split, not the full dataset.

## References

- Gaviria Rojas et al., The Dollar Street Dataset, NeurIPS 2022 Datasets and Benchmarks (CC-BY 4.0)
- Radford et al., Learning Transferable Visual Models From Natural Language Supervision, 2021 (CLIP)
- Cherti et al., Reproducible scaling laws for contrastive language-image learning, 2023 (OpenCLIP)
- Zhai et al., Sigmoid Loss for Language Image Pre-Training, 2023 (SigLIP)

Code is MIT licensed.
