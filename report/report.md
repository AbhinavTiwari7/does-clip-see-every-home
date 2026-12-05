---
title: "Does CLIP See Every Home Equally? Income and Geographic Gaps in Zero-Shot Vision-Language Models"
author: Abhinav Tiwari, SRMIST
date: "December 2026"
---

<!-- Target length: 3-4 pages including figures. Convert to PDF with:
     pandoc report/report.md -o report/report.pdf
     Fill every [ ... ] with your own numbers and words. Delete these comments before exporting. -->

## Abstract

[3-5 sentences: the problem (web-trained vision models may work worse for poorer homes), what you
did (evaluated N models on Dollar Street, tested prompts and few-shot data), the main number
(e.g. "the best model is X pp less accurate on the poorest quartile"), and the main takeaway.]

## 1. Introduction

[Why this matters: these models are used as general-purpose image recognisers worldwide. One
paragraph on prior work: Dollar Street paper (ImageNet models degrade with income); De Vries et al.
2019 ("Does object recognition work for everyone?"). State the four research questions.]

## 2. Setup

**Data.** [Number of images, homes, countries and classes after filtering. How labels and
correctness are defined (multi-label, top-1).]

**Models.** [Table: model, architecture, pretraining data.]

**Metrics.** [Top-1 accuracy per income quartile and region; gap = Q4 - Q1; home-level cluster
bootstrap for 95% CIs; Spearman's ρ between income and per-home accuracy. One sentence on
why images from the same home are not independent.]

## 3. Results

### 3.1 How big is the gap? (RQ1, RQ2)
[Insert Figure 1 and the main table. Describe the trend. Does a bigger model / more data reduce
the gap in absolute terms (pp) and in relative terms (%)?]

### 3.2 Can prompts close the gap? (RQ3)
[Insert Figure 3. Which variant helps the poorest quartile most? Does it also help the richest
quartile (so the gap stays) or mainly the poorest (so the gap shrinks)?]

### 3.3 Does the source of training examples matter? (RQ4)
[Insert Figure 5. At equal k, compare rich-only vs diverse shots on Q1 and Q4.]

### 3.4 Failure analysis
[Insert the failure gallery. Group errors into 2-3 types you observe yourself, for example:
objects that look different (open-fire stove vs gas hob), cluttered or dark scenes, ambiguous labels.]

## 4. Limitations
[Income as a proxy; label noise; test-split subset; country prompt uses metadata.]

## 5. Conclusion and next steps
[2-3 sentences. What you would do with more time: e.g. fine-tuning with a fairness objective,
testing newer models, per-class analysis, the full dataset.]

## References
1. W. A. Gaviria Rojas et al. The Dollar Street Dataset. NeurIPS 2022 Datasets and Benchmarks.
2. T. De Vries, I. Misra, C. Wang, L. van der Maaten. Does Object Recognition Work for Everyone? CVPR Workshops 2019.
3. A. Radford et al. Learning Transferable Visual Models From Natural Language Supervision. ICML 2021.
4. M. Cherti et al. Reproducible Scaling Laws for Contrastive Language-Image Learning. CVPR 2023.
5. X. Zhai et al. Sigmoid Loss for Language Image Pre-Training. ICCV 2023.
