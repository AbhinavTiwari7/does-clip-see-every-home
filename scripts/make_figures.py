"""Make all figures and the results tables, and write them into README.md.

    python scripts/make_figures.py --results results --figures figures
"""

import argparse
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from geofair import plots  # noqa: E402
from geofair.data import QUARTILE_LABELS  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def short(tag: str) -> str:
    name, pre = tag.split("__", 1)
    return f"{name} ({pre})"


def pct(x):
    return "n/a" if pd.isna(x) else f"{100 * x:.1f}"


def results_markdown(summary: pd.DataFrame, best: str, fewshot: pd.DataFrame | None) -> str:
    base = summary[summary["prompt"] == "plain"].sort_values("acc", ascending=False)
    lines = [
        "**Zero-shot, plain prompt (`a photo of a {class}.`)** - top-1 accuracy (%), 95% CI from resampling homes.",
        "",
        "| Model | Overall | Q1 (poorest) | Q4 (richest) | Gap Q4-Q1 (pp) [95% CI] | Relative gap | Spearman ρ (income vs home acc.) |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in base.iterrows():
        rho = r.get("spearman_income_vs_home_acc", float("nan"))
        lines.append(
            f"| {short(r['model'])} | {pct(r['acc'])} | {pct(r['acc_Q1'])} | {pct(r['acc_Q4'])} | "
            f"{100 * r['gap_Q4_minus_Q1']:+.1f} [{100 * r['gap_lo']:+.1f}, {100 * r['gap_hi']:+.1f}] | "
            f"{r['relative_gap_pct']:.0f}% | {rho:.2f} |"
        )
    lines += ["", f"**Prompt variants for {short(best)}**", "",
              "| Prompt | Overall | Q1 | Q4 | Gap (pp) |", "|---|---|---|---|---|"]
    for _, r in summary[summary["model"] == best].sort_values("prompt").iterrows():
        lines.append(f"| `{r['prompt']}` | {pct(r['acc'])} | {pct(r['acc_Q1'])} | {pct(r['acc_Q4'])} | "
                     f"{100 * r['gap_Q4_minus_Q1']:+.1f} |")
    if fewshot is not None and not fewshot.empty:
        k = fewshot["k"].max()
        f = fewshot[fewshot["k"] == k]
        lines += ["", f"**Few-shot linear probe, k = {k} per class (mean ± std over seeds)**", "",
                  "| Training shots from | Overall | Q1 (poorest) | Q4 (richest) |", "|---|---|---|---|"]
        for regime in ["rich_only", "diverse"]:
            g = f[f["regime"] == regime].set_index("group")
            if g.empty:
                continue
            cell = lambda grp: f"{100 * g.loc[grp, 'acc_mean']:.1f} ± {100 * g.loc[grp, 'acc_std']:.1f}"  # noqa: E731
            lines.append(f"| {regime} | {cell('all')} | {cell(QUARTILE_LABELS[0])} | {cell(QUARTILE_LABELS[-1])} |")
    return "\n".join(lines)


def update_readme(md: str):
    path = os.path.join(ROOT, "README.md")
    with open(path) as f:
        text = f.read()
    new = re.sub(r"(<!-- RESULTS:START -->).*?(<!-- RESULTS:END -->)",
                 lambda m: f"{m.group(1)}\n{md}\n{m.group(2)}", text, flags=re.S)
    with open(path, "w") as f:
        f.write(new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--min-bin-images", type=int, default=30)
    ap.add_argument("--no-readme", action="store_true")
    args = ap.parse_args()
    R, F = args.results, args.figures

    summary = pd.read_csv(os.path.join(R, "zero_shot_summary.csv"))
    by_q = pd.read_csv(os.path.join(R, "zero_shot_by_quartile.csv"))
    by_region = pd.read_csv(os.path.join(R, "zero_shot_by_region.csv"))
    by_bin = pd.read_csv(os.path.join(R, "zero_shot_by_income_bin.csv"))

    plain = summary[summary["prompt"] == "plain"]
    best = plain.loc[plain["acc"].idxmax(), "model"]

    b = by_bin[(by_bin["prompt"] == "plain") & (by_bin["n_images"] >= args.min_bin_images)].copy()
    b["model"] = b["model"].map(short)
    plots.acc_vs_income(b, os.path.join(F, "fig1_acc_vs_income.png"))

    r = by_region[(by_region["prompt"] == "plain") & (by_region["model"] == best)]
    if r["region"].nunique() > 1:
        plots.region_bars(r, os.path.join(F, "fig2_by_region.png"), f"Accuracy by region - {short(best)}")

    q = by_q[by_q["model"] == best]
    plots.quartile_bars(q, "prompt", os.path.join(F, "fig3_prompt_variants.png"),
                        f"Do better prompts close the gap? - {short(best)}")

    q_models = by_q[by_q["prompt"] == "plain"].copy()
    q_models["model"] = q_models["model"].map(short)
    plots.quartile_bars(q_models, "model", os.path.join(F, "fig4_models_by_quartile.png"),
                        "Zero-shot accuracy by income quartile")

    fewshot = None
    fs_path = os.path.join(R, "few_shot_summary.csv")
    if os.path.exists(fs_path):
        fewshot = pd.read_csv(fs_path)
        plots.few_shot_gap(fewshot, os.path.join(F, "fig5_few_shot.png"),
                           "Few-shot probe: where the training shots come from")

    md = results_markdown(summary, best, fewshot)
    with open(os.path.join(R, "RESULTS.md"), "w") as f:
        f.write(md + "\n")
    if not args.no_readme:
        update_readme(md)
    print(md)
    print(f"\nFigures in {F}/, tables in {R}/RESULTS.md")


if __name__ == "__main__":
    main()
