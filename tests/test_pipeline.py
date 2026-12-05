import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))

from geofair.data import load_metadata, parse_income, parse_topics, read_saved_metadata, save_metadata  # noqa: E402
from geofair.few_shot import matched_shots, run_few_shot  # noqa: E402
from geofair.metrics import cluster_bootstrap_ci, disparity_summary, topk_correct  # noqa: E402
from geofair.zero_shot import country_conditioned_scores, zero_shot_scores  # noqa: E402
from synthetic import make_dataset, make_features  # noqa: E402


def test_parsers():
    assert parse_income("$1,234") == 1234.0
    assert parse_income(56) == 56.0
    assert np.isnan(parse_income(""))
    assert parse_topics('["a", "b"]') == ["a", "b"]
    assert parse_topics("['a', 'b c']") == ["a", "b c"]
    assert parse_topics("a, b") == ["a", "b"]
    assert parse_topics(["x"]) == ["x"]


def test_topk_correct_multilabel():
    scores = np.array([[0.9, 0.1, 0.0], [0.1, 0.2, 0.7]])
    assert topk_correct(scores, [[0], [1]], 1).tolist() == [True, False]
    assert topk_correct(scores, [[0], [1]], 2).tolist() == [True, True]
    assert topk_correct(scores, [[1, 0], [2]], 1).tolist() == [True, True]


def test_cluster_bootstrap_contains_mean():
    rng = np.random.default_rng(0)
    c = rng.random(500) < 0.6
    homes = np.repeat(np.arange(50), 10)
    m, lo, hi = cluster_bootstrap_ci(c, homes, n_boot=500)
    assert lo <= m <= hi and abs(m - c.mean()) < 1e-12


def test_matched_shots_equal_counts():
    rng = np.random.default_rng(0)
    y = np.array([0] * 10 + [1] * 3 + [2] * 6)
    a, b = matched_shots(y, np.arange(0, 19, 2), np.arange(19), 4, rng)
    assert len(a) == len(b)
    for c in np.unique(y):
        assert (y[a] == c).sum() == (y[b] == c).sum()


def test_country_scores_match_plain_when_identical():
    rng = np.random.default_rng(0)
    img, txt = rng.normal(size=(20, 8)), rng.normal(size=(5, 8))
    countries = np.array(["A", "B"] * 10)
    s1 = zero_shot_scores(img, txt)
    s2 = country_conditioned_scores(img, countries, {"A": txt, "B": txt}, txt)
    assert np.allclose(s1, s2, atol=1e-5)


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    root = tmp_path_factory.mktemp("ds")
    csv, img_dir = make_dataset(str(root))
    df, classnames = load_metadata(csv, img_dir, min_images_per_class=5)
    feat_dir = os.path.join(root, "features")
    save_metadata(df, classnames, feat_dir)
    df2, _ = read_saved_metadata(feat_dir)
    tag = make_features(df2, classnames, feat_dir)
    return root, df2, classnames, feat_dir, tag


def test_load_metadata(synthetic):
    _, df, classnames, _, _ = synthetic
    assert len(classnames) == 8
    assert set(df["income_quartile"]) == {"Q1 (poorest)", "Q2", "Q3", "Q4 (richest)"}
    assert df["home"].nunique() == 60
    assert df["path"].map(os.path.exists).all()


def test_gap_is_detected(synthetic):
    _, df, _, feat_dir, tag = synthetic
    from geofair.zero_shot import load_features
    feats, extra = load_features(feat_dir, tag)
    s = zero_shot_scores(feats.astype(np.float32), extra["texts"]["plain"])
    out = disparity_summary(df, topk_correct(s, df["label_idx"].tolist(), 1), n_boot=200)
    assert out["gap_Q4_minus_Q1"] > 0.1
    assert out["gap_lo"] > 0
    assert out["spearman_income_vs_home_acc"] > 0


def test_few_shot_runs(synthetic):
    _, df, _, feat_dir, tag = synthetic
    from geofair.zero_shot import load_features
    feats, _ = load_features(feat_dir, tag)
    res = run_few_shot(feats.astype(np.float32), df, k_values=[2, 8], seeds=[0, 1])
    assert set(res["regime"]) == {"rich_only", "diverse"}
    n = res[res["group"] == "all"].groupby(["seed", "k", "regime"])["n_train"].first().unstack()
    assert (n["rich_only"] == n["diverse"]).all()


def test_scripts_end_to_end(synthetic, tmp_path):
    root, _, _, feat_dir, tag = synthetic
    res, figs = str(tmp_path / "results"), str(tmp_path / "figures")
    run = lambda *a: subprocess.run([sys.executable, *a], check=True, cwd=ROOT)  # noqa: E731
    run("scripts/run_zero_shot.py", "--features", feat_dir, "--out", res, "--n-boot", "100")
    run("scripts/run_few_shot.py", "--features", feat_dir, "--model", tag, "--k", "2,4", "--seeds", "2", "--out", res)
    run("scripts/make_figures.py", "--results", res, "--figures", figs, "--no-readme")
    run("scripts/make_gallery.py", "--features", feat_dir, "--results", res, "--model", tag, "--out", figs)
    for f in ["fig1_acc_vs_income.png", "fig2_by_region.png", "fig3_prompt_variants.png",
              "fig4_models_by_quartile.png", "fig5_few_shot.png", "hero.png", "failures.png"]:
        assert os.path.exists(os.path.join(figs, f)), f
    summary = pd.read_csv(os.path.join(res, "zero_shot_summary.csv"))
    assert set(summary["prompt"]) == {"plain", "ensemble", "home", "country"}
