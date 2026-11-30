"""
brp_stats.py
============
Group comparisons that treat the FLY as the unit, while keeping the information
from every bouton and punctum.

Input: all_puncta.csv / all_boutons.csv from quantify_brp.py (or any table with
a 'sample' column = fly, a 'region' column like L-CA / R-LH, and measure columns).

For every measure, separately for each region type (CA, LH):
  1. Superplot: every punctum/bouton as a small dot coloured by fly, each fly's
     median as a large dot, group mean of the fly medians as a bar.
  2. Fly-level test: one value per fly (its median); groups compared with a
     Welch t-test on log values (sizes, intensities) or raw values (counts,
     fractions), and a Mann-Whitney test. n = number of flies.
  3. Mixed model: all puncta/boutons, fly as random effect (left and right
     side of a fly share it), optionally bouton nested in fly and expansion rate
     as a covariate. Gives the group effect as a ratio (log measures) or
     difference, with 95% CI. Uses all data but cannot "inflate" n beyond the
     flies.
  4. Distribution (quantile) comparison: for each fly the 10th, 25th, 50th,
     75th and 90th percentile; groups compared at each percentile (fly = unit).
     Shows WHERE in the distribution a difference lies (e.g. only the largest
     puncta), instead of averaging it away.

Settings: brp_stats.json next to this script (created on the first run).
Output: <OUTPUT_DIR>/stats_results.xlsx (all tests, fly-level table) and one
PNG figure per measure and region type.
"""
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DEFAULTS = {
    "PUNCTA_TABLE": "F:/Cropped/Quantification/all_puncta.csv",
    "BOUTON_TABLE": "F:/Cropped/Quantification/all_boutons.csv",
    "OUTPUT_DIR": "F:/Cropped/Quantification/Stats",
    "GROUP_FROM_SAMPLE": "(Con|Exp)",
    "GROUP_TABLE": None,
    "GROUP_ORDER": ["Con", "Exp"],
    "PUNCTA_COMPARTMENTS": ["bouton"],
    "PUNCTA_MEASURES": {"volume_um3_exp": "log", "integrated_rel": "log", "peak_rel": "log",
                        "sub_peaks": "raw", "core_fraction": "raw", "size_long_um": "log"},
    "BOUTON_MEASURES": {"n_puncta": "raw", "bouton_volume_um3_exp": "log", "puncta_per_100um3_exp": "log"},
    "EXPANSION_COVARIATE": False,
    "BOUTON_RANDOM_EFFECT": True,
    "MIN_UNITS_PER_FLY": 5,
}
QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]


def load_cfg():
    p = Path(next((a for a in sys.argv[1:] if a.lower().endswith(".json")), Path(__file__).with_suffix(".json")))
    if not p.exists():
        p.write_text(json.dumps(DEFAULTS, indent=4), encoding="utf-8")
        sys.exit(f"Created settings file:\n    {p}\nEdit it, then run again.")
    return {**DEFAULTS, **json.load(open(p, encoding="utf-8"))}


def add_groups(df, cfg):
    if cfg["GROUP_TABLE"]:
        g = pd.read_csv(cfg["GROUP_TABLE"]) if str(cfg["GROUP_TABLE"]).endswith(".csv") else pd.read_excel(cfg["GROUP_TABLE"])
        df["group"] = df["sample"].map(dict(zip(g["sample"].astype(str), g["group"].astype(str))))
    else:
        df["group"] = df["sample"].astype(str).str.extract(cfg["GROUP_FROM_SAMPLE"])[0]
    df["rtype"] = df["region"].astype(str).str.replace(r"^[LR]-", "", regex=True)
    return df[df.group.isin(cfg["GROUP_ORDER"])].copy()


# ------------------------------------------------------------------------------
# Statistics for one measure / one region type
# ------------------------------------------------------------------------------

def analyse(d, col, scale, cfg, level):
    from scipy import stats
    import statsmodels.formula.api as smf
    g0, g1 = cfg["GROUP_ORDER"][:2]
    d = d[np.isfinite(d[col])].copy()
    if scale == "log":
        d = d[d[col] > 0]
        d["y"] = np.log(d[col])
    else:
        d["y"] = d[col].astype(float)
    n_units = d.groupby("sample").size()
    keep = n_units[n_units >= cfg["MIN_UNITS_PER_FLY"]].index
    d = d[d["sample"].isin(keep)]
    fly = d.groupby(["sample", "group"]).agg(median=(col, "median"), mean=(col, "mean"), n_units=(col, "size"),
                                             **{f"q{int(q*100)}": (col, lambda v, q=q: v.quantile(q)) for q in QUANTILES}).reset_index()
    if "expansion_rate" in d:
        fly = fly.merge(d.groupby("sample").expansion_rate.first().reset_index(), on="sample", how="left")
    a, b = fly[fly.group == g0]["median"], fly[fly.group == g1]["median"]
    res = dict(level=level, measure=col, scale=scale, n_flies=f"{len(a)} vs {len(b)}",
               n_units=f"{int(d[d.group == g0].shape[0])} vs {int(d[d.group == g1].shape[0])}",
               **{f"{g0}_fly_median": a.median(), f"{g1}_fly_median": b.median()})
    if len(a) >= 2 and len(b) >= 2:
        ta, tb = (np.log(a), np.log(b)) if scale == "log" else (a, b)
        res["fly_level_t_p"] = stats.ttest_ind(tb, ta, equal_var=False).pvalue
        res["fly_level_mannwhitney_p"] = stats.mannwhitneyu(b, a).pvalue
        diff = tb.mean() - ta.mean()
        res["fly_level_effect"] = f"x{np.exp(diff):.3f}" if scale == "log" else f"{diff:+.3f}"
    # mixed model on all units
    try:
        d["grp"] = (d.group == g1).astype(int)
        form = "y ~ grp"
        if cfg["EXPANSION_COVARIATE"] and "expansion_rate" in d:
            d["logE"] = np.log(d.expansion_rate)
            form += " + logE"
        vc = None
        if cfg["BOUTON_RANDOM_EFFECT"] and level == "punctum" and "bouton" in d:
            d["bkey"] = d["image"].astype(str) + "_" + d["bouton"].astype(str)
            vc = {"bouton": "0 + C(bkey)"}
        fit, how = None, "mixed model"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for method in ("lbfgs", "bfgs", "powell", "nm"):
                try:
                    m = smf.mixedlm(form, d, groups=d["sample"], vc_formula=vc).fit(reml=True, method=method)
                    ci = m.conf_int().loc["grp"]
                    sd = d["y"].std()
                    sane = abs(m.params["grp"]) < 5 * sd and (ci.iloc[1] - ci.iloc[0]) < 10 * sd
                    if m.converged and sane and np.all(np.isfinite(ci)) and np.isfinite(m.pvalues["grp"]):
                        fit = m
                        break
                except Exception:
                    pass
            if fit is None:     # fall back: ordinary regression with fly-clustered standard errors
                fit = smf.ols(form, d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["sample"])[0]})
                how = "OLS, fly-clustered SE (mixed model did not converge)"
        m = fit
        beta, (lo, hi), p = m.params["grp"], m.conf_int().loc["grp"], m.pvalues["grp"]
        res["mixed_model_method"] = how
        res["mixed_model_p"] = p
        res["mixed_model_effect"] = (f"x{np.exp(beta):.3f} ({np.exp(lo):.3f}-{np.exp(hi):.3f})" if scale == "log"
                                     else f"{beta:+.3f} ({lo:+.3f} to {hi:+.3f})")
    except Exception as e:
        res["mixed_model_effect"] = f"failed: {str(e)[:60]}"
    # quantiles
    qrows = []
    for q in QUANTILES:
        k = f"q{int(q*100)}"
        qa, qb = fly[fly.group == g0][k], fly[fly.group == g1][k]
        if len(qa) >= 2 and len(qb) >= 2:
            ta, tb = (np.log(qa), np.log(qb)) if scale == "log" and (qa > 0).all() and (qb > 0).all() else (qa, qb)
            dlt = tb.mean() - ta.mean()
            se = np.sqrt(ta.var() / len(ta) + tb.var() / len(tb))
            qrows.append(dict(level=level, measure=col, quantile=q, effect=dlt, lo=dlt - 1.96 * se, hi=dlt + 1.96 * se,
                              p=stats.ttest_ind(tb, ta, equal_var=False).pvalue, scale=scale))
    return res, fly, d, qrows


def figure(d, fly, qrows, col, scale, cfg, title, path, level=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = cfg["GROUP_ORDER"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    rng = np.random.default_rng(0)
    cmap = plt.get_cmap("tab20")
    for gi, grp in enumerate(g):
        flies = sorted(fly[fly.group == grp]["sample"])
        for fi, s in enumerate(flies):
            v = d[d["sample"] == s][col].values
            xs = gi + (fi - (len(flies) - 1) / 2) * 0.6 / max(len(flies), 1)
            if level == "bouton":                             # bouton-as-unit plots: bigger, darker dots,
                spread = 0.3 * 0.6 / max(len(flies), 1)       # spread sideways so they don't hide each other
                ax[0].scatter(xs + rng.uniform(-spread, spread, len(v)), v, s=30, alpha=0.55,
                              color=cmap(fi % 20), edgecolor="0.25", lw=0.4)
                ax[0].scatter(xs, np.median(v), s=90, color=cmap(fi % 20), edgecolor="k", lw=1.0, zorder=3)
            else:                                             # Brp-as-unit plots: original small, faint dots
                ax[0].scatter(xs + rng.uniform(-0.02, 0.02, len(v)), v, s=3, alpha=0.25, color=cmap(fi % 20), lw=0)
                ax[0].scatter(xs, np.median(v), s=60, color=cmap(fi % 20), edgecolor="k", zorder=3)
        m = fly[fly.group == grp]["median"]
        ctr = np.exp(np.log(m).mean()) if scale == "log" else m.mean()
        ax[0].hlines(ctr, gi - 0.35, gi + 0.35, color="k", lw=2.5, zorder=4)
    ax[0].set_xticks(range(len(g)))
    ax[0].set_xticklabels([f"{x}\n({(fly.group == x).sum()} flies)" for x in g])
    if scale == "log":
        ax[0].set_yscale("log")
    ax[0].set_ylabel(col)
    ax[0].set_title(title + "\nsmall dots: single units; big dots: fly medians; bar: group", fontsize=9)
    if qrows:
        q = pd.DataFrame(qrows)
        f = np.exp if scale == "log" else (lambda v: v)
        ax[1].errorbar(q["quantile"] * 100, f(q.effect), yerr=[f(q.effect) - f(q.lo), f(q.hi) - f(q.effect)], fmt="o-", capsize=4)
        ax[1].axhline(1 if scale == "log" else 0, color="k", ls="--", lw=1)
        ax[1].set_xlabel("percentile within each fly")
        ax[1].set_ylabel(f"{g[1]} / {g[0]}" if scale == "log" else f"{g[1]} - {g[0]}")
        ax[1].set_title("Where in the distribution do the groups differ?\n(fly = unit, 95% CI)", fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close()


def main():
    cfg = load_cfg()
    out = Path(cfg["OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    results, flies, quant = [], [], []
    jobs = []
    if cfg["PUNCTA_TABLE"] and Path(cfg["PUNCTA_TABLE"]).exists():
        p = add_groups(pd.read_csv(cfg["PUNCTA_TABLE"]), cfg)
        p = p[p.compartment.isin(cfg["PUNCTA_COMPARTMENTS"])]
        if "cut_by_block_edge" in p:
            p = p[~p.cut_by_block_edge]
        jobs.append(("punctum", p, cfg["PUNCTA_MEASURES"]))
    if cfg["BOUTON_TABLE"] and Path(cfg["BOUTON_TABLE"]).exists():
        jobs.append(("bouton", add_groups(pd.read_csv(cfg["BOUTON_TABLE"]), cfg), cfg["BOUTON_MEASURES"]))
    for level, df, measures in jobs:
        for rt in sorted(df.rtype.unique()):
            d = df[df.rtype == rt]
            for col, scale in measures.items():
                if col not in d:
                    print(f"  (no column {col})")
                    continue
                res, fly, dd, q = analyse(d, col, scale, cfg, level)
                res = {"region": rt, **res}
                results.append(res)
                flies.append(fly.assign(level=level, measure=col, region=rt))
                quant += [{"region": rt, **r} for r in q]
                figure(dd, fly, q, col, scale, cfg, f"{rt} - {level}: {col}", out / f"{rt}_{level}_{col}.png", level=level)
                print(f"{rt:3s} {level:8s} {col:28s} flies {res['n_flies']:9s} fly-level p={res.get('fly_level_t_p', np.nan):.3f} "
                      f"mixed: {res.get('mixed_model_effect', '')} p={res.get('mixed_model_p', np.nan):.3f}")
    with pd.ExcelWriter(out / "stats_results.xlsx") as w:
        pd.DataFrame(results).to_excel(w, sheet_name="group_tests", index=False)
        pd.DataFrame(quant).to_excel(w, sheet_name="quantile_tests", index=False)
        pd.concat(flies).to_excel(w, sheet_name="per_fly", index=False)
        pd.DataFrame({"note": [
            "group_tests: fly_level_* use one value (median) per fly; mixed_model_* use all units with fly as random effect.",
            "Effects for log measures are ratios (second group / first group); for raw measures differences.",
            "quantile_tests: groups compared at each within-fly percentile; effect on log scale for log measures.",
            "Several measures and regions are tested: interpret p-values with this in mind (e.g. Holm correction)."]}).to_excel(w, sheet_name="README", index=False)
    print(f"\nResults: {out / 'stats_results.xlsx'}  (+ one figure per measure)")


if __name__ == "__main__":
    main()
