#!/usr/bin/env python3
"""
Statistics for evaluate_personalization.py output.

PRIMARY result (the only one to quote):
    User-level paired test. For each user, average the per-class log-ratio
    log(metric_treatment / metric_reference) over that user's classes, then run a
    one-sample t-test of those per-user values against 0 (n = number of users,
    df = n - 1). The log-ratio makes classes of different size comparable; it is
    reported back as a percent change.

GATE (Junru's rule, statistical_analysis_alphabet.py):
    ANOVA  Value ~ Method + Task + Method:Task + User  on the raw values.
    The pairwise tests are "run" only if Method p < 0.05 and Method x Task p >= 0.05.
    When the gate is not met the tests are still printed, but marked DESCRIPTIVE ONLY.
    NOTE: this ANOVA has no User x Task term, so the large user-by-class differences in
    L2 sit in its residual. For a ~0.5% paired effect it is badly underpowered, and a
    failed gate is weak evidence of "no effect".

EXPLORATORY (not for inference):
    row-level paired t / Wilcoxon (rows share users) and a mixed model with a random
    user intercept (Wald z with only 4 groups is anti-conservative).

Comparisons: Personalized vs Generic, and Personalized vs Other (placebo: other
users' style offsets). Percent change < 0 is better for L2/RMSE, > 0 for IoU.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.formula.api import mixedlm, ols
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
METRICS = ["L2", "RMSE", "IoU"]
EPS = 1e-6


def pct(logratio: float) -> float:
    return 100.0 * (np.exp(logratio) - 1.0)


def junru_gate(df: pd.DataFrame, metric: str, a: str, b: str) -> dict:
    long = pd.concat([df[["User", "Task"]].assign(Method=a, Value=df[f"{metric}_{a}"]),
                      df[["User", "Task"]].assign(Method=b, Value=df[f"{metric}_{b}"])])
    t = sm.stats.anova_lm(ols("Value ~ C(Method) + C(Task) + C(Method):C(Task) + C(User)", long).fit(), typ=2)
    pm, pi = t.loc["C(Method)", "PR(>F)"], t.loc["C(Method):C(Task)", "PR(>F)"]
    return {"p_method": pm, "p_task": t.loc["C(Task)", "PR(>F)"], "p_interaction": pi,
            "passed": bool(pm < 0.05 and pi >= 0.05)}


def compare(df, metric, a, b, fam, lines, per_task_out, summary_out):
    hb = metric == "IoU"
    better = "higher" if hb else "lower"
    lr = np.log(np.clip(df[f"{metric}_{a}"].to_numpy(), EPS, None) / np.clip(df[f"{metric}_{b}"].to_numpy(), EPS, None))
    d = df.assign(lr=lr)
    gate = junru_gate(df, metric, a, b)
    tag = "RUN (gate met)" if gate["passed"] else "DESCRIPTIVE ONLY (gate NOT met)"

    lines.append(f"\n=== {metric}: {a} vs {b}   [{fam}]   ({better} is better) ===")
    lines.append(f"GATE (Junru): Method p={gate['p_method']:.4g}, Task p={gate['p_task']:.4g}, "
                 f"Method x Task p={gate['p_interaction']:.4g}  -> {tag}")
    if not gate["passed"]:
        why = []
        if gate["p_method"] >= 0.05:
            why.append("Method main effect not significant")
        if gate["p_interaction"] < 0.05:
            why.append("Method x Task interaction significant")
        lines.append(f"   Gate blocks the pairwise tests: {'; '.join(why)}. (Gate has no User x Task term -> low power.)")

    # ---- PRIMARY: user-level ----
    ul = d.groupby("User")["lr"].mean()
    n = len(ul)
    t, p = stats.ttest_1samp(ul, 0) if n > 1 else (np.nan, np.nan)
    lo, hi = stats.t.interval(0.95, n - 1, loc=ul.mean(), scale=stats.sem(ul)) if n > 2 else (np.nan, np.nan)
    lines.append(f"PRIMARY user-level paired t on log-ratio (n={n} users, df={n - 1}) [{tag}]")
    lines.append(f"   mean change = {pct(ul.mean()):+.2f}%  (95% CI {pct(lo):+.2f}% to {pct(hi):+.2f}%)   "
                 f"t={t:.3f}  p={p:.4g}")
    lines.append("   per user: " + ", ".join(f"{k}={pct(v):+.2f}%" for k, v in ul.items()) +
                 f"   | users improving: {int(((ul > 0) if hb else (ul < 0)).sum())}/{n}")
    lines.append(f"   (min possible two-sided sign/Wilcoxon p with n={n} is {2 / 2 ** n:.3f})")

    # per-task, across users, BH-FDR
    tr = []
    for task, g in d.groupby("Task"):
        if len(g) >= 2:
            tt, pp = stats.ttest_1samp(g["lr"], 0)
            tr.append({"Family": fam, "Task": task, "Metric": metric, "Comparison": f"{a}-vs-{b}",
                       "N_users": len(g), "pct_change": pct(g["lr"].mean()), "t": tt, "p": pp})
    if tr:
        trd = pd.DataFrame(tr)
        trd["p_fdr"] = multipletests(trd["p"].fillna(1), method="fdr_bh")[1]
        trd["gate_passed"] = gate["passed"]
        per_task_out.append(trd)
        lines.append(f"Per-task t across users, BH-FDR [{tag}]: {int((trd.p_fdr < 0.05).sum())}/{len(trd)} tasks "
                     f"significant ({int((trd.p < 0.05).sum())} uncorrected; n<=4 users per task)")

    # ---- EXPLORATORY ----
    w = stats.wilcoxon(lr) if np.any(lr != 0) else None
    t2, p2 = stats.ttest_1samp(lr, 0)
    lines.append(f"[EXPLORATORY - rows share users, do not quote] rows n={len(lr)}: mean change {pct(lr.mean()):+.2f}%, "
                 f"improved in {100 * float(((lr > 0) if hb else (lr < 0)).mean()):.0f}% of rows, "
                 f"paired t p={p2:.4g}, Wilcoxon p={w.pvalue if w else float('nan'):.4g}")
    try:
        m = mixedlm("lr ~ 1", pd.DataFrame({"lr": lr, "User": df["User"].to_numpy()}), groups="User").fit(reml=True)
        lines.append(f"[EXPLORATORY - Wald z, 4 groups, anti-conservative] mixed model lr ~ 1 + (1|user): "
                     f"{pct(m.params['Intercept']):+.2f}%, p={m.pvalues['Intercept']:.4g}")
    except Exception as e:  # noqa: BLE001
        lines.append(f"[EXPLORATORY] mixed model failed: {e}")

    summary_out.append({"Family": fam, "Metric": metric, "Comparison": f"{a} vs {b}", "better": better,
                        "n_rows": len(lr), "n_users": n, "pct_change": pct(ul.mean()), "ci_lo_pct": pct(lo),
                        "ci_hi_pct": pct(hi), "user_t": t, "user_p": p,
                        "users_improving": int(((ul > 0) if hb else (ul < 0)).sum()),
                        "gate_p_method": gate["p_method"], "gate_p_interaction": gate["p_interaction"],
                        "gate_passed": gate["passed"],
                        **{f"pct_{k}": pct(v) for k, v in ul.items()}})


def analyze(csv: Path, summary_out: list) -> str:
    df = pd.read_csv(csv, dtype={"User": str, "Task": str})
    lines = [f"{'=' * 96}\n{csv.name}   rows={len(df)}  users={df.User.nunique()}\n{'=' * 96}"]
    ratio = df.DecoderMSE / df.MeanBaselineMSE
    lines.append(f"Held-out decoder MSE / mean-baseline MSE = {ratio.mean():.3f} (1.0 = no better than the training mean)")
    pcs = df.StylePCs.fillna("").str.split("+").explode()
    lines.append(f"Style PCs chosen per fold: {pcs[pcs != ''].value_counts().to_dict()}")
    per_task: list = []
    for fam in ["digit", "letter", "all"]:
        sub = df if fam == "all" else df[df.Family == fam]
        if sub.User.nunique() < 3:
            continue
        lines.append(f"\n{'#' * 34} family = {fam}  (rows={len(sub)}) {'#' * 34}")
        for m in METRICS:
            compare(sub, m, "Personalized", "Generic", fam, lines, per_task, summary_out)
        lines.append("\n--- Placebo: is the gain user-specific? (own style vs other users' style) ---")
        for m in ["L2", "IoU"]:
            compare(sub, m, "Personalized", "Other", fam, lines, per_task, summary_out)
    if per_task:
        pd.concat(per_task).to_csv(csv.with_name(csv.stem + "_per_task.csv"), index=False)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="*", type=Path,
                    default=sorted((HERE / "eval_out").glob("personalization_*[a-z]_family.csv")))
    args = ap.parse_args()
    summary: list = []
    for c in args.csvs:
        s0 = len(summary)
        txt = analyze(c, summary)
        for r in summary[s0:]:
            r["Source"] = c.stem.replace("personalization_", "")
        c.with_name(c.stem + "_stats.txt").write_text(txt, encoding="utf-8")
    sdf = pd.DataFrame(summary)
    out = HERE / "eval_out" / "primary_user_level_summary.csv"
    sdf.to_csv(out, index=False)
    cols = ["Source", "Family", "Metric", "Comparison", "n_users", "pct_change", "ci_lo_pct", "ci_hi_pct",
            "user_p", "users_improving", "gate_p_method", "gate_passed"]
    print(sdf[cols].round(4).to_string(index=False))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
