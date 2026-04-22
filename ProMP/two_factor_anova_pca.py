#!/usr/bin/env python3
"""
Two-factor ANOVA on KPCA scores with user_id and task_id as factors.
Made to match kpca_anova_input.csv from your current pipeline.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Two-way ANOVA: User × Task on KPCA scores.")
    p.add_argument(
        "--csv",
        type=Path,
        default=Path("ProMP/kpca_anova_input.csv"),
        help="Path to KPCA CSV file. Default: ProMP/kpca_anova_input.csv",
    )
    p.add_argument(
        "--user",
        default="user_id",
        help="Column name for user ID. Default: user_id",
    )
    p.add_argument(
        "--task",
        default="task_id",
        help="Column name for task ID. Default: task_id",
    )
    p.add_argument(
        "--pca",
        nargs="+",
        default=None,
        help="Optional list of PC columns. If omitted, all columns starting with PC are used.",
    )
    p.add_argument(
        "--anova-type",
        type=int,
        choices=[1, 2, 3],
        default=3,
        help="Type of sums of squares for anova_lm. Default: 2",
    )
    p.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance threshold. Default: 0.05",
    )
    p.add_argument(
        "--no-detail-tables",
        action="store_true",
        help="Only print summary classification.",
    )
    p.add_argument(
        "--summary-out",
        type=Path,
        default=Path("ProMP/anova_summary.csv"),
        help="Where to save ANOVA summary CSV. Default: ProMP/anova_summary.csv",
    )
    return p.parse_args()


def infer_pca_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("PC")]


def _expected_anova_index_names(user_col: str, task_col: str) -> tuple[str, str, list[str]]:
    u = f"C(Q('{user_col}'))"
    t = f"C(Q('{task_col}'))"
    interaction_variants = [f"{u}:{t}", f"{t}:{u}"]
    return u, t, interaction_variants


def _pvalue_for_index(table: pd.DataFrame, key: str) -> float | None:
    if key not in table.index:
        return None

    if "PR(>F)" in table.columns:
        col = "PR(>F)"
    else:
        pr_cols = [c for c in table.columns if "PR" in str(c).upper()]
        if not pr_cols:
            return None
        col = pr_cols[0]

    val = table.loc[key, col]
    if hasattr(val, "item"):
        val = val.item()
    return float(val)


def extract_main_and_interaction_p(
    table: pd.DataFrame, user_col: str, task_col: str
) -> tuple[float | None, float | None, float | None]:
    u_term, t_term, int_terms = _expected_anova_index_names(user_col, task_col)

    p_user = _pvalue_for_index(table, u_term)
    p_task = _pvalue_for_index(table, t_term)

    p_int = None
    for term in int_terms:
        p_int = _pvalue_for_index(table, term)
        if p_int is not None:
            break

    return p_user, p_task, p_int


def classify_pc_main_effects(
    p_user: float | None, p_task: float | None, alpha: float
) -> str:
    if p_user is None or p_task is None:
        return "unresolved"

    sig_u = p_user < alpha
    sig_t = p_task < alpha

    if sig_u and sig_t:
        return "both_significant"
    if sig_u and not sig_t:
        return "user_dominated"
    if sig_t and not sig_u:
        return "task_dominated"
    return "neither"


def run_two_way_anova(
    df: pd.DataFrame,
    user_col: str,
    task_col: str,
    response: str,
    anova_type: int,
) -> pd.DataFrame:
    try:
        from statsmodels.formula.api import ols
        from statsmodels.stats.anova import anova_lm
    except ImportError as e:
        raise SystemExit(
            "Missing dependency. Install with:\n  pip install pandas statsmodels"
        ) from e

    formula = f"Q('{response}') ~ C(Q('{user_col}')) * C(Q('{task_col}'))"

    sub = df[[user_col, task_col, response]].dropna()
    if sub.empty:
        raise ValueError(f"No complete rows for response {response!r}")

    model = ols(formula, data=sub).fit()
    return anova_lm(model, typ=anova_type)


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.csv)

    for col in (args.user, args.task):
        if col not in df.columns:
            print(f"Error: column {col!r} not in CSV.", file=sys.stderr)
            sys.exit(1)

    pca_cols = args.pca if args.pca else infer_pca_columns(df)
    if not pca_cols:
        print("Error: no PC columns found.", file=sys.stderr)
        sys.exit(1)

    for col in pca_cols:
        if col not in df.columns:
            print(f"Error: PCA column {col!r} not in CSV.", file=sys.stderr)
            sys.exit(1)

    print(f"Rows: {len(df)} | User: {args.user} | Task: {args.task}")
    print(f"Using PCs: {pca_cols}")
    print(f"ANOVA type: {args.anova_type} | alpha = {args.alpha}")
    print()

    summary_rows = []

    for resp in pca_cols:
        table = run_two_way_anova(
            df=df,
            user_col=args.user,
            task_col=args.task,
            response=resp,
            anova_type=args.anova_type,
        )

        p_user, p_task, p_int = extract_main_and_interaction_p(
            table, args.user, args.task
        )

        label = classify_pc_main_effects(p_user, p_task, args.alpha)

        summary_rows.append({
            "PC": resp,
            "p_user": p_user,
            "p_task": p_task,
            "p_interaction": p_int,
            "classification": label,
        })

        if not args.no_detail_tables:
            print("=" * 60)
            print(f"Response: {resp}")
            print("=" * 60)
            print(table.to_string())
            print()

    summ = pd.DataFrame(summary_rows)

    user_pcs = summ.loc[summ["classification"] == "user_dominated", "PC"].tolist()
    task_pcs = summ.loc[summ["classification"] == "task_dominated", "PC"].tolist()
    both_pcs = summ.loc[summ["classification"] == "both_significant", "PC"].tolist()
    neither_pcs = summ.loc[summ["classification"] == "neither", "PC"].tolist()
    unresolved_pcs = summ.loc[summ["classification"] == "unresolved", "PC"].tolist()

    print("=" * 60)
    print("Classification summary")
    print("=" * 60)
    print(summ.to_string(index=False))
    print()
    print(f"User-dominated PCs: {user_pcs or '—'}")
    print(f"Task-dominated PCs: {task_pcs or '—'}")
    print(f"Both significant: {both_pcs or '—'}")
    print(f"Neither significant: {neither_pcs or '—'}")
    if unresolved_pcs:
        print(f"Unresolved: {unresolved_pcs}")




if __name__ == "__main__":
    main()