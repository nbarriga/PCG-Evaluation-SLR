"""
Chi-square association tests for the puzzle-level evaluation SLR dataset.

For every pair of categorical columns in a sheet, builds a contingency
table and picks a p-value method based on expected-cell frequencies:
asymptotic chi-square by default, Fisher's exact test for 2x2 tables with
more than LOW_FREQ_CELL_THRESHOLD of cells below expected frequency 5, and
a Monte Carlo simulated p-value for larger tables under the same condition.

'Algorithms' and 'Metrics' have multiple rows per article, so chi-square
results on them are descriptive only (no p/V/T reported). 'Clean_Extraction_
Table' has one row per article and keeps full inferential statistics.

Multi-label cells (e.g. "Playability, Difficulty") are split and each
component counted in its own category, via the full cross-product per row.

All p-values are corrected with Benjamini-Hochberg within their family
(one family per sheet for screening, one per ordinal column for
Kruskal-Wallis, separate exploded/collapsed families for the sensitivity
check). Holm's correction is used only for the post-hoc pairwise
Mann-Whitney comparisons following a significant Kruskal-Wallis result.

Each Monte Carlo p-value uses a deterministic seed derived from the sheet
name, sorted column names and representation tag (exploded/collapsed), so
results are reproducible regardless of call order.
"""

from __future__ import annotations

import hashlib
import itertools
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, kruskal, mannwhitneyu
import statsmodels.stats.multitest as smm

warnings.filterwarnings("ignore")

XLSX_PATH = Path(__file__).resolve().parent / "anonymized_extraction_dataset.xlsx"

TOTAL_ARTICLES = 64
MIN_CELL_FREQ = 3               # drop categories with fewer than this many total occurrences
LOW_FREQ_CELL_THRESHOLD = 0.20  # >20% of cells with expected freq < 5 -> switch test
ALPHA = 0.05
MC_SIMULATIONS = 100_000
FAMILY_CORRECTION_METHOD = "fdr_bh"
RNG_SEED = 20260922


def _stable_seed(*parts: str) -> int:
    """Deterministic seed from a content-based identifier (sheet, columns,
    representation), independent of call order."""
    key = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(f"{RNG_SEED}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFFFFFFFFFFFFFF


def _rng_for(sheet: str, col1: str, col2: str, representation: str) -> np.random.Generator:
    a, b = sorted([str(col1), str(col2)])
    return np.random.default_rng(_stable_seed(sheet, a, b, representation))


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #

def load_sheet(path: Path, sheet_name: str, header_row: int) -> pd.DataFrame:
    """Load one sheet as a DataFrame, dropping fully-blank rows and
    de-duplicating repeated header names."""
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb[sheet_name]
    header = [c.value for c in ws[header_row]]
    rows = [
        row
        for row in ws.iter_rows(min_row=header_row + 1, values_only=True)
        if any(v is not None and str(v).strip() != "" for v in row)
    ]
    df = pd.DataFrame(rows, columns=header)
    keep_cols = [c for c in df.columns if c is not None and not (isinstance(c, float) and np.isnan(c))]
    df = df.loc[:, keep_cols]

    seen: dict[str, int] = {}
    new_cols = []
    for c in df.columns:
        if c in seen:
            seen[c] += 1
            new_cols.append(f"{c}__dup{seen[c]}")
        else:
            seen[c] = 0
            new_cols.append(c)
    df.columns = new_cols
    return df


def load_general_information(path: Path) -> pd.DataFrame:
    """Load the 'General Information' sheet. Its header spans two rows:
    row 1 has 'ID' plus a merged section title, row 2 has the real column
    names for columns 2+. Data starts at row 3."""
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb["General Information"]
    rows = list(ws.iter_rows(values_only=True))
    row1, row2 = rows[0], rows[1]
    header = [row1[0]] + list(row2[1:])
    data_rows = [
        row for row in rows[2:]
        if any(v is not None and str(v).strip() != "" for v in row)
    ]
    df = pd.DataFrame(data_rows, columns=header)
    df = df[df["ID"].notna()].reset_index(drop=True)
    df = df.rename(columns={
        "Human evaluation methods": "Human Evaluation Methods",
        "is 2D?": "Is 2D?",
    })
    return df


def load_all_sheets(path: Path) -> dict[str, pd.DataFrame]:
    algorithms = load_sheet(path, "Algorithms", header_row=1)
    metrics = load_sheet(path, "Metrics", header_row=1)
    clean_extraction = load_general_information(path)
    return {
        "Algorithms": algorithms,
        "Metrics": metrics,
        "Clean_Extraction_Table": clean_extraction,
    }


# --------------------------------------------------------------------------- #
# Multi-label handling
# --------------------------------------------------------------------------- #

def expand_pair(df: pd.DataFrame, col1: str, col2: str) -> pd.DataFrame:
    """Long-format (col1, col2) table, splitting multi-label cells and
    taking the full cross-product per row."""
    sub = df[[col1, col2]].copy().dropna()
    sub = sub[
        (sub[col1].astype(str).str.strip() != "")
        & (sub[col2].astype(str).str.strip() != "")
    ]
    out = []
    for _, row in sub.iterrows():
        v1 = [v.strip() for v in str(row[col1]).split(",") if v.strip()]
        v2 = [v.strip() for v in str(row[col2]).split(",") if v.strip()]
        for a, b in itertools.product(v1, v2):
            out.append((a, b))
    return pd.DataFrame(out, columns=[col1, col2])


def filter_low_freq(df: pd.DataFrame, col: str, min_freq: int) -> pd.DataFrame:
    counts = df[col].value_counts()
    keep = counts[counts >= min_freq].index
    return df[df[col].isin(keep)]


# --------------------------------------------------------------------------- #
# Association measures
# --------------------------------------------------------------------------- #

def cramers_v(chi2: float, n: int, r: int, c: int) -> float:
    return float(np.sqrt(chi2 / (n * (min(r - 1, c - 1)))))


def tschuprow_t(chi2: float, n: int, r: int, c: int) -> float:
    return float(np.sqrt(chi2 / (n * np.sqrt((r - 1) * (c - 1)))))


def pct_low_expected(expected: np.ndarray, threshold: float = 5.0) -> float:
    return float((expected < threshold).sum() / expected.size)


def _chi2_stat_manual(table: np.ndarray) -> float:
    """Chi-square statistic from row/col margins; tolerant of simulated
    tables with an empty row or column."""
    row_totals = table.sum(axis=1, keepdims=True)
    col_totals = table.sum(axis=0, keepdims=True)
    n = table.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = row_totals @ col_totals / n
        contrib = np.where(expected > 0, (table - expected) ** 2 / expected, 0.0)
    return float(contrib.sum())


def monte_carlo_chi2_pvalue(table: np.ndarray, chi2_obs: float, n_sims: int, rng: np.random.Generator) -> float:
    """Simulated null distribution under a row-fixed / column-free
    multinomial model: row totals are kept fixed, each row's counts are
    drawn from a multinomial with the observed column proportions. This is
    not the double-margin-fixed model used by R's simulate.p.value or
    SPSS/SAS "Exact Monte Carlo" -- it is a valid but different reference
    distribution, used when the table is too large for exact Fisher."""
    row_totals = table.sum(axis=1)
    col_probs = table.sum(axis=0) / table.sum()
    count_ge = 0
    for _ in range(n_sims):
        sim = np.zeros_like(table, dtype=float)
        for i, rt in enumerate(row_totals):
            sim[i] = rng.multinomial(int(rt), col_probs)
        sim_chi2 = _chi2_stat_manual(sim)
        if sim_chi2 >= chi2_obs:
            count_ge += 1
    return (count_ge + 1) / (n_sims + 1)


@dataclass
class TestResult:
    sheet: str
    col1: str
    col2: str
    n: int
    shape: tuple[int, int]
    method: str  # "chi2" | "fisher_exact" | "chi2_montecarlo"
    chi2: float | None
    p_raw: float
    cramers_v: float | None
    tschuprow_t: float | None
    pct_low_expected: float
    observed: pd.DataFrame
    expected: pd.DataFrame
    residuals: pd.DataFrame | None
    p_adj: float = field(default=np.nan)
    significant_adj: bool = field(default=False)


def run_single_test(df: pd.DataFrame, col1: str, col2: str, sheet: str) -> TestResult | None:
    expanded = expand_pair(df, col1, col2)
    if expanded.empty:
        return None
    expanded = filter_low_freq(expanded, col1, MIN_CELL_FREQ)
    expanded = filter_low_freq(expanded, col2, MIN_CELL_FREQ)
    if expanded.empty:
        return None

    table = pd.crosstab(expanded[col1], expanded[col2])
    if table.shape[0] < 2 or table.shape[1] < 2:
        return None

    try:
        chi2, p_chi2, dof, expected = chi2_contingency(table)
    except ValueError:
        return None

    n = int(table.to_numpy().sum())
    r, c = table.shape
    low_pct = pct_low_expected(expected)

    if low_pct > LOW_FREQ_CELL_THRESHOLD:
        if table.shape == (2, 2):
            method = "fisher_exact"
            _, p = fisher_exact(table.to_numpy())
        else:
            method = "chi2_montecarlo"
            rng = _rng_for(sheet, col1, col2, "exploded")
            p = monte_carlo_chi2_pvalue(table.to_numpy(), chi2, MC_SIMULATIONS, rng)
    else:
        method = "chi2"
        p = p_chi2

    v = cramers_v(chi2, n, r, c)
    t = tschuprow_t(chi2, n, r, c)
    residuals = (table - expected) / np.sqrt(expected)

    return TestResult(
        sheet=sheet,
        col1=col1,
        col2=col2,
        n=n,
        shape=(r, c),
        method=method,
        chi2=float(chi2),
        p_raw=float(p),
        cramers_v=v,
        tschuprow_t=t,
        pct_low_expected=low_pct,
        observed=table,
        expected=pd.DataFrame(expected, index=table.index, columns=table.columns),
        residuals=residuals,
    )


# --------------------------------------------------------------------------- #
# Family-wise screening per sheet (Benjamini-Hochberg within each family).
# For Clean_Extraction_Table, sensitivity_check_article_level_sheet() below
# is the authoritative source of which pairs are significant.
# --------------------------------------------------------------------------- #

INSTANCE_LEVEL_SHEETS = {"Algorithms", "Metrics"}
ARTICLE_LEVEL_SHEETS = {"Clean_Extraction_Table"}

EXCLUDED_COLUMNS = {
    "Algorithms": {"ID", "Notes", "Puzzle Name", "Glosary"},
    "Metrics": {"ID", "Metric", "Observation"},
    "Clean_Extraction_Table": {
        "ID", "Authors", "Article Title", "Journal/Conference name", "DOI Link",
        "Public level set?", "Public Algorithms?", "Public article?",
        "Purpose (comparison, pattern recognition, analysing player behavior, etc.)",
        "Comments", "Purpose", "Notes", "Total", "Data source",
        "How was the original data obtained?", "Digital, Physical, or Both?",
        "Pre-Existing Research Platform", "Multi game framework (ex: Ludii)",
        "QA1", "QA2", "QA3", "QA4", "QA5", "QA6",
        # 35 distinct values across 64 articles, 26 (74%) singletons: any
        # association with this column is unreliable (bootstrap CI of
        # [0.00, 1.00] for Is 2D? x Puzzle_name).
        "Puzzle_name",
    },
}


def _screening_rows_from_results(results: list[TestResult], sheet: str) -> pd.DataFrame:
    rows = [
        {
            "sheet": r.sheet,
            "col1": r.col1,
            "col2": r.col2,
            "n": r.n,
            "shape": r.shape,
            "method": r.method,
            "pct_low_expected": round(r.pct_low_expected, 3),
            "p_raw": r.p_raw,
            "p_adj": r.p_adj,
            "significant_after_bh": r.significant_adj,
            "cramers_v": None if sheet in INSTANCE_LEVEL_SHEETS else round(r.cramers_v, 3),
            "tschuprow_t": None if sheet in INSTANCE_LEVEL_SHEETS else round(r.tschuprow_t, 3),
            "note": (
                "Instance-level data (multiple rows/article): p/V/T not reported "
                "as inferential; descriptive frequencies only."
                if sheet in INSTANCE_LEVEL_SHEETS
                else ""
            ),
        }
        for r in results
    ]
    return pd.DataFrame(rows).sort_values("p_adj")


def screen_sheet(df: pd.DataFrame, sheet: str) -> pd.DataFrame:
    excluded = EXCLUDED_COLUMNS.get(sheet, set())
    columns = [c for c in df.columns if c not in excluded]

    results: list[TestResult] = []
    for col1, col2 in itertools.combinations(columns, 2):
        res = run_single_test(df, col1, col2, sheet)
        if res is not None:
            results.append(res)

    if not results:
        return pd.DataFrame()

    p_raw = [r.p_raw for r in results]
    reject, p_adj, _, _ = smm.multipletests(p_raw, alpha=ALPHA, method=FAMILY_CORRECTION_METHOD)
    for r, padj, sig in zip(results, p_adj, reject):
        r.p_adj = padj
        r.significant_adj = bool(sig)

    out = _screening_rows_from_results(results, sheet)
    return out, {(r.col1, r.col2): r for r in results}


def descriptive_table(df: pd.DataFrame, col1: str, col2: str) -> pd.DataFrame:
    expanded = expand_pair(df, col1, col2)
    return pd.crosstab(expanded[col1], expanded[col2])


# --------------------------------------------------------------------------- #
# Sensitivity check: multi-label cells are tested both "exploded" (split &
# counted in every category) and "collapsed" (first listed value only, one
# row per article). A pair is inferential ("robust") only if the two
# representations agree on significance after their own BH correction.
# --------------------------------------------------------------------------- #

def collapse_to_primary(series: pd.Series) -> pd.Series:
    def first(v):
        if pd.isna(v):
            return np.nan
        s = str(v).strip()
        if not s:
            return np.nan
        return s.split(",")[0].strip()
    return series.apply(first)


def run_single_test_collapsed(df: pd.DataFrame, col1: str, col2: str, sheet: str) -> TestResult | None:
    sub = df[[col1, col2]].copy()
    sub[col1] = collapse_to_primary(sub[col1])
    sub[col2] = collapse_to_primary(sub[col2])
    sub = sub.dropna()
    if sub.empty:
        return None
    sub = filter_low_freq(sub, col1, MIN_CELL_FREQ)
    sub = filter_low_freq(sub, col2, MIN_CELL_FREQ)
    if sub.empty:
        return None
    table = pd.crosstab(sub[col1], sub[col2])
    if table.shape[0] < 2 or table.shape[1] < 2:
        return None
    try:
        chi2, p_chi2, dof, expected = chi2_contingency(table)
    except ValueError:
        return None
    n = int(table.to_numpy().sum())
    r, c = table.shape
    low_pct = pct_low_expected(expected)
    if low_pct > LOW_FREQ_CELL_THRESHOLD:
        if table.shape == (2, 2):
            method = "fisher_exact"
            _, p = fisher_exact(table.to_numpy())
        else:
            method = "chi2_montecarlo"
            rng_local = _rng_for(sheet, col1, col2, "collapsed")
            p = monte_carlo_chi2_pvalue(table.to_numpy(), chi2, MC_SIMULATIONS, rng_local)
    else:
        method = "chi2"
        p = p_chi2
    v = cramers_v(chi2, n, r, c)
    t = tschuprow_t(chi2, n, r, c)
    return TestResult(
        sheet=sheet, col1=col1, col2=col2, n=n, shape=(r, c), method=method,
        chi2=float(chi2), p_raw=float(p), cramers_v=v, tschuprow_t=t,
        pct_low_expected=low_pct, observed=table,
        expected=pd.DataFrame(expected, index=table.index, columns=table.columns),
        residuals=(table - expected) / np.sqrt(expected),
    )


def sensitivity_check_article_level_sheet(df: pd.DataFrame, sheet: str) -> pd.DataFrame:
    """Run the exploded and collapsed families (each BH-corrected on its
    own) and classify every pair as:
      - robust:        both representations agree on significance.
      - fragile:       both are evaluable but disagree.
      - not_evaluable: the collapsed table degenerates below 2x2.
    This checks sensitivity to the multi-label coding choice; it does not
    by itself establish independence between observations."""
    excluded = EXCLUDED_COLUMNS.get(sheet, set())
    columns = [c for c in df.columns if c not in excluded]

    exploded_results, collapsed_results = [], []
    for col1, col2 in itertools.combinations(columns, 2):
        r_exp = run_single_test(df, col1, col2, sheet)
        if r_exp is not None:
            exploded_results.append(r_exp)
        r_col = run_single_test_collapsed(df, col1, col2, sheet)
        if r_col is not None:
            collapsed_results.append(r_col)

    def bh_correct(results: list[TestResult]) -> dict[tuple[str, str], TestResult]:
        if not results:
            return {}
        p_raw = [r.p_raw for r in results]
        reject, p_adj, _, _ = smm.multipletests(p_raw, alpha=ALPHA, method=FAMILY_CORRECTION_METHOD)
        for r, padj, sig in zip(results, p_adj, reject):
            r.p_adj = padj
            r.significant_adj = bool(sig)
        return {(r.col1, r.col2): r for r in results}

    exp_lookup = bh_correct(exploded_results)
    col_lookup = bh_correct(collapsed_results)

    rows = []
    for key in exp_lookup:
        r_exp = exp_lookup[key]
        r_col = col_lookup.get(key)
        if r_col is None:
            classification = "not_evaluable"
            col_sig, col_p, col_n, col_method = None, None, None, None
        else:
            col_sig, col_p, col_n, col_method = r_col.significant_adj, r_col.p_adj, r_col.n, r_col.method
            classification = "robust" if (r_exp.significant_adj == col_sig) else "fragile"
        rows.append({
            "sheet": sheet, "col1": key[0], "col2": key[1],
            "exploded_n": r_exp.n, "exploded_p_raw": r_exp.p_raw, "exploded_p_adj": r_exp.p_adj,
            "exploded_sig": r_exp.significant_adj, "exploded_method": r_exp.method,
            "collapsed_n": col_n, "collapsed_p_adj": col_p, "collapsed_sig": col_sig,
            "collapsed_method": col_method,
            "classification": classification,
            "recommendation": (
                "inferential (robust)" if (classification == "robust" and r_exp.significant_adj)
                else "descriptive only (fragile / disagreement)" if (r_exp.significant_adj and classification == "fragile")
                else "descriptive only (not evaluable in collapsed form)" if (r_exp.significant_adj and classification == "not_evaluable")
                else "not significant either way"
            ),
        })
    sensitivity_df = pd.DataFrame(rows).sort_values("exploded_p_adj")
    screening_equivalent_df = _screening_rows_from_results(exploded_results, sheet)
    exp_lookup = {(r.col1, r.col2): r for r in exploded_results}
    return sensitivity_df, screening_equivalent_df, exp_lookup


# --------------------------------------------------------------------------- #
# Kruskal-Wallis + Mann-Whitney post-hoc. Only Clean_Extraction_Table has
# ordinal columns (Year, Total). The grouping column is still multi-valued,
# so the same exploded/collapsed sensitivity check used for chi-square
# applies here too.
# --------------------------------------------------------------------------- #

ORDINAL_COLUMNS = {
    "Clean_Extraction_Table": ["Year", "Total"],
    "Algorithms": [],
    "Metrics": [],
}


@dataclass
class KruskalResult:
    ordinal_col: str
    group_col: str
    n: int
    n_groups: int
    h_stat: float
    p_raw: float
    p_adj: float = field(default=np.nan)
    significant_adj: bool = field(default=False)
    posthoc: pd.DataFrame | None = None


def _kruskal_posthoc(data: pd.DataFrame, ordinal_col: str, group_col: str) -> pd.DataFrame | None:
    groups = sorted(data[group_col].unique())
    results = []
    for g1, g2 in itertools.combinations(groups, 2):
        v1 = data.loc[data[group_col] == g1, ordinal_col]
        v2 = data.loc[data[group_col] == g2, ordinal_col]
        if len(v1) >= 3 and len(v2) >= 3:
            stat, p = mannwhitneyu(v1, v2, alternative="two-sided")
            results.append({
                "Group1": g1, "Group2": g2, "n1": len(v1), "n2": len(v2),
                "Median1": float(np.median(v1)), "Median2": float(np.median(v2)),
                "U": float(stat), "p_raw": float(p),
            })
    if not results:
        return None
    out = pd.DataFrame(results)
    reject, p_holm, _, _ = smm.multipletests(out["p_raw"], alpha=ALPHA, method="holm")
    out["p_holm"] = p_holm
    out["significant"] = reject
    return out


def _run_kw_single(sub: pd.DataFrame, ordinal_col: str, group_col: str) -> KruskalResult | None:
    sub = sub.dropna()
    sub[ordinal_col] = pd.to_numeric(sub[ordinal_col], errors="coerce")
    sub = sub.dropna(subset=[ordinal_col])
    counts = sub[group_col].value_counts()
    valid_groups = counts[counts >= MIN_CELL_FREQ].index
    sub = sub[sub[group_col].isin(valid_groups)]
    groups = sorted(sub[group_col].unique())
    if len(groups) < 3:
        return None
    grouped = [sub.loc[sub[group_col] == g, ordinal_col].values for g in groups]
    if any(len(g) == 0 for g in grouped):
        return None
    h_stat, p_val = kruskal(*grouped)
    posthoc = _kruskal_posthoc(sub, ordinal_col, group_col)
    return KruskalResult(
        ordinal_col=ordinal_col, group_col=group_col, n=len(sub), n_groups=len(groups),
        h_stat=float(h_stat), p_raw=float(p_val), posthoc=posthoc,
    )


def kruskal_sensitivity_check(df: pd.DataFrame, sheet: str) -> pd.DataFrame:
    ordinals = ORDINAL_COLUMNS.get(sheet, [])
    if not ordinals:
        return pd.DataFrame()
    excluded = EXCLUDED_COLUMNS.get(sheet, set()) | set(ordinals)
    group_cols = [c for c in df.columns if c not in excluded]

    all_rows = []
    for ordinal_col in ordinals:
        exploded_results, collapsed_results = {}, {}
        for group_col in group_cols:
            sub = df[[ordinal_col, group_col]].copy()
            sub[group_col] = sub[group_col].astype(str)
            sub = sub[sub[group_col].str.strip().isin(["", "nan"]) == False]
            exploded_rows = []
            for _, row in sub.dropna(subset=[ordinal_col]).iterrows():
                for v in [x.strip() for x in str(row[group_col]).split(",") if x.strip()]:
                    exploded_rows.append((row[ordinal_col], v))
            exp_df = pd.DataFrame(exploded_rows, columns=[ordinal_col, group_col])
            r_exp = _run_kw_single(exp_df, ordinal_col, group_col) if not exp_df.empty else None
            if r_exp:
                exploded_results[group_col] = r_exp

            col_df = df[[ordinal_col, group_col]].copy()
            col_df[group_col] = collapse_to_primary(col_df[group_col])
            r_col = _run_kw_single(col_df, ordinal_col, group_col) if not col_df.empty else None
            if r_col:
                collapsed_results[group_col] = r_col

        def bh_correct_kw(results: dict[str, KruskalResult]):
            if not results:
                return
            keys = list(results.keys())
            p_raw = [results[k].p_raw for k in keys]
            reject, p_adj, _, _ = smm.multipletests(p_raw, alpha=ALPHA, method=FAMILY_CORRECTION_METHOD)
            for k, padj, sig in zip(keys, p_adj, reject):
                results[k].p_adj = padj
                results[k].significant_adj = bool(sig)

        bh_correct_kw(exploded_results)
        bh_correct_kw(collapsed_results)

        for group_col, r_exp in exploded_results.items():
            r_col = collapsed_results.get(group_col)
            if r_col is None:
                classification = "not_evaluable"
                col_p, col_sig, col_praw = None, None, None
            else:
                col_p, col_sig, col_praw = r_col.p_adj, r_col.significant_adj, r_col.p_raw
                classification = "robust" if (r_exp.significant_adj == col_sig) else "fragile"
            all_rows.append({
                "sheet": sheet, "ordinal_col": ordinal_col, "group_col": group_col,
                "exploded_n": r_exp.n, "exploded_n_groups": r_exp.n_groups,
                "exploded_H": r_exp.h_stat,
                "exploded_p_raw": r_exp.p_raw, "exploded_p_adj": r_exp.p_adj, "exploded_sig": r_exp.significant_adj,
                "collapsed_n": (r_col.n if r_col else None),
                "collapsed_p_raw": col_praw, "collapsed_p_adj": col_p, "collapsed_sig": col_sig,
                "classification": classification,
                "recommendation": (
                    "inferential (robust)" if (classification == "robust" and r_exp.significant_adj)
                    else "descriptive only (fragile / disagreement)" if (r_exp.significant_adj and classification == "fragile")
                    else "descriptive only (not evaluable in collapsed form)" if (r_exp.significant_adj and classification == "not_evaluable")
                    else "not significant either way"
                ),
                "posthoc_exploded": r_exp.posthoc,
            })
    return pd.DataFrame(all_rows).sort_values("exploded_p_adj") if all_rows else pd.DataFrame()


# --------------------------------------------------------------------------- #
# Residuals export for robust, significant pairs. Pearson / standardized
# residuals, no Haberman adjustment: r_ij = (O_ij - E_ij) / sqrt(E_ij).
# Descriptive use only -- no per-cell significance threshold or multiple-
# comparisons correction is applied to them.
# --------------------------------------------------------------------------- #

def export_residuals_xlsx(
    df: pd.DataFrame,
    sheet: str,
    sensitivity_df: pd.DataFrame,
    output_path: Path,
    exp_lookup: dict[tuple[str, str], "TestResult"] | None = None,
) -> pd.DataFrame:
    """Export observed/expected/residual tables for every pair classified
    as robust and significant in `sensitivity_df`. Reuses `exp_lookup`
    (from sensitivity_check_article_level_sheet) when supplied, to avoid
    recomputing Monte Carlo simulations."""
    robust_pairs = sensitivity_df[
        (sensitivity_df["classification"] == "robust") & (sensitivity_df["exploded_sig"] == True)
    ].copy()
    robust_pairs = robust_pairs.sort_values("exploded_p_adj").reset_index(drop=True)

    index_rows = []
    sheets_written = []
    skipped = []
    for i, row in robust_pairs.iterrows():
        col1, col2 = row["col1"], row["col2"]
        r = (exp_lookup or {}).get((col1, col2))
        if r is None:
            r = run_single_test(df, col1, col2, sheet)
        if r is None:
            skipped.append((col1, col2, "run_single_test returned None on re-derivation"))
            continue
        sheet_name = f"R{i+1:02d}"
        sheets_written.append(sheet_name)
        index_rows.append({
            "excel_sheet": sheet_name,
            "pair_id": f"{sheet}::{col1}::{col2}",
            "col1": col1,
            "col2": col2,
            "n": r.n,
            "shape": f"{r.shape[0]}x{r.shape[1]}",
            "global_test_method": r.method,
            "p_raw": r.p_raw,
            "p_adj_bh": r.p_adj if not np.isnan(r.p_adj) else row["exploded_p_adj"],
            "cramers_v": round(r.cramers_v, 3),
            "residual_type": "Pearson / standardized residual, unadjusted (no Haberman correction)",
            "residual_formula": "r_ij = (O_ij - E_ij) / sqrt(E_ij)",
            "caution_low_expected_freq": (
                "Global test used Fisher/Monte Carlo because >20% of cells had "
                "expected freq < 5; interpret residual magnitude with extra "
                "caution for this pair." if r.method != "chi2" else ""
            ),
        })

    index_df = pd.DataFrame(index_rows)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        header_note = pd.DataFrame({
            "NOTE": [
                "Pearson/standardized residuals, r_ij = (O_ij - E_ij) / sqrt(E_ij). "
                "Unadjusted (no Haberman correction). Descriptive/exploratory use "
                "only: no per-cell significance threshold or multiple-comparisons "
                "correction is applied. See 'caution_low_expected_freq' for pairs "
                "whose global test used Fisher or Monte Carlo.",
                f"{len(index_rows)} of {len(robust_pairs)} robust pairs exported."
                + (f" Skipped: {skipped}" if skipped else " None skipped."),
            ]
        })
        header_note.to_excel(writer, sheet_name="Index", index=False, startrow=0)
        index_df.to_excel(writer, sheet_name="Index", index=False, startrow=3)

        for i, row in robust_pairs.reset_index(drop=True).iterrows():
            if i >= len(sheets_written):
                continue
            col1, col2 = row["col1"], row["col2"]
            r = (exp_lookup or {}).get((col1, col2))
            if r is None:
                r = run_single_test(df, col1, col2, sheet)
            if r is None:
                continue
            sheet_name = sheets_written[i]
            observed = r.observed.copy()
            residuals = r.residuals.round(2).copy()
            observed.index = [f"OBSERVED: {v}" for v in observed.index]
            residuals.index = [f"RESIDUAL(raw): {v}" for v in residuals.index]
            p_adj_display = r.p_adj if not np.isnan(r.p_adj) else row["exploded_p_adj"]
            pair_label = pd.DataFrame({"PAIR": [f"{col1}  x  {col2}", f"method={r.method}, n={r.n}, p_adj(BH)={p_adj_display:.4g}"]})
            pair_label.to_excel(writer, sheet_name=sheet_name, index=False, header=False, startrow=0)
            observed.to_excel(writer, sheet_name=sheet_name, startrow=3)
            residuals.to_excel(writer, sheet_name=sheet_name, startrow=3 + len(observed) + 3)

    if skipped:
        print(f"Warning: {len(skipped)} robust pair(s) could not be re-derived for residual export: {skipped}")

    return index_df


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    sheets = load_all_sheets(XLSX_PATH)

    print("=" * 90)
    print("Article counts per sheet")
    print("=" * 90)
    for name, df in sheets.items():
        n_rows = len(df)
        n_articles = df["ID"].nunique()
        print(f"{name}: {n_rows} rows / {n_articles} unique articles "
              f"({'multi-row/article -> descriptive only' if name in INSTANCE_LEVEL_SHEETS else 'one row/article'})")
    print(f"TOTAL_ARTICLES = {TOTAL_ARTICLES}\n")

    all_screens = {}
    for sheet_name, df in sheets.items():
        print("=" * 90)
        print(f"Screening sheet: {sheet_name}")
        print("=" * 90)
        result = screen_sheet(df, sheet_name)
        if isinstance(result, tuple):
            screen_df, lookup = result
            all_screens[sheet_name] = (screen_df, lookup)
            with pd.option_context("display.max_rows", None, "display.max_colwidth", 60):
                print(screen_df.to_string(index=False))
        else:
            print("(no valid pairs found)")
        print()

    return sheets, all_screens


if __name__ == "__main__":
    sheets, all_screens = main()
