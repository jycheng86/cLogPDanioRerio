# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "rdkit>=2023.09",
#     "pandas>=2.0",
#     "numpy>=1.24",
#     "scipy>=1.10",
#     "statsmodels>=0.14",
#     "matplotlib>=3.7",
# ]
# ///
"""
ULTRA descriptor scan: which RDKit physicochemical descriptors predict the binary
zebrafish lethality endpoint, before and after adjusting for Crippen cLogP?

Design notes (single-concentration screen -> quantal logistic only):
  * Structures are standardised exactly as in the cLogP pipeline
    (FragmentParent -> Uncharger) so salt forms do not skew descriptors.
  * Every descriptor is z-scored, so ORs are "per 1 SD".
  * Wells are nested within compounds; SEs are cluster-robust by compound.
  * Two models per descriptor:
        marginal  : dead ~ z(desc)
        adjusted  : dead ~ z(desc) + z(cLogP)
    The adjusted model is the one that answers "is this anything other than
    lipophilicity?". Most RDKit descriptors are strongly collinear with cLogP,
    so Spearman rho(desc, cLogP) is reported alongside and anything |rho| > 0.8
    is flagged: an adjusted estimate there is fitted on little independent
    variance and should not be over-read.
  * ~200 descriptors are tested, so p-values are Benjamini-Hochberg corrected
    within each model family.

Usage:
    uv run ultra_descriptor_scan.py --csv df_clogp_with_descriptors.csv
    uv run ultra_descriptor_scan.py --csv df.csv --smiles-col SMILES \
        --endpoint-col "DEAD, Sick or Half Dead" --id-col name --outdir out/
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

RDLogger.DisableLog("rdApp.*")

# Okabe-Ito
OI = {
    "black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9",
    "green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2",
    "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#999999",
}

# Descriptors that are cLogP itself or a trivial restatement of it.
LOGP_ALIASES = {"MolLogP", "MolMR"}

# Fragment counts (fr_*) are sparse indicator-like; kept but flagged separately.
MIN_NONZERO_FRAC = 0.05
MAX_ABS_RHO_FLAG = 0.80


# ----------------------------------------------------------------------------- IO
def guess_col(df: pd.DataFrame, candidates, contains=None, what=""):
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    if contains:
        for c in df.columns:
            if all(tok in c.lower() for tok in contains):
                return c
    raise SystemExit(
        f"Could not identify the {what} column. Columns present:\n  "
        + "\n  ".join(map(str, df.columns))
    )


def to_binary(s: pd.Series) -> pd.Series:
    """Coerce the endpoint to 0/1, tolerating TRUE/FALSE/Yes/No/dead strings."""
    if s.dtype == bool:
        return s.astype(int)
    if pd.api.types.is_numeric_dtype(s):
        out = pd.to_numeric(s, errors="coerce")
        uniq = set(out.dropna().unique())
        if not uniq <= {0, 1}:
            raise SystemExit(f"Endpoint is numeric but not 0/1: {sorted(uniq)[:10]}")
        return out
    m = {"true": 1, "t": 1, "yes": 1, "y": 1, "1": 1, "dead": 1, "sick": 1,
         "false": 0, "f": 0, "no": 0, "n": 0, "0": 0, "alive": 0, "normal": 0}
    out = s.astype(str).str.strip().str.lower().map(m)
    if out.isna().any():
        bad = s[out.isna()].astype(str).value_counts().head(5).to_dict()
        raise SystemExit(f"Unparsed endpoint values: {bad}")
    return out


# --------------------------------------------------------------- standardisation
def build_standardiser():
    uncharger = rdMolStandardize.Uncharger()

    def standardise(smi: str):
        if not isinstance(smi, str) or not smi.strip():
            return None
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        try:
            mol = rdMolStandardize.FragmentParent(mol)
            mol = uncharger.uncharge(mol)
        except Exception:
            return None
        if mol is None or mol.GetNumHeavyAtoms() == 0:
            return None
        return mol

    return standardise


def descriptor_frame(smiles: list[str]) -> pd.DataFrame:
    """Compute the full RDKit descriptor panel once per unique SMILES."""
    standardise = build_standardiser()
    names = [n for n, _ in Descriptors._descList]
    rows, keep = [], []
    for smi in smiles:
        mol = standardise(smi)
        if mol is None:
            continue
        try:
            vals = Descriptors.CalcMolDescriptors(mol, missingVal=np.nan)
            row = [vals[n] for n in names]
        except AttributeError:  # older RDKit
            row = []
            for n, fn in Descriptors._descList:
                try:
                    row.append(fn(mol))
                except Exception:
                    row.append(np.nan)
        row.append(Crippen.MolLogP(mol))
        row.append(Chem.MolToSmiles(mol))
        rows.append(row)
        keep.append(smi)
    out = pd.DataFrame(rows, columns=names + ["cLogP_parent", "parent_smiles"])
    out.insert(0, "_smiles_in", keep)
    return out


# --------------------------------------------------------------------- modelling
def fit_logit(y, X, groups):
    """Logistic fit with cluster-robust SEs. Returns (coef, se, p) for col 1."""
    X = sm.add_constant(X, has_constant="add")
    try:
        res = sm.Logit(y, X).fit(disp=0, maxiter=200,
                                 cov_type="cluster", cov_kwds={"groups": groups})
    except Exception:
        return np.nan, np.nan, np.nan
    if not np.isfinite(res.params.iloc[1]) or res.params.abs().max() > 25:
        return np.nan, np.nan, np.nan  # likely separation
    return float(res.params.iloc[1]), float(res.bse.iloc[1]), float(res.pvalues.iloc[1])


def stars(p):
    if not np.isfinite(p):
        return "na"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def zscore(v: pd.Series) -> pd.Series:
    sd = v.std(ddof=0)
    return (v - v.mean()) / sd if sd > 0 else pd.Series(np.nan, index=v.index)


# -------------------------------------------------------------------------- plot
def forest_plot(res: pd.DataFrame, path: Path, n_top: int = 20, alpha: float = 0.05):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = res[res["adj_q"].notna()].nsmallest(n_top, "adj_q").iloc[::-1]
    if d.empty:
        print("  (no plottable adjusted results)")
        return None
    fig_h = max(3.0, 0.32 * len(d) + 1.4)
    fig, ax = plt.subplots(figsize=(6.6, fig_h))
    y = np.arange(len(d))
    lo = np.exp(d["adj_coef"] - 1.96 * d["adj_se"])
    hi = np.exp(d["adj_coef"] + 1.96 * d["adj_se"])
    orr = np.exp(d["adj_coef"])
    colors = [OI["vermillion"] if q < alpha else OI["grey"] for q in d["adj_q"]]
    flag = d["abs_rho_logp"] > MAX_ABS_RHO_FLAG

    for yi, l, h, c in zip(y, lo, hi, colors):
        ax.plot([l, h], [yi, yi], color=c, lw=1.4, solid_capstyle="round", zorder=2)
    ax.scatter(orr, y, s=26, color=colors, zorder=3,
               edgecolor="white", linewidth=0.6)
    ax.axvline(1.0, color=OI["black"], lw=0.8, ls="--", zorder=1)

    labels = [f"{n}{' †' if f else ''}" for n, f in zip(d["descriptor"], flag)]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Adjusted odds ratio per 1 SD (95% CI), cLogP-controlled", fontsize=9)
    ax.set_title("ULTRA: descriptors vs. lethality, independent of lipophilicity",
                 fontsize=10, loc="left")

    xmax = ax.get_xlim()[1]
    for yi, q in zip(y, d["adj_q"]):
        ax.text(xmax * 1.04, yi, stars(q), va="center", fontsize=8, color=OI["black"])

    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8)
    fig.text(0.01, 0.01,
             "*** q<0.001  ** q<0.01  * q<0.05  ns otherwise;  "
             f"† |Spearman rho| with cLogP > {MAX_ABS_RHO_FLAG}",
             fontsize=7, color=OI["grey"])
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


# -------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--smiles-col")
    ap.add_argument("--endpoint-col")
    ap.add_argument("--id-col", help="compound identifier used for SE clustering")
    ap.add_argument("--logp-col", help="existing cLogP column; default recomputes from parent")
    ap.add_argument("--outdir", default="ultra_descriptor_out")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--n-top", type=int, default=20)
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv, low_memory=False)
    print(f"Loaded {args.csv}: {len(df):,} rows x {df.shape[1]} cols")

    smi_c = args.smiles_col or guess_col(df, ["smiles", "SMILES", "canonical_smiles"],
                                         contains=["smiles"], what="SMILES")
    end_c = args.endpoint_col or guess_col(df, ["DEAD, Sick or Half Dead", "dead"],
                                           contains=["dead"], what="endpoint")
    id_c = args.id_col or guess_col(
        df, ["name", "drug", "compound", "compound_name", "drug_name", "cid", "inchikey"],
        contains=["name"], what="compound-ID")
    print(f"  SMILES={smi_c!r}  endpoint={end_c!r}  cluster={id_c!r}")

    df = df[df[smi_c].notna() & df[end_c].notna()].copy()
    df["_dead"] = to_binary(df[end_c])
    print(f"  usable wells: {len(df):,}   event rate: {df['_dead'].mean():.3f}   "
          f"compounds: {df[id_c].nunique():,}")

    uniq = sorted(df[smi_c].astype(str).unique())
    print(f"Computing descriptors for {len(uniq):,} unique SMILES ...")
    desc = descriptor_frame(uniq)
    failed = len(uniq) - len(desc)
    if failed:
        print(f"  WARNING: {failed} SMILES failed parse/standardisation and were dropped")

    df = df.merge(desc, left_on=df[smi_c].astype(str), right_on="_smiles_in", how="inner")
    print(f"  wells retained after merge: {len(df):,}")

    # cLogP covariate
    if args.logp_col:
        df["_clogp"] = pd.to_numeric(df[args.logp_col], errors="coerce")
        print(f"  cLogP covariate: existing column {args.logp_col!r}")
    else:
        df["_clogp"] = df["cLogP_parent"]
        print("  cLogP covariate: recomputed Crippen MolLogP on standardised parent")
    df = df[np.isfinite(df["_clogp"])]
    df["_z_clogp"] = zscore(df["_clogp"])

    desc_names = [n for n, _ in Descriptors._descList if n not in LOGP_ALIASES]
    desc_names = [n for n in desc_names if n in df.columns]

    y = df["_dead"].to_numpy()
    groups = df[id_c].astype(str).to_numpy()

    rows = []
    for i, name in enumerate(desc_names, 1):
        v = pd.to_numeric(df[name], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if v.isna().mean() > 0.05:
            continue
        v = v.fillna(v.median())
        if v.nunique() < 3 or v.std(ddof=0) == 0:
            continue
        if (v != 0).mean() < MIN_NONZERO_FRAC:
            continue  # too sparse to be informative at this n

        z = zscore(v)
        rho = stats.spearmanr(v, df["_clogp"]).statistic

        m_coef, m_se, m_p = fit_logit(y, pd.DataFrame({"z": z.to_numpy()}), groups)
        a_coef, a_se, a_p = fit_logit(
            y, pd.DataFrame({"z": z.to_numpy(), "z_clogp": df["_z_clogp"].to_numpy()}),
            groups)

        rows.append(dict(
            descriptor=name,
            n_wells=len(df), n_compounds=df[id_c].nunique(),
            rho_logp=rho, abs_rho_logp=abs(rho) if np.isfinite(rho) else np.nan,
            marg_coef=m_coef, marg_se=m_se, marg_p=m_p,
            marg_OR=np.exp(m_coef) if np.isfinite(m_coef) else np.nan,
            adj_coef=a_coef, adj_se=a_se, adj_p=a_p,
            adj_OR=np.exp(a_coef) if np.isfinite(a_coef) else np.nan,
        ))
        if i % 25 == 0:
            print(f"  ... {i}/{len(desc_names)} descriptors")

    res = pd.DataFrame(rows)
    if res.empty:
        raise SystemExit("No descriptor passed QC — check the input file.")

    for fam in ("marg", "adj"):
        ok = res[f"{fam}_p"].notna()
        res[f"{fam}_q"] = np.nan
        if ok.any():
            res.loc[ok, f"{fam}_q"] = multipletests(
                res.loc[ok, f"{fam}_p"], method="fdr_bh")[1]
        res[f"{fam}_stars"] = res[f"{fam}_q"].map(stars)

    res["adj_OR_lo"] = np.exp(res["adj_coef"] - 1.96 * res["adj_se"])
    res["adj_OR_hi"] = np.exp(res["adj_coef"] + 1.96 * res["adj_se"])
    res["collinear_flag"] = res["abs_rho_logp"] > MAX_ABS_RHO_FLAG
    res = res.sort_values("adj_q", na_position="last").reset_index(drop=True)

    res_path = out / "descriptor_scan_results.csv"
    res.to_csv(res_path, index=False)

    # tidy data behind the figure, so the same plot can be rebuilt in ggplot2
    fig_data = res[res["adj_q"].notna()].nsmallest(args.n_top, "adj_q")[
        ["descriptor", "adj_OR", "adj_OR_lo", "adj_OR_hi", "adj_q", "adj_stars",
         "rho_logp", "collinear_flag"]]
    fig_data.to_csv(out / "figure_data.csv", index=False)
    fig_path = forest_plot(res, out / "descriptor_forest.png",
                           n_top=args.n_top, alpha=args.alpha)

    sig = res[(res["adj_q"] < args.alpha)]
    sig_clean = sig[~sig["collinear_flag"]]
    print("\n" + "=" * 72)
    print(f"Descriptors tested: {len(res)}")
    print(f"Significant marginally (q<{args.alpha}): {(res['marg_q'] < args.alpha).sum()}")
    print(f"Significant after cLogP adjustment:      {len(sig)}  "
          f"(of which {len(sig_clean)} not collinear with cLogP)")
    if len(sig_clean):
        print(f"\nTop cLogP-independent hits (OR per 1 SD):")
        for _, r in sig_clean.head(15).iterrows():
            print(f"  {r.descriptor:<28} OR={r.adj_OR:5.2f} "
                  f"[{r.adj_OR_lo:4.2f}-{r.adj_OR_hi:5.2f}]  "
                  f"q={r.adj_q:.2e} {r.adj_stars}  rho_logP={r.rho_logp:+.2f}")
    print("=" * 72)
    print(f"\nWrote: {res_path}")
    print(f"       {out / 'figure_data.csv'}")
    if fig_path:
        print(f"       {fig_path}")


if __name__ == "__main__":
    sys.exit(main())
