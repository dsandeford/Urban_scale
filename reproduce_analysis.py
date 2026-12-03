#!/usr/bin/env python3
"""
reproduce_analysis.py

Reproduces the data processing, analyses, and figures for
"The energetic limits to urban scale in ancient societies" (D. S. Sandeford).

This single script replaces 0UpdatePolsVars.R, 1ProcDat.R, 2AggrAvg.R, and 3Urban.R.
It reads only the data files already in the repository:

    polities_all.csv                  Seshat polity list (NGA, PolID, Start, End, Dupl)
    variables.csv                     Seshat variable list (Variable, ShortName, ...)
    full_stripped_oct2020.csv         Seshat Equinox scrape (27 Oct 2020)
    HistYield+.csv                    Agricultural yield (I) by NGA and century
    Supplementary Information 1.csv   Built-up area (A) and population (N) of preindustrial cities
    Roadways-Energy.csv               Road network length and energy use, contemporary countries
    Railways-Energy.csv               Rail network length and energy use, contemporary countries

Usage:
    python3 reproduce_analysis.py [--data-dir DIR] [--out-dir DIR]

Requirements: Python 3.9+, numpy, pandas, scipy, matplotlib.

Outputs (in --out-dir, default ./output):
    urbanData.csv                     Polity-century table used in all Seshat regressions
    regression_results.csv            All regressions: OLS slope, OLS and HC1 standard errors,
                                      p-values, R^2, adjusted R^2, Breusch-Pagan p
    Figure1_polity_schematic.(pdf|png)
    Figure2_energy_infrastructure.(pdf|png)
    Figure3_territory_intensity.(pdf|png)
    Figure4_urban_scaling.(pdf|png)
    Supplementary_Figure1_residuals.(pdf|png)
    Figure5_hinterland.(pdf|png)

Conventions:
    - All regressions are log10-log10 OLS.
    - Slopes are reported with heteroskedasticity-robust (HC1) standard errors and p-values.
    - R^2 shown in figures is adjusted R^2.
    - In the hinterland regression the lowest-tier population, (N_P - N)/(L - 1), is the
      response variable and the population of the largest settlement, N, is the predictor.
"""

import argparse
import math
import os

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path
from matplotlib.ticker import MaxNLocator


# =============================================================================
# 1. Seshat data processing (formerly 0UpdatePolsVars.R and 1ProcDat.R)
# =============================================================================

CATEGORICAL = {"present": "1", "inferred present": "1", "inferred absent": "0", "absent": "0",
               "suspected unknown": "0", "unknown": "", "uncoded": "", "not applicable": ""}

# Manual corrections, identified by polity, variable, and the original coded value.
# (In 1ProcDat.R these were applied by row position in CanonDat.)
MANUAL_CORRECTIONS = [
    # CnEHan*: two population values were scraped as single strings
    ("CnEHan*", "Polity Population", "480000-53869588", 480000, 53869588),
    ("CnEHan*", "Polity Population", "49150220-49730550", 49150220, 49730550),
    # IrSusa1 (Hole 1987: 91). The number of occupied sites in Susiana fell from 82 to 53,
    # so a decline of about 50%, not 90%, is assumed after -3900.
    ("IrSusa1", "Polity Population", "8000", 8500, 25000),
    ("IrSusa1", "Polity Population", "800", 8500 / 2, 25000 / 2),
    ("IrSusa1", "Polity territory", "1", 1500, 2100),                     # Hole 1987: 73, 90
    ("IrSusa1", "Population of the largest settlement", "350", 750, 3600),
]

# Polities whose territory values are set to missing (2AggrAvg.R)
TERRITORY_NA = ["MlJeJe1", "EcJivaE", "USMisSp", "IrSusa1"]


def r_numeric(x):
    """Equivalent of R's as.numeric() on a string: NaN if the value cannot be parsed."""
    try:
        return float(str(x).strip())
    except (TypeError, ValueError):
        return np.nan


def convert_date(d):
    if d.endswith("BCE"):
        return str(-int(d[:-3]))
    if d.endswith("CE"):
        return str(int(d[:-2]))
    return d


def build_canon_data(data_dir, polities, variables):
    """Read the Seshat scrape and select the variables and polities to be processed."""
    path = os.path.join(data_dir, "full_stripped_oct2020.csv")
    lines = [l for l in open(path, encoding="utf-8").read().split("\n") if l]
    rows = [l.split(",") for l in lines]               # the scrape is unquoted (R: quote = "")
    cols = [c.replace(" ", ".") for c in rows[0]]
    dat = pd.DataFrame(rows[1:], columns=cols)
    dat = dat[dat.Polity != "Code book"].drop(columns="Error.Note")

    # Assign NGAs; drop non-NGA macrostates
    nga = polities.groupby("PolID").NGA.agg(list).to_dict()
    dat["NGA"] = [nga[p][0] if len(nga.get(p, [])) == 1 else n for p, n in zip(dat.Polity, dat.NGA)]
    dat = dat[dat.NGA != "NGA"]

    canon = pd.concat([dat[dat.Variable == v] for v in variables.Variable], ignore_index=True)
    canon = canon[canon.Polity.isin(set(polities.PolID))]
    canon = canon[~canon.Section.isin(["Economy variables",
                                       "Economy and Technology variables (NGA-Level)"])]
    canon = canon.reset_index(drop=True)

    for pol, var, old, new_from, new_to in MANUAL_CORRECTIONS:
        hit = (canon.Polity == pol) & (canon.Variable == var) & (canon["Value.From"] == old)
        if hit.sum() != 1:
            raise RuntimeError(f"Manual correction for {pol} / {var} / {old} matched {hit.sum()} rows")
        canon.loc[hit, "Value.From"] = str(new_from)
        canon.loc[hit, "Value.To"] = str(new_to)
    return canon


def process_values(canon):
    """Recode categorical values and dates; merge uncertain and disputed values; average ranges."""
    sel = canon.copy()
    for c in ["Value.From", "Value.To"]:
        sel[c] = sel[c].map(lambda x: CATEGORICAL.get(x, x))
    for c in ["Date.From", "Date.To"]:
        sel[c] = sel[c].map(convert_date)

    keys = ["NGA", "Polity", "Section", "Subsection", "Variable", "Date.From", "Date.To",
            "Fact.Type", "Value.Note", "Date.Note"]

    # Uncertain values: consecutive matching rows become a range (comparisons on unmodified data)
    s0 = sel.reset_index(drop=True)
    s1 = s0.copy()
    k = s0[keys].values
    for i in range(len(s0) - 1):
        if s0.at[i, "Value.Note"] == "uncertain" and (k[i] == k[i + 1]).all():
            s1.at[i, "Value.To"] = s1.at[i + 1, "Value.From"]
            s1.at[i + 1, "Value.Note"] = "eliminate"
    s1 = s1[s1["Value.Note"] != "eliminate"].reset_index(drop=True)

    # Disputed values: same, comparisons on the data as modified
    for i in range(len(s1) - 1):
        if s1.at[i, "Value.Note"] == "disputed" and \
                all(s1.at[i, c] == s1.at[i + 1, c] for c in keys):
            s1.at[i, "Value.To"] = s1.at[i + 1, "Value.From"]
            s1.at[i + 1, "Value.Note"] = "eliminate"
    s1 = s1[s1["Value.Note"] != "eliminate"].reset_index(drop=True)

    # Ranges are replaced by their midpoint
    s1["Value.From"] = [(r_numeric(a) + r_numeric(b)) / 2 if b != "" else a
                        for a, b in zip(s1["Value.From"], s1["Value.To"])]
    return s1


def build_time_series(sel, polities_all, variables):
    """Polity-century table (TSDat): one row per polity per century."""
    var_names, short = list(variables.Variable), list(variables.ShortName)

    undated = sel[sel["Date.From"] == ""]
    undated_first = {}
    for p, v, x in zip(undated.Polity, undated.Variable, undated["Value.From"]):
        undated_first.setdefault((p, v), x)

    recs = []
    for _, pr in polities_all.iterrows():
        tmin, tmax = math.ceil(0.01 * float(pr.Start)), math.floor(0.01 * float(pr.End))
        seq = range(tmin, tmax + 1) if tmin <= tmax else range(tmin, tmax - 1, -1)
        for t in seq:
            r = {"NGA": pr.NGA, "PolID": pr.PolID, "Time": 100 * t}
            for v, s in zip(var_names, short):
                r[s] = undated_first.get((pr.PolID, v))
            recs.append(r)
    ts = pd.DataFrame(recs).astype(object)

    # Time-stamped values override undated values; a single date covers +/- 49 years
    dated = sel[sel["Date.From"] != ""].copy()
    single = dated["Date.To"] == ""
    t0 = dated.loc[single, "Date.From"].astype(float)
    dated.loc[single, "Date.From"] = (t0 - 49).astype(int).astype(str)
    dated.loc[single, "Date.To"] = (t0 + 49).astype(int).astype(str)
    dated["df"] = dated["Date.From"].astype(float)
    dated["dt"] = dated["Date.To"].astype(float)
    index = {k: g[["df", "dt", "Value.From"]].values
             for k, g in dated.groupby(["NGA", "Polity", "Variable"], sort=False)}
    for i in range(len(ts)):
        nga, pol, t = ts.at[i, "NGA"], ts.at[i, "PolID"], ts.at[i, "Time"]
        for v, s in zip(var_names, short):
            g = index.get((nga, pol, v))
            if g is None:
                continue
            for df_, dt_, val in g:
                if df_ <= t <= dt_:
                    ts.at[i, s] = val
                    break

    def to_num(x):
        if x is None or (isinstance(x, float) and np.isnan(x)) or x in ("", "U", "U*"):
            return -999.0
        return r_numeric(x)
    for s in short:
        ts[s] = ts[s].map(to_num)

    # Flag consecutive rows that repeat all values of the previous century
    key = ts[["NGA", "PolID"] + short].astype(str).values
    ts["uniq"] = ["y"] + ["n" if (key[i] == key[i - 1]).all() else "y" for i in range(1, len(ts))]
    dupl = dict(zip(zip(polities_all.NGA, polities_all.PolID), polities_all.Dupl))
    ts["Dupl"] = [dupl[(a, b)] for a, b in zip(ts.NGA, ts.PolID)]
    return ts


def build_urban_data(data_dir, ts):
    """Log-transformed polity-century table with agricultural yield (formerly 2AggrAvg.R)."""
    def lg(x):
        return np.log10(x) if (not np.isnan(x)) and x != 0 and x != -999 else np.nan
    u = pd.DataFrame({"NGA": ts.NGA, "PolID": ts.PolID, "Time": ts.Time,
                      "Pop": ts.PolPop.map(lg), "Cap": ts.CapPop.map(lg), "Terr": ts.PolTerr.map(lg),
                      "SL": ts.SettlHier.where(ts.SettlHier != -999),
                      "uniq": ts.uniq, "Dupl": ts.Dupl})

    hy = pd.read_csv(os.path.join(data_dir, "HistYield+.csv"), keep_default_na=False)
    hy = hy.set_index(hy.columns[0])
    col_for_time = dict(zip(hy.loc["Time"].astype(float).values, hy.columns))
    agri = []
    for nga, t in zip(u.NGA, u.Time):
        if t >= -10000 and t in col_for_time and (hy.index == nga).sum() == 1:
            agri.append(float(hy.at[nga, col_for_time[t]]))
        else:
            agri.append(np.nan)
    u["Agri"] = agri

    u = u[(u.Dupl == "n") & (u.uniq == "y")].drop(columns=["uniq", "Dupl"]).reset_index(drop=True)
    u.loc[u.PolID.isin(TERRITORY_NA), "Terr"] = np.nan
    return u


# =============================================================================
# 2. Regression
# =============================================================================

def ols(y, x, groups=None):
    """Log-log OLS of y on x, optionally with fixed effects for `groups`.
    Returns slope, intercept, OLS and HC1 standard errors and p-values, R^2, adjusted R^2,
    Breusch-Pagan (Koenker) p-value, fitted values, and residuals."""
    y = np.asarray(y, float); x = np.asarray(x, float)
    Z = np.column_stack([np.ones(len(y)), x])
    if groups is not None:
        g = np.asarray(groups, dtype=object)
        levels = sorted(set(g))
        Z = np.column_stack([Z] + [(g == L).astype(float) for L in levels[1:]])
    n, k = Z.shape
    ZtZi = np.linalg.pinv(Z.T @ Z)
    b = ZtZi @ Z.T @ y
    f = Z @ b; e = y - f; df = n - k
    V = (e @ e / df) * ZtZi
    V1 = ZtZi @ ((Z * (e**2)[:, None]).T @ Z) @ ZtZi * n / df          # HC1
    se, se1 = np.sqrt(V[1, 1]), np.sqrt(V1[1, 1])
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    X2 = np.column_stack([np.ones(n), x]); u2 = e**2
    gam = np.linalg.lstsq(X2, u2, rcond=None)[0]
    r2u = 1 - ((u2 - X2 @ gam)**2).sum() / ((u2 - u2.mean())**2).sum()
    return dict(n=n, slope=b[1], intercept=b[0], se_ols=se, p_ols=2 * stats.t.sf(abs(b[1] / se), df),
                se_hc1=se1, p_hc1=2 * stats.t.sf(abs(b[1] / se1), df),
                r2=r2, r2_adj=1 - (1 - r2) * (n - 1) / df, bp_p=stats.chi2.sf(n * r2u, 1),
                fitted=f, resid=e)


def regression_samples(u, area, roads, rails):
    """(response, predictor, data frame) for each regression, with the sample rules in the paper."""
    u = u.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        u["Rural"] = np.log10(10**u.Pop - 10**u.Cap)
        u["Y"] = np.log10(u.Agri * 100) + u.Terr                       # Y = c4 A_P I (km2 -> ha)
        u["logI"] = np.log10(u.Agri.where(u.Agri > 0))
        u["Hint"] = u.Rural - np.log10(u.SL - 1)
    for c in ["Rural", "Y", "logI", "Hint"]:
        u.loc[~np.isfinite(u[c]), c] = np.nan

    s = {}
    d = area.dropna(subset=["log N", "log A"]); s["A on N"] = (d["log A"], d["log N"], d)
    d = u.dropna(subset=["Y", "Cap"]); s["Y on N"] = (d.Y, d.Cap, d)
    d = u[u.Pop > u.Cap + 0.3].dropna(subset=["Cap", "Pop"]); s["N on N_P"] = (d.Cap, d.Pop, d)
    d = u.dropna(subset=["Terr", "Pop"]); s["A_P on N_P"] = (d.Terr, d.Pop, d)
    d = u.dropna(subset=["logI", "Pop"]); s["I on N_P"] = (d.logI, d.Pop, d)
    d = u[u.SL > 1].dropna(subset=["Hint", "Cap"]); s["N_fN_v on N"] = (d.Hint, d.Cap, d)
    d = u.dropna(subset=["Rural", "Cap"]); s["N_P - N on N"] = (d.Rural, d.Cap, d)
    d = u[u.Agri > 0].dropna(subset=["Cap"]).copy(); d["NI"] = d.logI + d.Cap
    s["NI on N"] = (d.NI, d.Cap, d)
    s["Energy on road length"] = (np.log10(roads.TFC_PJ_IEA), np.log10(roads.Total_km), roads)
    s["Energy on rail length"] = (rails.log_total_E, rails.log_rail_lines_km, rails)
    return s


def run_regressions(samples):
    out = []
    def add(name, spec, r, **extra):
        out.append(dict(regression=name, specification=spec,
                        **{k: v for k, v in r.items() if k not in ("fitted", "resid")}, **extra))

    for name, (y, x, d) in samples.items():
        add(name, "full sample", ols(y, x))

    # Fixed effects for natural geographic area (NGA)
    for name in ["Y on N", "N on N_P"]:
        y, x, d = samples[name]
        add(name, "NGA fixed effects", ols(y, x, groups=d.NGA.values), n_groups=d.NGA.nunique())

    # Trimming the top and bottom 5% and 10% of cases by N
    trims = [("A on N", "N", "x"), ("Y on N", "N", "x"), ("N on N_P", "N", "y"), ("N on N_P", "N_P", "x")]
    for name, var, which in trims:
        y, x, d = samples[name]
        t = x if which == "x" else y
        for q in (0.05, 0.10):
            keep = (t >= t.quantile(q)) & (t <= t.quantile(1 - q))
            add(name, f"trimmed {int(q * 100)}% by {var}", ols(y[keep], x[keep]))
    return pd.DataFrame(out)


# =============================================================================
# 3. Figures
# =============================================================================

NAVY = "navy"
POINT = "#bebebe"

def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "axes.grid": True, "grid.color": "#ebebeb", "grid.linewidth": 0.8,
                         "xtick.major.size": 0, "ytick.major.size": 0,
                         "xtick.color": "#4d4d4d", "ytick.color": "#4d4d4d"})


def scatter_panel(ax, x, y, xlabel, ylabel, ysym, xsym, tag=None):
    x = np.asarray(x, float); y = np.asarray(y, float)
    r = ols(y, x)
    ax.scatter(x, y, s=12, color=POINT, alpha=0.5, linewidths=0, zorder=2)
    xs = np.array([x.min(), x.max()])
    ax.plot(xs, r["intercept"] + r["slope"] * xs, color=NAVY, alpha=0.5, lw=1.8, zorder=3)
    a = f"{r['intercept']:.2f}".replace("-", "−")
    ax.text(0.5, 1.0, f"${ysym}$ = {a} + {r['slope']:.2f} ${xsym}$     $\\it{{R}}^2$ = {r['r2_adj']:.2f}",
            transform=ax.transAxes, ha="center", va="bottom")
    ax.xaxis.set_major_locator(MaxNLocator(6)); ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    if tag:
        ax.text(-0.14, 1.0, tag, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom")


def save(fig, out_dir, name):
    fig.savefig(os.path.join(out_dir, name + ".pdf"))
    fig.savefig(os.path.join(out_dir, name + ".png"), dpi=300)
    plt.close(fig)


def figure1_schematic(out_dir):
    """Self-similar settlement hierarchy: branching ratio 3, three levels, settlement population
    falling by a factor of 3 per level (equal total population per level). Marker area is
    proportional to settlement population."""
    plt.rcParams.update({"axes.grid": False})
    b, L = 3, 3
    n_leaf = b ** (L - 1)
    xs = {L - 1: np.arange(n_leaf, dtype=float)}
    for lev in range(L - 2, -1, -1):
        xs[lev] = xs[lev + 1].reshape(-1, b).mean(axis=1)
    ys = {lev: (L - 1 - lev) * 1.6 for lev in range(L)}
    pop = {lev: b ** (L - 1 - lev) for lev in range(L)}
    colors = {0: "#1f3a7a", 1: "#5b6fa8", 2: "#9fb0d6"}
    grey = "#8c8c8c"

    fig, ax = plt.subplots(figsize=(10, 5.4))
    cx, cy = xs[0][0], ys[1] + 0.15
    ea, eb = 5.7, 3.2
    th = np.linspace(0, 2 * np.pi, 400)
    bx, by = cx + ea * np.cos(th), cy + eb * np.sin(th)
    ax.fill(bx, by, color="#eef1f7", zorder=0)
    ax.plot(bx, by, color=grey, lw=1.2, ls=(0, (5, 3)), zorder=0)
    ax.text(cx, cy - eb - 0.2, "Polity territory, $A_P$", ha="center", va="top", color="#444444")

    for lev in range(L - 1):
        for i, xp in enumerate(xs[lev]):
            for xc in xs[lev + 1][i * b:(i + 1) * b]:
                ax.plot([xp, xc], [ys[lev], ys[lev + 1]], color=grey, lw=1.2, zorder=1)
    for lev in range(L):
        ax.scatter(xs[lev], np.full(len(xs[lev]), ys[lev]), s=260 * pop[lev], color=colors[lev],
                   edgecolor="white", linewidth=1.5, zorder=2)

    # Exchange between the largest settlement and the agricultural villages
    def arc(d, y0, y1):
        A, B = ea + d, eb + d
        t = np.linspace(np.pi - np.arcsin((y0 - cy) / B), np.pi - np.arcsin((y1 - cy) / B), 120)
        return np.column_stack([cx + A * np.cos(t), cy + B * np.sin(t)])
    for d, col, y0, y1 in [(0.35, colors[0], ys[0], ys[L - 1]), (0.75, "#8fa3cf", ys[L - 1], ys[0])]:
        ax.add_patch(FancyArrowPatch(path=Path(arc(d, y0, y1)),
                                     arrowstyle="-|>,head_length=6,head_width=3", lw=1.4, color=col, zorder=3))
    xl = cx - ea - 1.05
    ax.text(xl, ys[0] - 0.15, "Political, cultural,\nmilitary, and economic\ngoods and services",
            ha="right", va="top", fontsize=9.5)
    ax.text(xl, ys[L - 1] + 0.15, "Surplus agricultural\noutput and raw materials",
            ha="right", va="bottom", fontsize=9.5)

    labels = ["Level 1: largest settlement, $N$", "Level 2: 3 settlements",
              "Level 3: $N_f$ agricultural villages,\neach of population $N_v$"]
    for lev in range(L):
        ax.text(cx + ea + 0.4, ys[lev], labels[lev], va="center", ha="left")
    ax.set_xlim(cx - ea - 4.6, cx + ea + 4.3); ax.set_ylim(cy - eb - 1.0, cy + eb + 0.4)
    ax.axis("off")
    fig.tight_layout()
    save(fig, out_dir, "Figure1_polity_schematic")
    style()


def make_figures(samples, out_dir):
    style()
    figure1_schematic(out_dir)

    # Figure 2: energy use and infrastructural length, contemporary societies
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.3))
    y, x, _ = samples["Energy on road length"]
    scatter_panel(axs[0], x, y, "log Length of road network (km)",
                  "log Total final energy consumption (PJ/y)", r"log\ Energy", r"log\ Length", "A")
    y, x, _ = samples["Energy on rail length"]
    scatter_panel(axs[1], x, y, "log Length of rail lines (km)",
                  "log Energy use (kg of oil equivalent/y)", r"log\ Energy", r"log\ Length", "B")
    fig.tight_layout(w_pad=3); save(fig, out_dir, "Figure2_energy_infrastructure")

    # Figure 3: polity territory and agricultural intensity
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.3))
    y, x, _ = samples["A_P on N_P"]
    scatter_panel(axs[0], x, y, "log Polity population size, $N_P$", "log $A_P$ (km$^2$)",
                  r"log\ A_P", r"log\ N_P", "A")
    y, x, _ = samples["I on N_P"]
    scatter_panel(axs[1], x, y, "log Polity population size, $N_P$", "log $I$ (tons/ha/y)",
                  r"log\ I", r"log\ N_P", "B")
    fig.tight_layout(w_pad=3); save(fig, out_dir, "Figure3_territory_intensity")

    # Figure 4: built-up area, socioeconomic production, and urban scale (stacked, as in 3Urban.R)
    fig, axs = plt.subplots(3, 1, figsize=(6.5, 12))
    y, x, _ = samples["A on N"]
    scatter_panel(axs[0], x, y, "log Population size of the largest settlement, $N$", "log $A$ (ha)",
                  r"log\ A", r"log\ N", "A")
    y, x, _ = samples["Y on N"]
    scatter_panel(axs[1], x, y, "log Population size of the largest settlement, $N$", "log $Y$ (tons/y)",
                  r"log\ Y", r"log\ N", "B")
    y, x, _ = samples["N on N_P"]
    scatter_panel(axs[2], x, y, "log Polity population size, $N_P$", "log $N$",
                  r"log\ N", r"log\ N_P", "C")
    fig.tight_layout(h_pad=2.5); save(fig, out_dir, "Figure4_urban_scaling")

    # Supplementary Figure 1: residuals against fitted values for Figure 4
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.0))
    for ax, name, xl, tag in zip(axs, ["A on N", "Y on N", "N on N_P"],
                                 ["Fitted log $A$ (ha)", "Fitted log $Y$ (tons/y)", "Fitted log $N$"],
                                 ["A", "B", "C"]):
        y, x, _ = samples[name]; r = ols(y, x)
        ax.axhline(0, color=NAVY, alpha=0.5, lw=1.8, zorder=1)
        ax.scatter(r["fitted"], r["resid"], s=12, color=POINT, alpha=0.6, linewidths=0, zorder=2)
        ax.xaxis.set_major_locator(MaxNLocator(6)); ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.set_xlabel(xl); ax.set_ylabel("Residual")
        p = r["bp_p"]
        ptxt = f"{p:.2f}" if p >= 0.01 else f"{p:.1e}".replace("e-", " × 10$^{-") + "}$"
        ax.text(0.5, 1.0, f"Breusch–Pagan $p$ = {ptxt}", transform=ax.transAxes, ha="center", va="bottom")
        ax.text(-0.14, 1.0, tag, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom")
    fig.tight_layout(w_pad=3); save(fig, out_dir, "Supplementary_Figure1_residuals")

    # Hinterland population against the population of the largest settlement
    fig, ax = plt.subplots(figsize=(5.6, 4.3))
    y, x, _ = samples["N_fN_v on N"]
    scatter_panel(ax, x, y, "log Population size of the largest settlement, $N$",
                  "log Hinterland population, $N_fN_v$", r"log\ N_fN_v", r"log\ N")
    fig.tight_layout(); save(fig, out_dir, "Figure5_hinterland")


# =============================================================================
# 4. Main
# =============================================================================

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--data-dir", default=here, help="directory containing the data files")
    ap.add_argument("--out-dir", default=os.path.join(here, "output"), help="directory for outputs")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    dd = args.data_dir

    polities_all = pd.read_csv(os.path.join(dd, "polities_all.csv"), dtype=str, keep_default_na=False)
    polities = polities_all[polities_all.Dupl == "n"]
    variables = pd.read_csv(os.path.join(dd, "variables.csv"), dtype=str, keep_default_na=False)
    variables = variables[variables.Variable != "Other"].reset_index(drop=True)

    print("Processing Seshat data ...")
    canon = build_canon_data(dd, polities, variables)
    sel = process_values(canon)
    ts = build_time_series(sel, polities_all, variables)
    urban = build_urban_data(dd, ts)
    urban.to_csv(os.path.join(args.out_dir, "urbanData.csv"), index=False)
    print(f"  urbanData: {len(urban)} polity-centuries, {urban.PolID.nunique()} polities")

    area = pd.read_csv(os.path.join(dd, "Supplementary Information 1.csv"))
    roads = pd.read_csv(os.path.join(dd, "Roadways-Energy.csv"))
    roads = roads[(roads.Country != "Singapore") & (roads.TFC_PJ_IEA > 0) & (roads.Total_km > 0)]
    rails = pd.read_csv(os.path.join(dd, "Railways-Energy.csv")).dropna(
        subset=["log_total_E", "log_rail_lines_km"])

    samples = regression_samples(urban, area, roads, rails)
    res = run_regressions(samples)
    res.to_csv(os.path.join(args.out_dir, "regression_results.csv"), index=False)

    print("\nRegressions (log-log OLS; slope ± HC1 standard error)")
    for _, r in res.iterrows():
        print(f"  {r.regression:24s} {r.specification:24s} n = {r.n:4d}  "
              f"slope = {r.slope:.3f} ± {r.se_hc1:.3f}  p = {r.p_hc1:.2g}  R² = {r.r2:.2f} (adj. {r.r2_adj:.2f})")

    print("\nDrawing figures ...")
    make_figures(samples, args.out_dir)
    print(f"Done. Outputs written to {args.out_dir}")


if __name__ == "__main__":
    main()
