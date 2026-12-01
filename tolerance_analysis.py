"""
tolerance_analysis.py
=====================

Phase 2 of the project: takes the winning design from a sweep run and asks
"if a factory builds this with small dimension errors, how many antennas still
work?"

Method (Monte Carlo)
--------------------
1. Read the selected design (L, W, inset y0) from a sweep run's
   ``sweep_summary.csv``.
2. Build the same HFSS model, with a narrower frequency sweep centred on the
   design's resonant frequency for finer resolution.
3. Solve the nominal design once (sample 0), then N random "manufactured"
   copies. Each copy gets an independent random error on L, W and y0, drawn
   from a normal distribution with sigma = tol/3 (so 99.7 % of errors fall
   inside +/- tol), clipped to +/- tol.
4. A copy PASSES if it is still matched at the spec frequency:
   S11(f_spec) <= -10 dB. f_spec defaults to the f_r of the nominal copy
   solved in this same study (not the sweep's value), so mesh differences
   between the two studies do not count as manufacturing errors.
5. Yield = passing copies / N. A straight-line fit of f_r against the three
   errors gives how many MHz the resonance moves per mm of each error.

Output: ``results/<Frequency>_<Date>_tolerance/``
    tolerance_samples.csv       every copy: errors, f_r, S11 at f_spec, pass/fail
    s11_tolerance.png           S11 of every copy over the nominal design
    tolerance_distribution.png  S11-at-spec histogram + f_r sensitivity bars
    simulation.log              settings, per-copy runtime/convergence, yield

Example
-------
    python tolerance_analysis.py results/2.40GHz_2026-11-20
    python tolerance_analysis.py results/2.40GHz_2026-11-20 --samples 30 --tol 0.025
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from argparse import Namespace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

import analyze_results as ar
import generate_and_simulate as gs
from analyze_results import BLUE, CONTEXT, GRID, INK, INK_2, MUTED, ORANGE, SURFACE, plt

REPO_ROOT = Path(__file__).resolve().parent
log = gs.log


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------
def load_nominal(run_dir: Path) -> dict:
    """Selected design + substrate settings of a sweep run."""
    df = pd.read_csv(run_dir / "sweep_summary.csv")
    w = df[df["selected"]].iloc[0]
    nom = {
        "design_id": int(w["design_id"]),
        "L_mm": float(w["patch_length_L_mm"]),
        "W_mm": float(w["patch_width_W_mm"]),
        "inset_mm": float(w["feed_inset_mm"]),
        "feed_w_mm": float(w["feed_width_mm"]),
        "f_r_GHz": float(w["f_r_GHz"]),
        "s11_min_dB": float(w["s11_min_dB"]),
    }
    run_json = gs.WORK_ROOT / run_dir.name / "run.json"
    if run_json.exists():
        args = json.loads(run_json.read_text())["args"]
        nom.update(target_GHz=args["freq"], er=args["er"], tand=args["tand"], h=args["h"])
    else:
        m = re.match(r"([\d.]+)GHz_", run_dir.name)
        nom.update(target_GHz=float(m.group(1)) if m else nom["f_r_GHz"])
    return nom


def latest_sweep_run() -> Path | None:
    runs = [p for p in (REPO_ROOT / "results").glob("*GHz_*")
            if p.is_dir() and "tolerance" not in p.name and (p / "sweep_summary.csv").exists()]
    return max(runs, key=lambda p: p.stat().st_mtime) if runs else None


def make_run_dirs(target_ghz: float) -> tuple[Path, Path]:
    base = f"{target_ghz:.2f}GHz_{datetime.now():%Y-%m-%d}_tolerance"
    name, n = base, 2
    while (gs.RESULTS_ROOT / name).exists() or (gs.WORK_ROOT / name).exists():
        name, n = f"{base}_{n}", n + 1
    res, work = gs.RESULTS_ROOT / name, gs.WORK_ROOT / name
    res.mkdir(parents=True)
    (work / "s11").mkdir(parents=True)
    (work / "convergence").mkdir()
    return res, work


def draw_samples(n: int, tol_mm: float, seed: int) -> np.ndarray:
    """Row 0 = nominal (no error); rows 1..n = random errors (mm) on L, W, y0."""
    rng = np.random.default_rng(seed)
    err = np.clip(rng.normal(0.0, tol_mm / 3, size=(n, 3)), -tol_mm, tol_mm)
    return np.vstack([np.zeros(3), err])


# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------
def yield_stats(passed: np.ndarray) -> tuple[float, float]:
    """Yield and its standard error, sqrt(p (1 - p) / N)."""
    n = len(passed)
    p = float(np.mean(passed)) if n else float("nan")
    return p, math.sqrt(p * (1 - p) / n) if n else float("nan")


def sensitivity(df: pd.DataFrame) -> dict | None:
    """Least-squares fit  f_r = c0 + cL*dL + cW*dW + cY*dY  ->  MHz per mm."""
    d = df.dropna(subset=["f_r_GHz"])
    if len(d) < 5:
        return None
    X = np.column_stack([np.ones(len(d)), d["dL_mm"], d["dW_mm"], d["dinset_mm"]])
    y = d["f_r_GHz"].to_numpy() * 1e3
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return {"L": coef[1], "W": coef[2], "inset": coef[3]}


def plot_s11(out: Path, curves: dict, f_spec: float, yld: float, n: int,
             suspects: set | None = None):
    suspects = suspects or set()
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ar._style_axes(ax)
    first, first_s = True, True
    for sid, (f, db) in curves.items():
        if sid == 0:
            continue
        if sid in suspects:
            ax.plot(f, db, color=ORANGE, linewidth=1.0, linestyle="--", zorder=2,
                    label="Suspect copies (mesh artifact, excluded)" if first_s else None)
            first_s = False
            continue
        ax.plot(f, db, color=CONTEXT, linewidth=1.0, zorder=2,
                label="Manufactured copies (random errors)" if first else None)
        first = False
    if 0 in curves:
        f, db = curves[0]
        ax.plot(f, db, color=BLUE, linewidth=2.2, zorder=4, label="Nominal design")
    ax.axhline(ar.S11_THRESHOLD_DB, color=INK_2, linestyle="--", linewidth=1, zorder=3,
               label="-10 dB pass threshold")
    ax.axvline(f_spec, color=MUTED, linestyle=":", linewidth=1, zorder=3,
               label=f"Spec frequency {f_spec:.4f} GHz")
    ax.set_xlabel("Frequency (GHz)", color=INK_2)
    ax.set_ylabel("S11 (dB)", color=INK_2)
    ax.set_title(f"Tolerance study - yield {100 * yld:.0f} % ({n} copies)",
                 color=INK, loc="left", fontsize=12)
    ymin = min(np.min(db) for _, db in curves.values())
    ax.set_ylim(min(ymin - 3, -15), 1)
    leg = ax.legend(loc="lower left", fontsize=8)
    leg.get_frame().set_edgecolor(GRID)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def plot_distribution(out: Path, df: pd.DataFrame, sens: dict | None, tol: float, yld: float):
    copies = df[df["sample"] > 0]
    if "suspect" in df:
        copies = copies[~copies["suspect"].astype(bool)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.4), dpi=150)
    fig.patch.set_facecolor(SURFACE)

    ar._style_axes(a1)
    vals = copies["s11_at_spec_dB"].dropna()
    if len(vals):
        bins = np.linspace(min(vals.min(), -30), max(vals.max(), 0), 16)
        a1.hist(vals[vals <= ar.S11_THRESHOLD_DB], bins=bins, color=BLUE,
                edgecolor=SURFACE, linewidth=2, label="Pass")
        a1.hist(vals[vals > ar.S11_THRESHOLD_DB], bins=bins, color=ORANGE,
                edgecolor=SURFACE, linewidth=2, label="Fail")
    a1.axvline(ar.S11_THRESHOLD_DB, color=INK_2, linestyle="--", linewidth=1)
    a1.set_xlabel("S11 at spec frequency (dB)", color=INK_2)
    a1.set_ylabel("Number of copies", color=INK_2)
    a1.yaxis.set_major_locator(MaxNLocator(integer=True))
    a1.set_title(f"Yield {100 * yld:.0f} %", color=INK, loc="left", fontsize=11)
    leg = a1.legend(fontsize=8)
    leg.get_frame().set_edgecolor(GRID)

    ar._style_axes(a2)
    if sens:
        names = ["Length L", "Width W", "Inset y0"]
        shift = [sens["L"] * tol, sens["W"] * tol, sens["inset"] * tol]
        bars = a2.barh(names, shift, color=BLUE, height=0.5)
        a2.axvline(0, color=INK_2, linewidth=1)
        for b, v in zip(bars, shift):
            a2.annotate(f"{v:+.1f} MHz", (v, b.get_y() + b.get_height() / 2),
                        xytext=(6 if v >= 0 else -6, 0), textcoords="offset points",
                        ha="left" if v >= 0 else "right", va="center", fontsize=9, color=INK)
        lim = max(abs(x) for x in shift) * 1.6 or 1
        a2.set_xlim(-lim, lim)
        a2.invert_yaxis()
    else:
        a2.text(0.5, 0.5, "Need at least 5 copies\nfor a sensitivity fit",
                ha="center", va="center", color=INK_2, transform=a2.transAxes)
    a2.set_xlabel(f"Resonance shift for a +{tol:g} mm error (MHz)", color=INK_2)
    a2.set_title("Which dimension matters most", color=INK, loc="left", fontsize=11)

    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Monte Carlo manufacturing-tolerance study of a sweep run's winning design.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("run_dir", nargs="?", help="Sweep run folder (default: newest)")
    p.add_argument("--reanalyze", metavar="TOLERANCE_DIR",
                   help="Rebuild the CSV, plots and summary of a finished study (no HFSS)")
    p.add_argument("--resolve-suspects", metavar="TOLERANCE_DIR",
                   help="Re-solve a finished study's suspect copies, then re-analyze")
    p.add_argument("--samples", type=int, default=20, help="Number of manufactured copies")
    p.add_argument("--tol", type=float, default=0.05,
                   help="Manufacturing tolerance +/- (mm) on L, W and inset (= 3 sigma)")
    p.add_argument("--seed", type=int, default=1, help="Random seed (same seed = same copies)")
    p.add_argument("--spec-freq", type=float,
                   help="Frequency (GHz) where S11 <= -10 dB is required "
                        "(default: f_r of the nominal copy in this study)")
    p.add_argument("--span", type=float, default=0.04,
                   help="Sweep half-width around the nominal f_r, as a fraction")
    p.add_argument("--points", type=int, default=401)
    # Same as the sweep: a stricter mesh exceeds the AEDT Student mesh-size limit.
    p.add_argument("--max-passes", type=int, default=15)
    p.add_argument("--delta-s", type=float, default=0.02)
    p.add_argument("--cores", type=int, default=4)
    p.add_argument("--gui", action="store_true")
    p.add_argument("--no-student", dest="student", action="store_false")
    p.add_argument("--er", type=float, default=15.0, help="Used only if the run has no run.json")
    p.add_argument("--tand", type=float, default=2e-4, help="Used only if the run has no run.json")
    p.add_argument("--h", type=float, default=0.635, help="Used only if the run has no run.json")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.reanalyze:
        reanalyze(Path(a.reanalyze), a.tol, a.spec_freq)
        return
    if a.resolve_suspects:
        resolve_suspects(Path(a.resolve_suspects))
        return
    run_dir = Path(a.run_dir) if a.run_dir else latest_sweep_run()
    if run_dir is None or not (run_dir / "sweep_summary.csv").exists():
        sys.exit("No sweep run found. Run generate_and_simulate.py first, or pass a run folder.")
    nom = load_nominal(run_dir)
    er, tand, h = nom.get("er", a.er), nom.get("tand", a.tand), nom.get("h", a.h)
    f_spec = a.spec_freq  # None -> set from the nominal copy once it is solved

    res_dir, work_dir = make_run_dirs(nom["target_GHz"])
    gs.setup_logging(res_dir / "simulation.log")
    t_run = time.perf_counter()
    log.info("==== Tolerance study: %s ====", res_dir.name)
    log.info("Source run %s, design #%d: L=%.4f W=%.4f inset=%.4f mm, f_r=%.4f GHz, S11min=%.2f dB",
             run_dir.name, nom["design_id"], nom["L_mm"], nom["W_mm"], nom["inset_mm"],
             nom["f_r_GHz"], nom["s11_min_dB"])
    log.info("Substrate YIG er=%.2f tand=%.1e h=%.3f mm", er, tand, h)
    log.info("Errors on L, W, inset: normal, sigma=%.4f mm, clipped to +/-%.3f mm, seed %d",
             a.tol / 3, a.tol, a.seed)
    log.info("Pass rule: S11(f_spec) <= -10 dB, f_spec = %s | %d copies + 1 nominal",
             f"{f_spec:.4f} GHz" if f_spec else "f_r of the nominal copy", a.samples)
    log.info("Solver: sweep %.4f-%.4f GHz (%d pts), max %d passes (min %d), target dS %.3f",
             nom["f_r_GHz"] * (1 - a.span), nom["f_r_GHz"] * (1 + a.span), a.points,
             a.max_passes, gs.MIN_PASSES, a.delta_s)

    model_args = Namespace(freq=nom["f_r_GHz"], size_freq=nom["target_GHz"], span=a.span,
                           er=er, tand=tand, h=h, points=a.points, max_passes=a.max_passes,
                           delta_s=a.delta_s, cores=a.cores, gui=a.gui, student=a.student)
    base = {"L": nom["L_mm"] * 1e-3, "W": nom["W_mm"] * 1e-3, "y0": nom["inset_mm"] * 1e-3,
            "wf": nom["feed_w_mm"] * 1e-3, "gap": nom["feed_w_mm"] * 1e-3 / 2}

    errors = draw_samples(a.samples, a.tol, a.seed)
    rows, curves = [], {}
    gs.ensure_aedt_env()
    model = None
    try:
        model = gs.PatchModel(work_dir / "tolerance.aedt", model_args, base)
        for sid, (dL, dW, dY) in enumerate(errors):
            L, W, Y = nom["L_mm"] + dL, nom["W_mm"] + dW, nom["inset_mm"] + dY
            tag = "nominal" if sid == 0 else f"copy {sid:02d}/{a.samples}"
            log.info("%s: dL=%+.4f dW=%+.4f dinset=%+.4f mm", tag, dL, dW, dY)
            row = {"sample": sid, "dL_mm": dL, "dW_mm": dW, "dinset_mm": dY,
                   "L_mm": L, "W_mm": W, "inset_mm": Y}
            try:
                model.set_geometry(L, W, Y)
                ok, runtime = model.solve("Setup1")
                row["runtime_s"] = round(runtime, 1)
                if not ok:
                    log.error("    solve FAILED after %.1f s. %s", runtime, gs.FAIL_HINT)
                    continue
                row.update(model.convergence("Setup1", work_dir / "convergence" / f"s{sid:02d}.conv"))
                csv = work_dir / "s11" / f"s{sid:02d}.csv"
                if not model.export_s11(csv):
                    log.error("    no S11 data exported")
                    continue
                f, db = ar.read_s11(csv)
                curves[sid] = (f, db)
                m = ar.s11_metrics(f, db)
                if f_spec is None:
                    if sid != 0:
                        raise RuntimeError("nominal copy failed, so f_spec is unknown; "
                                           "pass --spec-freq")
                    f_spec = m["f_r_GHz"]
                    log.info("    f_spec set to the nominal f_r = %.4f GHz", f_spec)
                s_spec = float(np.interp(f_spec, f, db))
                row.update(f_r_GHz=m["f_r_GHz"], s11_min_dB=round(m["s11_min_dB"], 2),
                           bw_MHz=round(m["bw_MHz"], 2), s11_at_spec_dB=round(s_spec, 2),
                           passed=s_spec <= ar.S11_THRESHOLD_DB)
                log.info("    %.1f s | passes %s | %s | f_r=%.4f GHz  S11(spec)=%.2f dB  %s",
                         runtime, row.get("passes"),
                         "CONVERGED" if row.get("converged") else "NOT CONVERGED",
                         m["f_r_GHz"], s_spec, "PASS" if row["passed"] else "FAIL")
            except Exception as e:  # noqa: BLE001 - keep going with other copies
                log.exception("    sample %d raised: %s", sid, e)
            finally:
                rows.append(row)
    finally:
        if model is not None:
            try:
                model.save_and_close()
            except Exception:  # noqa: BLE001
                pass

    df = pd.DataFrame(rows)
    if "f_r_GHz" in df and (df["sample"] == 0).any():
        f_nom = df.loc[df["sample"] == 0, "f_r_GHz"].iloc[0]
        df["f_r_shift_MHz"] = ((df["f_r_GHz"] - f_nom) * 1e3).round(2)
    meta = {"f_spec_GHz": f_spec, "tol_mm": a.tol, "sweep_f_r_GHz": nom["f_r_GHz"],
            "source_run": run_dir.name, "model_args": vars(model_args), "base": base}
    (work_dir / "tolerance.json").write_text(json.dumps(meta, indent=2))
    summarize(res_dir, df, curves, meta)
    log.info("Total wall time %.1f s", time.perf_counter() - t_run)
    log.info("Results: %s", res_dir)


def flag_suspects(df: pd.DataFrame) -> pd.Series:
    """Copies whose f_r shift is far outside the rest of the copies.

    Uses a robust spread (median absolute deviation) so the outliers themselves
    do not widen the limit: suspect if |shift - median| > max(6 sigma, 5 MHz).
    These are usually solves where HFSS stopped early on a mesh that put the
    resonance in the wrong place (it checks convergence at one frequency only).
    """
    shift = df["f_r_shift_MHz"]
    copies = shift[df["sample"] > 0].dropna()
    if len(copies) < 5:
        return pd.Series(False, index=df.index)
    med = copies.median()
    sigma = 1.4826 * (copies - med).abs().median()
    limit = max(6 * sigma, 5.0)
    return (df["sample"] > 0) & ((shift - med).abs() > limit)


def summarize(res_dir: Path, df: pd.DataFrame, curves: dict, meta: dict):
    """Flag suspects, compute yield and sensitivity, write the CSV, plots and log summary."""
    if "passed" not in df or df["passed"].isna().all():
        df.to_csv(res_dir / "tolerance_samples.csv", index=False, float_format="%.5g")
        log.error("No copies solved - nothing to analyze.")
        return
    df["suspect"] = flag_suspects(df) if "f_r_shift_MHz" in df else False
    df.to_csv(res_dir / "tolerance_samples.csv", index=False, float_format="%.5g")

    copies = df[(df["sample"] > 0) & df["passed"].notna()]
    clean = copies[~copies["suspect"]]
    yld_all, se_all = yield_stats(copies["passed"].astype(bool).to_numpy())
    yld, se = yield_stats(clean["passed"].astype(bool).to_numpy())
    sens = sensitivity(df[~df["suspect"]])
    suspects = copies[copies["suspect"]]
    f_spec, tol = meta["f_spec_GHz"], meta["tol_mm"]

    plot_s11(res_dir / "s11_tolerance.png", curves, f_spec, yld, len(clean),
             set(int(x) for x in suspects["sample"]))
    plot_distribution(res_dir / "tolerance_distribution.png", df, sens, tol, yld)

    log.info("---- Results ----")
    nominal = df[df["sample"] == 0]
    if len(nominal) and pd.notna(nominal["f_r_GHz"].iloc[0]):
        log.info("Nominal re-solve f_r=%.4f GHz vs %.4f GHz in the sweep (difference = mesh noise)",
                 nominal["f_r_GHz"].iloc[0], meta["sweep_f_r_GHz"])
    for _, r in suspects.iterrows():
        log.warning("Suspect copy %d: f_r shift %.1f MHz (passes %s, converged %s) - "
                    "likely a mesh artifact, excluded from the main yield",
                    r["sample"], r["f_r_shift_MHz"], r.get("passes"), r.get("converged"))
    log.info("Yield (suspects excluded): %d / %d = %.0f %% (standard error +/- %.0f %%)",
             clean["passed"].astype(bool).sum(), len(clean), 100 * yld, 100 * se)
    log.info("Yield (all copies):        %d / %d = %.0f %% (standard error +/- %.0f %%)",
             copies["passed"].astype(bool).sum(), len(copies), 100 * yld_all, 100 * se_all)
    if len(clean) > 1:
        log.info("f_r spread (suspects excluded): std %.2f MHz, range %.2f to %.2f MHz",
                 clean["f_r_shift_MHz"].std(), clean["f_r_shift_MHz"].min(),
                 clean["f_r_shift_MHz"].max())
    if sens:
        log.info("Sensitivity of f_r (suspects excluded): L %.1f, W %.1f, inset %.1f MHz per mm",
                 sens["L"], sens["W"], sens["inset"])
    n_conv = int(copies["converged"].fillna(False).astype(bool).sum()) if "converged" in copies else 0
    log.info("Converged: %d / %d copies | solve time %.1f s total, %.1f s per copy",
             n_conv, len(copies), df["runtime_s"].sum(), df["runtime_s"].mean())


def resolve_suspects(res_dir: Path):
    """Re-solve the copies flagged as suspect, with the study's own settings.

    Uses the current MIN_PASSES, so copies that stopped early on a bad mesh get
    refined further. Rows and S11 files are replaced in place; the log says so.
    """
    work_dir = gs.WORK_ROOT / res_dir.name
    meta = json.loads((work_dir / "tolerance.json").read_text())
    if "model_args" not in meta:
        sys.exit("This study has no saved model settings (tolerance.json); re-run it instead.")
    df = pd.read_csv(res_dir / "tolerance_samples.csv")
    if "suspect" not in df or not df["suspect"].astype(bool).any():
        print("No suspect copies to re-solve.")
        return
    gs.setup_logging(res_dir / "simulation.log")
    ids = [int(x) for x in df.loc[df["suspect"].astype(bool), "sample"]]
    log.info("==== Re-solving suspect copies %s with min %d passes ====", ids, gs.MIN_PASSES)
    gs.ensure_aedt_env()
    model = gs.PatchModel(work_dir / "resolve.aedt", Namespace(**meta["model_args"]), meta["base"])
    try:
        for sid in ids:
            i = df.index[df["sample"] == sid][0]
            model.set_geometry(df.at[i, "L_mm"], df.at[i, "W_mm"], df.at[i, "inset_mm"])
            ok, runtime = model.solve("Setup1")
            if not ok:
                log.error("    copy %d: solve FAILED. %s", sid, gs.FAIL_HINT)
                continue
            conv = model.convergence("Setup1", work_dir / "convergence" / f"s{sid:02d}.conv")
            csv = work_dir / "s11" / f"s{sid:02d}.csv"
            model.export_s11(csv)
            f, db = ar.read_s11(csv)
            m = ar.s11_metrics(f, db)
            old = df.at[i, "f_r_GHz"]
            for k, v in {"runtime_s": round(runtime, 1), "passes": conv["passes"],
                         "final_delta_s": conv["final_delta_s"], "converged": conv["converged"],
                         "f_r_GHz": m["f_r_GHz"], "s11_min_dB": round(m["s11_min_dB"], 2),
                         "bw_MHz": round(m["bw_MHz"], 2)}.items():
                df.at[i, k] = v
            log.info("    copy %d: f_r %.4f -> %.4f GHz | passes %s | %s", sid, old, m["f_r_GHz"],
                     conv["passes"], "CONVERGED" if conv["converged"] else "NOT CONVERGED")
    finally:
        model.save_and_close()
    f_nom = df.loc[df["sample"] == 0, "f_r_GHz"].iloc[0]
    df["f_r_shift_MHz"] = ((df["f_r_GHz"] - f_nom) * 1e3).round(2)
    df.drop(columns=["suspect"]).to_csv(res_dir / "tolerance_samples.csv", index=False,
                                         float_format="%.5g")
    reanalyze(res_dir, meta["tol_mm"], None)


def reanalyze(res_dir: Path, tol: float, spec_freq):
    """Rebuild the CSV, plots and log summary from a finished study's saved data."""
    work_dir = gs.WORK_ROOT / res_dir.name
    gs.setup_logging(res_dir / "simulation.log")
    df = pd.read_csv(res_dir / "tolerance_samples.csv")
    df = df.drop(columns=[c for c in ("suspect",) if c in df])
    meta_path = work_dir / "tolerance.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {
        "f_spec_GHz": None, "tol_mm": tol, "sweep_f_r_GHz": float("nan")}
    if spec_freq:
        meta["f_spec_GHz"] = spec_freq
    if meta["f_spec_GHz"] is None:
        meta["f_spec_GHz"] = float(df.loc[df["sample"] == 0, "f_r_GHz"].iloc[0])
    f_spec = meta["f_spec_GHz"]
    curves = {}
    for sid in df["sample"]:
        csv = work_dir / "s11" / f"s{int(sid):02d}.csv"
        if csv.exists():
            f, db = ar.read_s11(csv)
            curves[int(sid)] = (f, db)
            s11 = float(np.interp(f_spec, f, db))  # pass/fail at the (possibly new) spec
            df.loc[df["sample"] == sid, "s11_at_spec_dB"] = round(s11, 2)
            df.loc[df["sample"] == sid, "passed"] = s11 <= ar.S11_THRESHOLD_DB
    log.info("==== Re-analysis of %s (f_spec %.4f GHz, tol %.3f mm) ====",
             res_dir.name, f_spec, meta["tol_mm"])
    summarize(res_dir, df, curves, meta)


if __name__ == "__main__":
    main()
