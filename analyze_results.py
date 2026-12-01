"""
analyze_results.py
==================

Interprets the raw HFSS exports written by ``generate_and_simulate.py`` and
produces the deliverables in a run's results folder:

    results/<Frequency>_<Date>/
        sweep_summary.csv        every geometry -> f_r, min S11, -10 dB bandwidth
        s11_return_loss.png      S11 (dB) vs frequency, all designs overlaid
        radiation_pattern.png    E-plane / H-plane gain cut at f_r (winner)
        radiation_pattern.csv    the same gain cuts as numbers + peak gain
        simulation.log           (written by generate_and_simulate.py; this
                                  script appends its ranking summary)
        winning_design.aedt      (copied by generate_and_simulate.py)

The raw data it reads lives in ``work/<run name>/`` (git-ignored):

    run.json                     target frequency, substrate, winner, ...
    designs.json                 per-design geometry, runtime, convergence
    s11/design_XX.csv            S11 (dB) vs frequency of each design
    farfield.csv                 gain cuts of the winning design

It can be run on its own to regenerate plots without re-simulating:

    python analyze_results.py results/5.80GHz_2026-11-20

The metric functions (``read_s11``, ``s11_metrics``, ``select_winner``)
are also imported by ``generate_and_simulate.py`` so both scripts pick the
winner with exactly the same rules.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only, no GUI
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent
WORK_ROOT = REPO_ROOT / "work"

S11_THRESHOLD_DB = -10.0

# Chart styling (validated default palette from the dataviz guide).
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"
BLUE = "#2a78d6"  # series 1 -> winner / E-plane
ORANGE = "#eb6834"  # series 2 -> H-plane
CONTEXT = "#b9b8b0"  # non-winning designs (context, not identity)

log = logging.getLogger("patch")


# ----------------------------------------------------------------------------
# Reading data
# ----------------------------------------------------------------------------
def read_s11(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a design's S11 CSV (columns freq_GHz, s11_dB)."""
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return data[:, 0], data[:, 1]


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def s11_metrics(freq_ghz: np.ndarray, s11_db: np.ndarray) -> dict:
    """Resonant frequency, minimum S11 and -10 dB bandwidth of one S11 curve.

    f_r      = the frequency where S11 is lowest.
    bandwidth = width of the unbroken band around f_r where S11 <= -10 dB
                (0 if the design never reaches -10 dB).
    """
    i = int(np.argmin(s11_db))
    out = {"f_r_GHz": float(freq_ghz[i]), "s11_min_dB": float(s11_db[i]),
           "bw_MHz": 0.0, "f_low_GHz": np.nan, "f_high_GHz": np.nan}
    if s11_db[i] > S11_THRESHOLD_DB:
        return out
    lo = i
    while lo > 0 and s11_db[lo - 1] <= S11_THRESHOLD_DB:
        lo -= 1
    hi = i
    while hi < len(s11_db) - 1 and s11_db[hi + 1] <= S11_THRESHOLD_DB:
        hi += 1
    out["f_low_GHz"], out["f_high_GHz"] = float(freq_ghz[lo]), float(freq_ghz[hi])
    out["bw_MHz"] = (freq_ghz[hi] - freq_ghz[lo]) * 1e3
    return out


def select_winner(df: pd.DataFrame, f_target_hz: float) -> int:
    """Pick the matched design (S11 <= -10 dB) whose f_r is closest to the target.

    If no design is matched, pick the closest f_r overall. Returns the design_id.
    """
    f0 = f_target_hz / 1e9
    matched = df[df["s11_min_dB"] <= S11_THRESHOLD_DB]
    pool = matched if not matched.empty else df
    err = (pool["f_r_GHz"] - f0).abs()
    return int(pool.loc[err.idxmin(), "design_id"])


# ----------------------------------------------------------------------------
# Building the summary from raw exports
# ----------------------------------------------------------------------------
def load_run(work_dir: Path) -> tuple[dict, list[dict]]:
    run = json.loads((work_dir / "run.json").read_text())
    designs = json.loads((work_dir / "designs.json").read_text())
    return run, designs


def build_summary(work_dir: Path, designs: list[dict], f_target_hz: float,
                  winner_id: int | None = None) -> tuple[pd.DataFrame, dict]:
    """Return (summary table, {design_id: (freq_GHz, s11_dB)})."""
    f0 = f_target_hz / 1e9
    rows, curves = [], {}
    for d in designs:
        path = work_dir / d["s11_csv"] if d.get("s11_csv") else None
        if path is None or not path.exists():
            log.warning("Design %s has no S11 data (solve failed?) - skipped.", d["design_id"])
            continue
        f, db = read_s11(path)
        m = s11_metrics(f, db)
        curves[d["design_id"]] = (f, db)
        rows.append({
            "design_id": d["design_id"],
            "patch_length_L_mm": round(d["L_mm"], 4),
            "patch_width_W_mm": round(d["W_mm"], 4),
            "feed_inset_mm": round(d["inset_mm"], 4),
            "feed_width_mm": round(d["feed_w_mm"], 4),
            "f_r_GHz": round(m["f_r_GHz"], 4),
            "f_r_error_pct": round(100 * (m["f_r_GHz"] - f0) / f0, 2),
            "s11_min_dB": round(m["s11_min_dB"], 2),
            "bw_10dB_MHz": round(m["bw_MHz"], 1),
            "f_low_GHz": m["f_low_GHz"],
            "f_high_GHz": m["f_high_GHz"],
            "runtime_s": round(d.get("runtime_s", np.nan), 1),
            "adaptive_passes": d.get("passes"),
            "final_delta_s": d.get("final_delta_s"),
            "converged": d.get("converged"),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df, curves
    if winner_id is None:
        winner_id = select_winner(df, f_target_hz)
    df["selected"] = df["design_id"] == winner_id
    # Rank: winner first, then the rest by distance from the target frequency.
    df["_abs_err"] = df["f_r_error_pct"].abs()
    df = df.sort_values(["selected", "_abs_err"], ascending=[False, True])
    df.insert(0, "rank", range(1, len(df) + 1))
    df = df.drop(columns=["_abs_err"])
    return df, curves


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def _style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_s11(out_png: Path, df: pd.DataFrame, curves: dict, f_target_hz: float):
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    _style_axes(ax)

    winner_id = int(df.loc[df["selected"], "design_id"].iloc[0])
    first_ctx = True
    for did, (f, db) in curves.items():
        if did == winner_id:
            continue
        ax.plot(f, db, color=CONTEXT, linewidth=1.2,
                label="Other swept designs" if first_ctx else None, zorder=2)
        first_ctx = False

    wrow = df[df["selected"]].iloc[0]
    f, db = curves[winner_id]
    ax.plot(f, db, color=BLUE, linewidth=2.2, zorder=4,
            label=(f"Selected design #{winner_id}  (L={wrow.patch_length_L_mm:.3f} mm, "
                   f"W={wrow.patch_width_W_mm:.3f} mm, inset={wrow.feed_inset_mm:.3f} mm)"))
    ax.plot([wrow.f_r_GHz], [wrow.s11_min_dB], "o", color=BLUE, markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=2, zorder=5)
    ax.annotate(f"f_r = {wrow.f_r_GHz:.3f} GHz\n{wrow.s11_min_dB:.1f} dB",
                (wrow.f_r_GHz, wrow.s11_min_dB), xytext=(10, 0),
                textcoords="offset points", va="center", fontsize=9, color=INK)

    ax.axhline(S11_THRESHOLD_DB, color=INK_2, linewidth=1, linestyle="--", zorder=3,
               label="-10 dB match threshold")
    ax.axvline(f_target_hz / 1e9, color=MUTED, linewidth=1, linestyle=":", zorder=3,
               label=f"Target {f_target_hz / 1e9:.3f} GHz")

    ax.set_xlabel("Frequency (GHz)", color=INK_2)
    ax.set_ylabel("S11 (dB)", color=INK_2)
    ax.set_title(f"Return loss - {len(curves)} swept geometries", color=INK,
                 loc="left", fontsize=12)
    ymin = min(np.min(db) for _, db in curves.values())
    ax.set_ylim(min(ymin - 3, -15), 1)
    leg = ax.legend(loc="lower left", fontsize=8, frameon=True)
    leg.get_frame().set_edgecolor(GRID)
    fig.tight_layout()
    fig.savefig(out_png, facecolor=SURFACE)
    plt.close(fig)


def plot_radiation(out_png: Path, out_csv: Path, farfield_csv: Path, f_r_ghz: float):
    ff = pd.read_csv(farfield_csv)
    theta = ff["theta_deg"].to_numpy()
    e = ff["gain_E_plane_phi0_dBi"].to_numpy()
    h = ff["gain_H_plane_phi90_dBi"].to_numpy()

    peak_e, peak_h = np.nanmax(e), np.nanmax(h)
    if peak_e >= peak_h:
        peak, peak_theta, peak_phi = peak_e, theta[np.nanargmax(e)], 0
    else:
        peak, peak_theta, peak_phi = peak_h, theta[np.nanargmax(h)], 90

    with open(out_csv, "w", newline="") as fh:
        fh.write(f"# frequency_GHz={f_r_ghz:.5f}\n")
        fh.write(f"# peak_gain_dBi={peak:.3f}\n")
        fh.write(f"# peak_theta_deg={peak_theta:g}\n")
        fh.write(f"# peak_phi_deg={peak_phi}\n")
        fh.write("# E-plane = phi 0 deg (xz, along patch length L); "
                 "H-plane = phi 90 deg (yz, along width W)\n")
        ff.to_csv(fh, index=False, float_format="%.4f")

    floor = np.floor((peak - 30) / 5) * 5
    top = np.ceil((peak + 1) / 5) * 5
    th = np.deg2rad(theta)

    fig = plt.figure(figsize=(10, 4.8), dpi=150)
    fig.patch.set_facecolor(SURFACE)

    axp = fig.add_subplot(1, 2, 1, projection="polar")
    axp.set_facecolor(SURFACE)
    axp.set_theta_zero_location("N")
    axp.set_theta_direction(-1)
    axp.plot(th, np.clip(e, floor, None), color=BLUE, linewidth=2, label="E-plane (phi = 0 deg)")
    axp.plot(th, np.clip(h, floor, None), color=ORANGE, linewidth=2, label="H-plane (phi = 90 deg)")
    axp.set_rlim(floor, top)
    axp.tick_params(colors=INK_2, labelsize=8)
    axp.grid(color=GRID)
    axp.spines["polar"].set_color(AXIS)
    axp.set_title("Gain (dBi), polar", color=INK, fontsize=11, pad=14)

    axr = fig.add_subplot(1, 2, 2)
    _style_axes(axr)
    axr.plot(theta, e, color=BLUE, linewidth=2, label="E-plane (phi = 0 deg)")
    axr.plot(theta, h, color=ORANGE, linewidth=2, label="H-plane (phi = 90 deg)")
    axr.plot([peak_theta], [peak], "o", color=BLUE if peak_phi == 0 else ORANGE,
             markersize=7, markeredgecolor=SURFACE, markeredgewidth=2)
    axr.annotate(f"Peak {peak:.2f} dBi", (peak_theta, peak), xytext=(8, 6),
                 textcoords="offset points", fontsize=9, color=INK)
    axr.set_xlim(-180, 180)
    axr.set_xticks(range(-180, 181, 45))
    axr.set_ylim(floor, top)
    axr.set_xlabel("Theta (deg)", color=INK_2)
    axr.set_ylabel("Gain (dBi)", color=INK_2)
    leg = axr.legend(loc="lower center", fontsize=8)
    leg.get_frame().set_edgecolor(GRID)

    fig.suptitle(f"Radiation pattern of selected design at f_r = {f_r_ghz:.3f} GHz",
                 color=INK, fontsize=12, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(out_png, facecolor=SURFACE)
    plt.close(fig)
    return peak, peak_theta, peak_phi


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
def analyze(results_dir: Path, work_dir: Path | None = None) -> pd.DataFrame:
    results_dir = Path(results_dir).resolve()
    work_dir = Path(work_dir).resolve() if work_dir else WORK_ROOT / results_dir.name
    if not (work_dir / "run.json").exists():
        raise FileNotFoundError(
            f"No raw data at {work_dir}. Run generate_and_simulate.py first, "
            "or pass --work-dir.")
    run, designs = load_run(work_dir)
    f_target = run["target_freq_hz"]

    df, curves = build_summary(work_dir, designs, f_target, run.get("winner_id"))
    if df.empty:
        raise RuntimeError("No solved designs to analyze.")
    df.to_csv(results_dir / "sweep_summary.csv", index=False)
    plot_s11(results_dir / "s11_return_loss.png", df, curves, f_target)

    w = df[df["selected"]].iloc[0]
    log.info("---- Analysis (analyze_results.py) ----")
    log.info("Ranked %d designs; selected design #%d: L=%.4f mm, W=%.4f mm, inset=%.4f mm",
             len(df), w.design_id, w.patch_length_L_mm, w.patch_width_W_mm, w.feed_inset_mm)
    log.info("  f_r=%.4f GHz (%.2f %% from target), S11min=%.2f dB, BW(-10dB)=%.1f MHz",
             w.f_r_GHz, w.f_r_error_pct, w.s11_min_dB, w.bw_10dB_MHz)
    if w.s11_min_dB > S11_THRESHOLD_DB:
        log.warning("  No design reached -10 dB; widen the sweep or adjust the inset factors.")

    ff_csv = work_dir / "farfield.csv"
    if ff_csv.exists():
        f_ff = run.get("farfield_freq_hz", w.f_r_GHz * 1e9) / 1e9
        peak, pth, pph = plot_radiation(results_dir / "radiation_pattern.png",
                                        results_dir / "radiation_pattern.csv", ff_csv, f_ff)
        log.info("  Peak gain %.2f dBi at theta=%g deg, phi=%d deg (f=%.4f GHz)",
                 peak, pth, pph, f_ff)
    else:
        log.warning("  No far-field export found - radiation pattern not generated.")
    log.info("Wrote sweep_summary.csv, s11_return_loss.png, radiation_pattern.png/.csv")
    return df


def _setup_logging(log_file: Path | None):
    log.setLevel(logging.INFO)
    if not log.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(h)
    if log_file is not None:
        fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s %(message)s",
                                          "%Y-%m-%d %H:%M:%S"))
        log.addHandler(fh)


def main(argv=None):
    p = argparse.ArgumentParser(description="Analyze an HFSS patch-antenna sweep run.")
    p.add_argument("results_dir", nargs="?",
                   help="Run folder, e.g. results/5.80GHz_2026-11-20 (default: newest run)")
    p.add_argument("--work-dir", help="Raw-data folder (default: work/<run name>)")
    args = p.parse_args(argv)

    if args.results_dir:
        results_dir = Path(args.results_dir)
    else:
        runs = sorted((REPO_ROOT / "results").glob("*GHz_*"), key=lambda q: q.stat().st_mtime)
        if not runs:
            p.error("No runs in results/. Run generate_and_simulate.py first.")
        results_dir = runs[-1]
    if not re.search(r"GHz_\d{4}-\d{2}-\d{2}", results_dir.name):
        log.warning("Folder name %s does not look like <Frequency>_<Date>.", results_dir.name)
    _setup_logging(results_dir / "simulation.log")
    analyze(results_dir, args.work_dir)


if __name__ == "__main__":
    main()
