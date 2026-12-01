"""
generate_and_simulate.py
========================

Builds a copper inset-fed microstrip patch antenna on a YIG substrate in
Ansys HFSS through PyAEDT, sweeps the patch geometry around an analytic
starting design, and picks the design that best resonates at the target
frequency.

Pipeline
--------
1. Textbook first guess (transmission-line model, Balanis ch. 14):
   patch width W, length L, 50-ohm feed width, and inset depth y0.
2. Build ONE parametric HFSS model (design variables L, W, y0, ...):
   YIG substrate, copper ground + patch (finite-conductivity sheets),
   inset microstrip feed, lumped port, air box with radiation boundary.
3. For every point of the sweep grid (length x inset factors): set the
   variables, run the adaptive solve + frequency sweep, save S11 (dB) as a
   CSV and the adaptive-mesh convergence, log runtime.
4. Rank the designs (analyze_results.select_winner), re-solve the winner at its
   resonant frequency and export the E-/H-plane gain cuts.
5. Copy the winning .aedt into the results folder and call analyze_results
   to write the summary CSV and plots.

Outputs
-------
results/<Frequency>_<Date>/   deliverables only (see README)
work/<Frequency>_<Date>/      raw exports + the full HFSS project (git-ignored)

Example
-------
    python generate_and_simulate.py --freq 5.8
    python generate_and_simulate.py --freq 10 --l-factors 0.97,1.0,1.03 --inset-factors 0.8,1.0,1.2
    python generate_and_simulate.py --freq 5.8 --dry-run      # geometry only, no HFSS
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import os
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import analyze_results as ar

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = REPO_ROOT / "results"
WORK_ROOT = REPO_ROOT / "work"

C0 = 299_792_458.0
SPAN = 0.25  # frequency sweep covers f0 * (1 +/- SPAN)
MIN_PASSES = 10  # HFSS checks convergence at one frequency only; on this high-Q patch
                 # it sometimes "converged" after 3-7 passes on a mesh that put f_r
                 # 50-90 MHz too low. Ten passes prevented that in testing.
FAIL_HINT = ("If the AEDT log says the mesh size is greater than the Student limit, "
             "lower --max-passes or raise --delta-s.")

AEDT_VERSION = "2025.2"

log = logging.getLogger("patch")


# ----------------------------------------------------------------------------
# Analytic patch design (transmission-line model)
# ----------------------------------------------------------------------------
def analytic_patch(f0: float, er: float, h: float, z0: float = 50.0) -> dict:
    """Textbook starting dimensions (SI units) for a patch resonating at f0.

    Only a first guess: the HFSS sweep corrects whatever these formulas miss.
    """
    lam0 = C0 / f0

    # 1-4. Patch width, effective permittivity, fringing extension, length.
    W = C0 / (2 * f0) * math.sqrt(2 / (er + 1))
    eeff = (er + 1) / 2 + (er - 1) / 2 * (1 + 12 * h / W) ** -0.5
    dL = 0.412 * h * ((eeff + 0.3) * (W / h + 0.264)) / ((eeff - 0.258) * (W / h + 0.8))
    L = C0 / (2 * f0 * math.sqrt(eeff)) - 2 * dL

    # 5. Edge resistance, simple form for a narrow patch (W < lambda0):
    #    G1 = (W/lambda0)^2 / 90  ->  R_edge = 1/(2 G1) = 45 (lambda0/W)^2
    r_edge = 45 * (lam0 / W) ** 2

    # 6. Inset depth where the input resistance drops to z0.
    y0 = L / math.pi * math.acos(math.sqrt(z0 / r_edge))

    # 7. 50-ohm microstrip width (Hammerstad, narrow-strip form, valid for W/h < 2).
    a = z0 / 60 * math.sqrt((er + 1) / 2) + (er - 1) / (er + 1) * (0.23 + 0.11 / er)
    wf = 8 * math.exp(a) / (math.exp(2 * a) - 2) * h
    if wf / h > 2:
        log.warning("Feed W/h = %.2f > 2: narrow-strip formula is approximate here.", wf / h)

    return {"W": W, "L": L, "eeff": eeff, "dL": dL, "r_edge": r_edge,
            "y0": y0, "wf": wf, "gap": wf / 2}


# ----------------------------------------------------------------------------
# AEDT helpers
# ----------------------------------------------------------------------------
def ensure_aedt_env():
    """Shells opened before AEDT was installed lack ANSYSEMSV_ROOT252 / ANSYSEM_ROOT252.

    Copy them from the machine environment in the registry so PyAEDT can
    find the installation.
    """
    if sys.platform != "win32":
        return
    import winreg

    key_path = r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as k:
            i = 0
            while True:
                try:
                    name, value, _ = winreg.EnumValue(k, i)
                except OSError:
                    break
                if re.match(r"ANSYSEM(SV)?_ROOT\d+", name) and name not in os.environ:
                    os.environ[name] = value
                i += 1
    except OSError:
        pass


def parse_convergence(path: Path, max_passes: int, delta_s_target: float) -> dict:
    """Read an HFSS .conv export -> passes, final delta S, converged flag."""
    info = {"passes": None, "final_delta_s": None, "converged": None}
    if not path or not Path(path).exists():
        return info
    text = Path(path).read_text(errors="replace")
    rows = []
    for line in text.splitlines():
        # Data rows look like:  "  3   |   12345   |   0.01234" or comma/space separated.
        parts = [p for p in re.split(r"[|,\s]+", line.strip()) if p]
        if len(parts) >= 2 and parts[0].isdigit():
            try:
                nums = [float(p) for p in parts]
            except ValueError:
                continue
            rows.append(nums)
    if rows:
        info["passes"] = int(rows[-1][0])
        last = rows[-1]
        info["final_delta_s"] = float(last[-1]) if len(last) >= 3 else None
    m = re.search(r"Converged\s*[:=]?\s*(true|false|yes|no)", text, re.I)
    if m:
        info["converged"] = m.group(1).lower() in ("true", "yes")
    elif info["final_delta_s"] is not None:
        info["converged"] = info["final_delta_s"] <= delta_s_target
    elif info["passes"] is not None:
        info["converged"] = info["passes"] < max_passes
    return info


class PatchModel:
    """Parametric HFSS patch model driven through design variables."""

    def __init__(self, project_path: Path, args, base: dict):
        from ansys.aedt.core import Hfss

        self.args = args
        self.hfss = Hfss(
            project=str(project_path),
            design="PatchAntenna",
            solution_type="Modal",
            version=AEDT_VERSION,
            non_graphical=not args.gui,
            new_desktop=True,
            close_on_exit=True,
            student_version=args.student,
        )
        self.hfss.modeler.model_units = "mm"
        self.base = base
        self._build()

    # -- geometry ----------------------------------------------------------
    def _build(self):
        a, hf = self.args, self.hfss
        b = self.base
        # tolerance_analysis.py re-centres a narrower sweep on f_r but must keep the
        # ground/air-box size of the original sweep, so sizing has its own frequency.
        span = getattr(a, "span", SPAN)
        size_freq = getattr(a, "size_freq", a.freq)
        lam_max = C0 / (size_freq * 1e9 * (1 - SPAN))  # longest wavelength in the main sweep

        hf["h"] = f"{a.h}mm"
        hf["L"] = f"{b['L'] * 1e3:.5f}mm"
        hf["W"] = f"{b['W'] * 1e3:.5f}mm"
        hf["y0"] = f"{max(b['y0'], 1e-5) * 1e3:.5f}mm"
        hf["Wf"] = f"{b['wf'] * 1e3:.5f}mm"
        hf["g"] = f"{b['gap'] * 1e3:.5f}mm"
        hf["m"] = f"{lam_max / 10 * 1e3:.4f}mm"  # ground / substrate margin
        hf["pad"] = f"{lam_max / 4 * 1e3:.4f}mm"  # quarter-wave air padding

        yig = hf.materials.add_material("YIG")
        yig.permittivity = a.er
        yig.dielectric_loss_tangent = a.tand
        yig.permeability = 1.0  # unbiased ferrite treated as non-magnetic dielectric

        md = hf.modeler
        # Feed (port) plane sits at x = 0 so the lumped-port integration line
        # never moves when L/W change. Patch spans x = m .. m+L, centred in y.
        sub = md.create_box(["0mm", "-(W/2+m)", "0mm"], ["L+2*m", "W+2*m", "h"],
                            name="Substrate", material="YIG")
        gnd = md.create_rectangle("XY", ["0mm", "-(W/2+m)", "0mm"], ["L+2*m", "W+2*m"],
                                  name="Ground")
        patch = md.create_rectangle("XY", ["m", "-W/2", "h"], ["L", "W"], name="Patch")
        n1 = md.create_rectangle("XY", ["m", "Wf/2", "h"], ["y0", "g"], name="Notch1")
        n2 = md.create_rectangle("XY", ["m", "-Wf/2-g", "h"], ["y0", "g"], name="Notch2")
        md.subtract(patch, [n1, n2], keep_originals=False)
        feed = md.create_rectangle("XY", ["0mm", "-Wf/2", "h"], ["m+y0", "Wf"], name="Feed")
        md.unite([patch, feed])

        for obj in (gnd, patch):
            obj.color = (255, 128, 0)
        hf.assign_finite_conductivity([gnd.name, patch.name], material="copper",
                                      name="Copper")

        port = md.create_rectangle("YZ", ["0mm", "-Wf/2", "0mm"], ["Wf", "h"], name="PortSheet")
        hf.lumped_port(port.name, reference=[gnd.name],
                       integration_line=[[0, 0, 0], [0, 0, a.h]], impedance=50, name="P1")

        air = md.create_box(["-pad", "-(W/2+m+pad)", "-pad"],
                            ["L+2*m+2*pad", "W+2*m+2*pad", "h+2*pad"],
                            name="AirBox", material="air")
        air.transparency = 0.9
        hf.assign_radiation_boundary_to_objects(air.name, name="Rad")
        self.substrate = sub

        f0 = a.freq
        setup = hf.create_setup("Setup1")
        setup.props["Frequency"] = f"{f0}GHz"
        setup.props["MaximumPasses"] = a.max_passes
        setup.props["MaxDeltaS"] = a.delta_s
        setup.props["MinimumConvergedPasses"] = 2
        setup.props["MinimumPasses"] = MIN_PASSES
        setup.update()
        setup.create_frequency_sweep(
            unit="GHz", name="Sweep",
            start_frequency=round(f0 * (1 - span), 6),
            stop_frequency=round(f0 * (1 + span), 6),
            num_of_freq_points=a.points, sweep_type="Interpolating",
            save_fields=False)

    # -- solving -----------------------------------------------------------
    def set_geometry(self, L_mm: float, W_mm: float, y0_mm: float):
        self.hfss["L"] = f"{L_mm:.5f}mm"
        self.hfss["W"] = f"{W_mm:.5f}mm"
        self.hfss["y0"] = f"{max(y0_mm, 1e-2):.5f}mm"

    def solve(self, setup: str) -> tuple[bool, float]:
        t0 = time.perf_counter()
        ok = self.hfss.analyze_setup(setup, cores=self.args.cores)
        return bool(ok), time.perf_counter() - t0

    def convergence(self, setup: str, out: Path) -> dict:
        try:
            p = self.hfss.export_convergence(setup, output_file=str(out))
        except Exception as e:  # noqa: BLE001
            log.warning("    could not export convergence: %s", e)
            p = None
        return parse_convergence(Path(p) if p else None, self.args.max_passes, self.args.delta_s)

    def export_s11(self, out: Path) -> bool:
        """Save the swept S11 (dB) of the current design as a two-column CSV."""
        sd = self.hfss.post.get_solution_data(expressions="dB(S(1,1))",
                                              setup_sweep_name="Setup1 : Sweep",
                                              primary_sweep_variable="Freq")
        if not sd:
            return False
        freq, s11_db = sd.get_expression_data("dB(S(1,1))")
        freq = np.asarray(freq, float)
        # HFSS reports the sweep in its display unit (usually GHz); convert to GHz.
        for scale in (1.0, 1e-3, 1e-6, 1e-9):
            if 0.5 * self.args.freq < np.median(freq) * scale < 2 * self.args.freq:
                freq = freq * scale
                break
        np.savetxt(out, np.column_stack([freq, s11_db]), delimiter=",",
                   header="freq_GHz,s11_dB", comments="", fmt="%.6f")
        return out.exists()

    def far_field(self, f_ghz: float, conv_out: Path) -> tuple[dict, float, dict]:
        """Solve at f_ghz and return E/H-plane gain cuts (dBi)."""
        a, hf = self.args, self.hfss
        setup = hf.create_setup("FarField")
        setup.props["Frequency"] = f"{f_ghz:.6f}GHz"
        setup.props["MaximumPasses"] = a.max_passes
        setup.props["MaxDeltaS"] = a.delta_s
        setup.props["MinimumConvergedPasses"] = 2
        setup.props["MinimumPasses"] = MIN_PASSES
        setup.update()
        sphere = hf.insert_infinite_sphere(
            phi_start=0, phi_stop=90, phi_step=90,
            theta_start=-180, theta_stop=180, theta_step=1, name="Cuts")
        ok, runtime = self.solve("FarField")
        if not ok:
            raise RuntimeError("Far-field solve failed")
        conv = self.convergence("FarField", conv_out)

        cuts = {}
        for phi in (0, 90):
            sd = hf.post.get_solution_data(
                expressions="dB(GainTotal)",
                setup_sweep_name="FarField : LastAdaptive",
                variations={"Phi": [f"{phi}deg"], "Theta": ["All"], "Freq": ["All"]},
                primary_sweep_variable="Theta",
                report_category="Far Fields",
                context=sphere.name)
            if not sd:
                raise RuntimeError(f"No far-field data for phi={phi}")
            theta, gain = sd.get_expression_data("dB(GainTotal)")
            cuts[phi] = (np.asarray(theta, float), np.asarray(gain, float))
        return cuts, runtime, conv

    def save_and_close(self) -> Path:
        self.hfss.save_project()
        path = Path(self.hfss.project_file)
        self.hfss.release_desktop(close_projects=True, close_desktop=True)
        return path


# ----------------------------------------------------------------------------
# Run bookkeeping
# ----------------------------------------------------------------------------
def make_run_dirs(f_ghz: float) -> tuple[Path, Path]:
    base = f"{f_ghz:.2f}GHz_{datetime.now():%Y-%m-%d}"
    name, n = base, 2
    while (RESULTS_ROOT / name).exists() or (WORK_ROOT / name).exists():
        name, n = f"{base}_{n}", n + 1
    res, work = RESULTS_ROOT / name, WORK_ROOT / name
    res.mkdir(parents=True)
    (work / "s11").mkdir(parents=True)
    (work / "convergence").mkdir()
    return res, work


def setup_logging(log_file: Path | None):
    log.setLevel(logging.INFO)
    log.handlers.clear()
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(sh)
    if log_file:
        fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s %(message)s",
                                          "%Y-%m-%d %H:%M:%S"))
        log.addHandler(fh)
    log.propagate = False


def floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Sweep copper-on-YIG inset-fed patch antennas in HFSS.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--freq", type=float, required=True, help="Target frequency (GHz)")
    g = p.add_argument_group("substrate (YIG)")
    g.add_argument("--er", type=float, default=15.0, help="YIG relative permittivity")
    g.add_argument("--tand", type=float, default=2e-4, help="YIG dielectric loss tangent")
    g.add_argument("--h", type=float, default=0.635, help="Substrate thickness (mm)")
    g = p.add_argument_group("sweep grid (multipliers on the analytic design)")
    g.add_argument("--l-factors", type=floats, default=floats("0.96,0.98,1.0,1.02,1.04"))
    g.add_argument("--inset-factors", type=floats, default=floats("1.0"))
    g = p.add_argument_group("solver")
    g.add_argument("--points", type=int, default=401, help="Frequency points in sweep")
    g.add_argument("--max-passes", type=int, default=15, help="Max adaptive passes")
    g.add_argument("--delta-s", type=float, default=0.02, help="Target max delta S")
    g.add_argument("--cores", type=int, default=4)
    g.add_argument("--gui", action="store_true", help="Show the AEDT window")
    g.add_argument("--no-student", dest="student", action="store_false",
                   help="Use a full (non-student) AEDT license")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the analytic design and sweep grid, then exit")
    return p.parse_args(argv)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(argv=None):
    args = parse_args(argv)
    f0 = args.freq * 1e9
    base = analytic_patch(f0, args.er, args.h * 1e-3)
    grid = list(itertools.product(args.l_factors, args.inset_factors))
    designs = []
    for i, (lf, yf) in enumerate(grid, start=1):
        designs.append({
            "design_id": i,
            "L_factor": lf, "inset_factor": yf,
            "L_mm": base["L"] * lf * 1e3,
            "W_mm": base["W"] * 1e3,
            "inset_mm": base["y0"] * yf * 1e3,
            "feed_w_mm": base["wf"] * 1e3,
        })

    if args.dry_run:
        setup_logging(None)
        log.info("Analytic design @ %.3f GHz on YIG (er=%.2f, h=%.3f mm):", args.freq, args.er, args.h)
        log.info("  L=%.4f mm  W=%.4f mm  eeff=%.3f  R_edge=%.1f ohm  inset=%.4f mm  "
                 "feed W=%.4f mm  notch gap=%.4f mm", base["L"] * 1e3, base["W"] * 1e3,
                 base["eeff"], base["r_edge"], base["y0"] * 1e3, base["wf"] * 1e3, base["gap"] * 1e3)
        for d in designs:
            log.info("  #%02d  L=%.4f  W=%.4f  inset=%.4f mm", d["design_id"], d["L_mm"],
                     d["W_mm"], d["inset_mm"])
        return

    res_dir, work_dir = make_run_dirs(args.freq)
    setup_logging(res_dir / "simulation.log")
    t_run = time.perf_counter()
    log.info("==== HFSS patch-antenna sweep: %s ====", res_dir.name)
    log.info("Target %.4f GHz | YIG er=%.2f tand=%.1e h=%.3f mm | copper patch & ground",
             args.freq, args.er, args.tand, args.h)
    log.info("Analytic start: L=%.4f mm W=%.4f mm inset=%.4f mm feed=%.4f mm (R_edge %.1f ohm)",
             base["L"] * 1e3, base["W"] * 1e3, base["y0"] * 1e3, base["wf"] * 1e3, base["r_edge"])
    log.info("Grid: %d designs (L x%s, inset x%s)", len(designs),
             args.l_factors, args.inset_factors)
    log.info("Solver: adaptive @ %.4f GHz, max %d passes, target dS %.3f, "
             "interpolating sweep %.3f-%.3f GHz (%d pts), %d cores",
             args.freq, args.max_passes, args.delta_s, args.freq * (1 - SPAN),
             args.freq * (1 + SPAN), args.points, args.cores)

    run_meta = {"run_name": res_dir.name, "target_freq_hz": f0, "args": vars(args),
                "analytic": base, "aedt_version": AEDT_VERSION}

    def dump():
        (work_dir / "designs.json").write_text(json.dumps(designs, indent=2))
        (work_dir / "run.json").write_text(json.dumps(run_meta, indent=2, default=str))

    ensure_aedt_env()
    model = None
    try:
        t0 = time.perf_counter()
        model = PatchModel(work_dir / "patch_sweep.aedt", args, base)
        log.info("AEDT started and model built in %.1f s", time.perf_counter() - t0)

        for d in designs:
            tag = f"design_{d['design_id']:02d}"
            log.info("Design %02d/%02d: L=%.4f W=%.4f inset=%.4f mm", d["design_id"],
                     len(designs), d["L_mm"], d["W_mm"], d["inset_mm"])
            model.set_geometry(d["L_mm"], d["W_mm"], d["inset_mm"])
            try:
                ok, runtime = model.solve("Setup1")
                d["runtime_s"] = runtime
                d["solved"] = ok
                if not ok:
                    log.error("    solve FAILED after %.1f s. %s", runtime, FAIL_HINT)
                    continue
                d.update(model.convergence("Setup1", work_dir / "convergence" / f"{tag}.conv"))
                csv = work_dir / "s11" / f"{tag}.csv"
                if model.export_s11(csv):
                    d["s11_csv"] = str(csv.relative_to(work_dir))
                status = ("CONVERGED" if d.get("converged") else
                          f"NOT CONVERGED (stopped at {d.get('passes')} passes)"
                          if d.get("converged") is False else "convergence unknown")
                ds = d.get("final_delta_s")
                log.info("    %.1f s | passes %s | final dS %s | %s", runtime, d.get("passes"),
                         f"{ds:.4f}" if ds is not None else "n/a", status)
                if d.get("s11_csv"):
                    m = ar.s11_metrics(*ar.read_s11(csv))
                    log.info("    f_r=%.4f GHz  S11min=%.2f dB  BW(-10dB)=%.1f MHz",
                             m["f_r_GHz"], m["s11_min_dB"], m["bw_MHz"])
            except Exception as e:  # noqa: BLE001 - keep sweeping other designs
                log.exception("    design %s raised: %s", d["design_id"], e)
            finally:
                dump()

        sweep_time = sum(d.get("runtime_s", 0) for d in designs)
        n_ok = sum(1 for d in designs if d.get("s11_csv"))
        log.info("Sweep done: %d/%d designs solved, total solve time %.1f s (%.1f s/design avg)",
                 n_ok, len(designs), sweep_time, sweep_time / max(n_ok, 1))

        df, _ = ar.build_summary(work_dir, designs, f0)
        if df.empty:
            raise RuntimeError("No design solved successfully - nothing to analyze.")
        win = df[df["selected"]].iloc[0]
        wid = int(win["design_id"])
        run_meta["winner_id"] = wid
        log.info("Winner: design #%d  f_r=%.4f GHz  S11min=%.2f dB", wid, win.f_r_GHz, win.s11_min_dB)

        wd = next(d for d in designs if d["design_id"] == wid)
        model.set_geometry(wd["L_mm"], wd["W_mm"], wd["inset_mm"])
        log.info("Far-field solve of winner at f_r=%.4f GHz ...", win.f_r_GHz)
        try:
            cuts, ff_time, ff_conv = model.far_field(float(win.f_r_GHz),
                                                     work_dir / "convergence" / "farfield.conv")
            theta = cuts[0][0]
            gain_h = np.interp(theta, cuts[90][0], cuts[90][1])
            import pandas as pd
            pd.DataFrame({"theta_deg": theta,
                          "gain_E_plane_phi0_dBi": cuts[0][1],
                          "gain_H_plane_phi90_dBi": gain_h}).to_csv(work_dir / "farfield.csv",
                                                                     index=False)
            run_meta["farfield_freq_hz"] = float(win.f_r_GHz) * 1e9
            ds = ff_conv.get("final_delta_s")
            log.info("    %.1f s | passes %s | final dS %s | %s", ff_time, ff_conv.get("passes"),
                     f"{ds:.4f}" if ds is not None else "n/a",
                     "CONVERGED" if ff_conv.get("converged") else "NOT CONVERGED / unknown")
        except Exception as e:  # noqa: BLE001
            log.exception("    far-field step failed: %s", e)
        dump()

        project_file = model.save_and_close()
        model = None
        shutil.copy2(project_file, res_dir / "winning_design.aedt")
        log.info("Saved winning_design.aedt (variables set to design #%d)", wid)
    finally:
        if model is not None:
            try:
                model.hfss.release_desktop(close_projects=True, close_desktop=True)
            except Exception:  # noqa: BLE001
                pass
        dump()

    ar.analyze(res_dir, work_dir)
    log.info("Total wall time %.1f s", time.perf_counter() - t_run)
    log.info("Results: %s", res_dir)


if __name__ == "__main__":
    main()
