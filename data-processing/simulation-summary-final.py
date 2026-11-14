#!/usr/bin/env python3
"""Final simulation summary: mu against energy in every alpha bin, with the fitted formula, for Peak and Tail PI.

Reads the per-energy fit caches written by process-all-sim.py and refits the formula the way
generate_summary_sim_plots does (same energies, same FORMULA_FORMS), so the curves are the pipeline's.
Page 1 shows the data and the formula in each alpha bin, page 2 lists the fitted parameters, and
pages 3-4 show what each parameter controls (Peak, then Tail).
"""

# %% [code cell 1]
import argparse
import importlib.util
import logging
import re
from pathlib import Path

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

_spec = importlib.util.spec_from_file_location("process_all_sim", Path(__file__).resolve().parent / "process-all-sim.py")
process_all_sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(process_all_sim)

DEFAULT_CACHE_ROOT = Path("~/Documents/IXPE/NewRMFsADP").expanduser()
DEFAULT_PLOT_OUTPUT_DIR = Path("~/MIT Dropbox/Leonardo Drake/IXPE").expanduser()
DEFAULT_SELECTIONS = ["2022_sim-du123", "2024p5_sim-du123", "2027_sim-du123"]

# ---------- Style: reference palette, light surface ---------- #
INK, INK_2 = "#0b0b0b", "#52514e"
SURFACE, GRID, AXIS = "#fcfcfb", "#e1e0d9", "#c3c2b7"
# Peak keeps the pipeline's pink; Tail's blue is a step darker than cornflowerblue so it clears 3:1 on the surface
COMPONENTS = {
    "peak": dict(name="Peak PI", color="#ff1493", marker="o"),
    "low": dict(name="Tail PI", color="#2a78d6", marker="s"),
}

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcdefaults()  # process-all-sim changes rcParams on import
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 9,
    "axes.titlesize": 9, "legend.frameon": False,
})


# %% [code cell 2]
# ---------- Cache loading and the pipeline's fit ---------- #
def load_component(cache_dir, component):
    """Stack the cached per-energy fits for one PI selection into (energy, alpha) arrays."""
    rows, stale = [], 0
    for path in sorted(Path(cache_dir).glob(f"sim-*-{component}.npz")):
        match = re.match(r"sim-(\d{5})-", path.name)
        if not match:
            continue
        with np.load(path, allow_pickle=True) as data:
            rows.append((int(match.group(1)) / 1000.0, float(data["mu_noweight"]),
                         np.asarray(data["alpha_bins"], dtype=float),
                         np.asarray(data["mu_bins"], dtype=float), np.asarray(data["mu_bins_err"], dtype=float)))
            settings = data["cache_settings"].item() if "cache_settings" in data.files else None
            stale += not process_all_sim.cache_settings_match({"cache_settings": settings})
    if not rows:
        raise FileNotFoundError(f"No '{component}' caches found in {cache_dir}")
    if stale:
        print(f"Warning: {stale} of {len(rows)} '{component}' caches in {cache_dir} were written with other "
              "settings than the current process-all-sim.py (e.g. the old PHA gain); rerun it to refresh them.")
    rows.sort(key=lambda row: row[0])
    return (np.array([row[0] for row in rows]), np.array([row[1] for row in rows]), rows[0][2],
            np.vstack([row[3] for row in rows]), np.vstack([row[4] for row in rows]))


def load_fit_grids(cache_dir):
    """Peak and Tail grids on the energies the pipeline fits: inside MU_FIT_RANGE, with both selections valid."""
    loaded = {key: load_component(cache_dir, key) for key in COMPONENTS}
    energies = loaded["peak"][0]
    if not np.array_equal(energies, loaded["low"][0]):
        raise ValueError(f"Peak and Tail caches in {cache_dir} cover different energies")
    e_lo, e_hi = process_all_sim.MU_FIT_RANGE
    keep = (energies >= e_lo) & (energies <= e_hi) & np.isfinite(loaded["peak"][1]) & np.isfinite(loaded["low"][1])
    grids = {key: (mu[keep], mu_err[keep]) for key, (_, _, _, mu, mu_err) in loaded.items()}
    return energies[keep], loaded["peak"][2], grids


def valid(mu, mu_err):
    """Cells with a usable mu measurement (the alpha bin had enough events)."""
    return np.isfinite(mu) & np.isfinite(mu_err) & (mu_err > 0)


def fit_formulas(energies, alpha, grids):
    """The pipeline's one-formula fit for each PI selection."""
    return {key: process_all_sim.fit_alpha_formula(energies, alpha, mu, mu_err, process_all_sim.FORMULA_FORMS[key])
            for key, (mu, mu_err) in grids.items()}


def fit_summary(key, fit, grids):
    """'Peak PI: 12 parameters, chi2/dof = 1.33 over 544 cells'."""
    n_cells = int(valid(*grids[key]).sum())
    n_fixed = len(fit["form"].get("fixed", {}))
    fixed = f" (+{n_fixed} fixed)" if n_fixed else ""
    return (f"{COMPONENTS[key]['name']}: {fit['n_params']} parameters{fixed}, χ²/dof = {fit['chi2_dof']:.2f} "
            f"over {n_cells} cells")


# %% [code cell 3]
# ---------- Page 1: data and formula in every alpha bin ---------- #
def page_curves(label, energies, alpha, grids, fits):
    """mu against energy in every alpha bin: data points and the formula, Peak and Tail PI together."""
    d_alpha = 1.0 / len(alpha)
    e_fine = np.linspace(energies.min(), energies.max(), 400)
    fig, axes = plt.subplots(5, 2, figsize=(8.5, 11), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.855, bottom=0.09, hspace=0.28, wspace=0.08)

    for i, ax in enumerate(axes.T.flat):
        for key, style in COMPONENTS.items():
            mu, mu_err = grids[key]
            ok = valid(mu[:, i], mu_err[:, i])
            if not ok.any():
                continue
            ax.errorbar(energies[ok], mu[ok, i], yerr=mu_err[ok, i], fmt=style["marker"], ms=2.6, color=style["color"],
                        ecolor=style["color"], elinewidth=0.6, capsize=0, mec=SURFACE, mew=0.3, zorder=3)
            # formula: full strength where this bin has data, faint where it extrapolates
            curve = process_all_sim.alpha_formula_mu(fits[key]["x"], e_fine, alpha[i], fits[key]["form"])
            inside = (e_fine >= energies[ok].min()) & (e_fine <= energies[ok].max())
            ax.plot(e_fine, curve, color=style["color"], lw=1.0, alpha=0.3, zorder=2)
            ax.plot(e_fine[inside], curve[inside], color=style["color"], lw=1.6, zorder=4)
        ax.set_title(f"{alpha[i] - d_alpha / 2:.1f} ≤ α < {alpha[i] + d_alpha / 2:.1f}", loc="left", color=INK_2)
        ax.set_xlim(energies.min() - 0.1, energies.max() + 0.1)
        ax.set_ylim(-0.05, 1.0)
        ax.set_xticks(np.arange(2, 9))
        ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    for ax in axes[-1]:
        ax.set_xlabel("Energy (keV)")
    for ax in axes[:, 0]:
        ax.set_ylabel("μ")

    fig.text(0.08, 0.965, f"{label}: modulation factor against energy in each α bin, with the fitted formula",
             fontsize=12.5, weight="bold")
    fig.text(0.08, 0.943, "μ(E, α) = T(E)·[ m(α) + s(α)·(E − 6 keV) + b(α)·B(E) ], fitted to every (E, α) cell at once "
             f"over {energies.min():g}–{energies.max():g} keV", fontsize=9, color=INK_2)
    fig.text(0.08, 0.926, "      ".join(fit_summary(key, fits[key], grids) for key in COMPONENTS), fontsize=9, color=INK_2)
    handles = []
    for style in COMPONENTS.values():
        handles += [Line2D([], [], color=style["color"], marker=style["marker"], ls="none", ms=4.5, mec=SURFACE, mew=0.3,
                           label=f"{style['name']} data"),
                    Line2D([], [], color=style["color"], lw=1.6, label=f"{style['name']} formula")]
    faint = tuple(Line2D([], [], color=style["color"], lw=1.0, alpha=0.3) for style in COMPONENTS.values())
    labels = [handle.get_label() for handle in handles] + ["formula where the bin has no data"]
    fig.legend(handles=handles + [faint], labels=labels, loc="upper left", bbox_to_anchor=(0.07, 0.918), ncol=5,
               fontsize=8.5, handlelength=1.8, columnspacing=1.4, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})
    fig.text(0.08, 0.034, "Points: μ from the unbinned likelihood fit in each (E, α) bin with at least 100 events; "
             "error bars are 1σ. α is the bin centre in the fit.", fontsize=8, color=INK_2)
    fig.text(0.08, 0.019, "Faint curves extrapolate into bins with too few events to measure μ; "
             "the Tail PI formula is unconstrained there and can leave the plot.", fontsize=8, color=INK_2)
    return fig


# %% [code cell 4]
# ---------- Page 2: the fitted parameters ---------- #
def alpha_power(k):
    """The alpha factor of a polynomial term: '', 'α', 'α²', ..."""
    return {0: "", 1: "α", 2: "α²", 3: "α³"}.get(k, f"α^{k}")


def where_in_alpha(k):
    """Where the α^k term of a height acts, in words."""
    return "same at every α" if k == 0 else "more at high α" if k == 1 else "mostly at high α"


def alpha_polynomial(name, degree):
    """'b(α) = b0 + b1·α + b2·α²'."""
    return f"{name}(α) = " + " + ".join([f"{name}0"] + [f"{name}{k}·{alpha_power(k)}" for k in range(1, degree + 1)])


def parameter_specs(form):
    """Every formula parameter, in the order fit_alpha_formula stores them.

    Each has a name, unit, meaning (for the table), the row of the effects page it sits in, the piece of the
    formula it changes (the curve that page draws), and a few words on what it does.
    """
    moving, s_degree = form["moving_pk"], form["s_degree"]
    specs = [
        dict(name="E_on", unit="keV", row="T", piece="T", meaning="turn-on energy (keV)",
             effect="slides the turn-on in energy"),
        dict(name="w_on", unit="keV", row="T", piece="T", meaning="turn-on width (keV)",
             effect="how gradual the turn-on is"),
        dict(name="E_pk", unit="keV", row="B", piece="B", meaning="bump energy (keV)" + (" at α = 0.5" if moving else ""),
             effect="slides the bump in energy"),
        dict(name="σ", unit="", row="B", piece="B", meaning="bump width (in ln E)", effect="how wide the bump is"),
    ]
    if moving:
        specs.append(dict(name="dE_pk", unit="keV", row="B", piece="E_pk", meaning="bump-energy shift per unit α (keV)",
                          effect="how far the bump slides per unit α"))
    specs += [dict(name=f"m{k}", unit="", row="m", piece="m",
                   meaning=f"plateau {alpha_polynomial('m', 1)}" if k == 0 else "",
                   effect=f"raises the plateau, {where_in_alpha(k)}")
              for k in range(2)]
    s_meaning = f"slope {alpha_polynomial('s', s_degree)} (per keV)" if s_degree else "slope s (per keV), the same for every α"
    specs += [dict(name=f"s{k}", unit="per keV", row="s", piece="s", meaning=s_meaning if k == 0 else "",
                   effect=f"tilts the plateau, {where_in_alpha(k)}")
              for k in range(s_degree + 1)]
    specs += [dict(name=f"b{k}", unit="", row="b", piece="b",
                   meaning=f"bump height {alpha_polynomial('b', 2)}" if k == 0 else "",
                   effect=f"raises the bump, {where_in_alpha(k)}")
              for k in range(3)]
    return specs


def value_with_error(value, error):
    """'value ± error', rounded to two significant figures of the error."""
    if not np.isfinite(error) or error <= 0:
        text = f"{value:.4g}"
    else:
        digits = max(0, 1 - int(np.floor(np.log10(error))))
        text = f"{value:.{digits}f} ± {error:.{digits}f}"
    return text.replace("-", "−")


TABLE_COLUMNS = ["parameter", "meaning", "value ± 1σ"]
TABLE_WIDTHS = [0.14, 0.58, 0.28]


def draw_table(ax, rows):
    """One parameter table in the reference style."""
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=TABLE_COLUMNS, colWidths=TABLE_WIDTHS,
                     loc="upper left", cellLoc="left", colLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.55)
    for (row, col), cell in table.get_celld().items():
        cell.PAD = 0.014 / TABLE_WIDTHS[col]  # padding is a fraction of the cell width; keep it the same in every column
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.6)
        cell.set_facecolor(SURFACE)
        if row == 0:
            cell.set_text_props(weight="bold", color=INK)


def page_parameters(label, grids, fits):
    """Every fitted parameter with its 1-sigma error, one table per PI selection."""
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.08, 0.965, f"{label}: fitted formula parameters", fontsize=12.5, weight="bold")
    fig.text(0.08, 0.943, "μ(E, α) = T(E)·[ m(α) + s(α)·(E − 6 keV) + b(α)·B(E) ],   "
             "T(E) = 1 / (1 + exp(−(E − E_on) / w_on)),   B(E) = exp(−½·[ln(E / E_pk) / σ]²)", fontsize=9, color=INK_2)
    for key, top, height in [("peak", 0.90, 0.33), ("low", 0.54, 0.31)]:
        fit = fits[key]
        errors = np.sqrt(np.diag(fit["cov"]))
        free = fit.get("free", np.ones(len(fit["x"]), dtype=bool))
        rows = [[spec["name"], spec["meaning"], value_with_error(v, e) if f else f"{v:g} (fixed)".replace("-", "−")]
                for spec, v, e, f in zip(parameter_specs(fit["form"]), fit["x"], errors, free)]
        fig.text(0.08, top, fit_summary(key, fit, grids), fontsize=10.5, weight="bold")
        draw_table(fig.add_axes([0.08, top - height - 0.01, 0.86, height]), rows)
    fig.text(0.08, 0.215, "Errors are 1σ from the fit covariance, not rescaled by χ²/dof. Fixed parameters were held "
             "at that value in the fit.", fontsize=8, color=INK_2)
    fig.text(0.08, 0.198, "Tail PI has few events below ~3 keV, so its turn-on and bump trade off: its μ(E) curves are well "
             "determined, but its shape parameters\nand bump heights are not individually meaningful.",
             fontsize=8, color=INK_2, va="top")
    return fig


# %% [code cell 5]
# ---------- Pages 3-4: what each parameter controls ---------- #
E_GRID = np.linspace(1.0, 8.0, 300)
ALPHA_GRID = np.linspace(0.0, 1.0, 200)
PIECE_AXES = {  # piece: (x grid, x label, y label)
    "T": (E_GRID, "Energy (keV)", "T(E)"),
    "B": (E_GRID, "Energy (keV)", "B(E)"),
    "E_pk": (ALPHA_GRID, "α", "bump energy (keV)"),
    "m": (ALPHA_GRID, "α", "m(α)"),
    "s": (ALPHA_GRID, "α", "s(α) (per keV)"),
    "b": (ALPHA_GRID, "α", "b(α)"),
}
STEP_SIZE = 0.15  # each parameter moves by a round step that changes its piece by about this fraction of the piece's size
POSITIVE = {"E_on", "w_on", "E_pk", "σ"}


def row_headings(form):
    """The heading over each row of the effects page: that piece's formula and its job."""
    tilt = f"Tilt  {alpha_polynomial('s', form['s_degree'])}" if form["s_degree"] else "Tilt  s = s0, the same for every α"
    return {
        "T": "Turn-on  T(E) = 1 / (1 + exp(−(E − E_on) / w_on)): multiplies everything, so μ → 0 well below E_on",
        "B": ("Bump shape  B(E) = exp(−½·[ln(E / E_pk(α)) / σ]²), E_pk(α) = E_pk + dE_pk·(α − 0.5); B drawn at α = 0.5"
              if form["moving_pk"] else "Bump shape  B(E) = exp(−½·[ln(E / E_pk) / σ]²), height 1 at E_pk"),
        "m": f"Plateau  {alpha_polynomial('m', 1)}: roughly μ at 6 keV",
        "s": f"{tilt}: slope of the plateau around 6 keV (per keV)",
        "b": f"Bump height  {alpha_polynomial('b', 2)}: how much the bump adds to μ",
    }


def piece_curve(piece, x, form, grid):
    """One piece of the formula on its own axis: T and B against energy (at α = 0.5), the others against α."""
    on_energy_axis = piece in ("T", "B")
    e_on, w_on, e_pk, sigma, m, s, b = process_all_sim.alpha_formula_parts(x, 0.5 if on_energy_axis else grid, form)
    if piece == "T":
        return process_all_sim.turn_on(grid, e_on, w_on)
    if piece == "B":
        return process_all_sim.lognormal_bump(grid, e_pk, sigma)
    return np.broadcast_to({"E_pk": e_pk, "m": m, "s": s, "b": b}[piece], grid.shape).astype(float)


def parameter_step(j, spec, x, form):
    """A one-significant-figure step for parameter j that changes its piece by about STEP_SIZE of the piece's size."""
    grid = PIECE_AXES[spec["piece"]][0]
    base = piece_curve(spec["piece"], x, form, grid)
    size = 1.0 if spec["piece"] in ("T", "B") else max(np.ptp(base), np.max(np.abs(base)))
    h = 1e-6 * max(1.0, abs(x[j]))
    up, down = x.copy(), x.copy()
    up[j] += h
    down[j] -= h
    slope = np.max(np.abs(piece_curve(spec["piece"], up, form, grid) - piece_curve(spec["piece"], down, form, grid))) / (2 * h)
    if slope <= 0:
        return 0.0
    step = STEP_SIZE * size / slope
    if spec["name"] in POSITIVE:
        step = min(step, 0.5 * abs(x[j]))  # keep energies and widths positive
    return float(f"{step:.1g}")


def page_parameter_effects(label, key, fit):
    """What each parameter controls: its piece of the formula, with that parameter moved by ±δ from the fit."""
    form, x = fit["form"], np.asarray(fit["x"], dtype=float)
    color, name = COMPONENTS[key]["color"], COMPONENTS[key]["name"]
    specs = parameter_specs(form)
    free = fit.get("free", np.ones(len(specs), dtype=bool))  # fixed parameters get no panel
    headings = row_headings(form)
    rows = [row for row in headings if any(spec["row"] == row and free[j] for j, spec in enumerate(specs))]
    fig = plt.figure(figsize=(8.5, 11))
    grid = fig.add_gridspec(len(rows), 3, left=0.09, right=0.97, top=0.835, bottom=0.065, hspace=0.95, wspace=0.32)

    by_piece = {}  # piece: [(axes, curves)], so panels showing the same piece share a y range
    for r, row in enumerate(rows):
        members = [(j, spec) for j, spec in enumerate(specs) if spec["row"] == row and free[j]]
        for c, (j, spec) in enumerate(members):
            ax = fig.add_subplot(grid[r, c])
            xs, x_label, y_label = PIECE_AXES[spec["piece"]]
            step = parameter_step(j, spec, x, form)
            up, down = x.copy(), x.copy()
            up[j] += step
            down[j] -= step
            curves = [piece_curve(spec["piece"], p, form, xs) for p in (x, up, down)]
            ax.fill_between(xs, curves[2], curves[1], color=color, alpha=0.18, lw=0)
            ax.plot(xs, curves[1], color=color, lw=0.8)
            ax.plot(xs, curves[0], color=color, lw=1.8)
            by_piece.setdefault(spec["piece"], []).append((ax, curves))

            unit = f" {spec['unit']}" if spec["unit"] else ""
            ax.set_title(f"{spec['name']} = {x[j]:#.3g}{unit}".replace("-", "−"), loc="left", color=INK, pad=13)
            ax.text(0, 1.03, f"±{step:g}: {spec['effect']}", transform=ax.transAxes, fontsize=7.5, color=INK_2, va="bottom")
            ax.set_xlabel(x_label, fontsize=8)
            if c == 0 or spec["piece"] != members[0][1]["piece"]:
                ax.set_ylabel(y_label, fontsize=8)
            ax.tick_params(labelsize=7.5)
            if c == 0:
                fig.text(0.09, ax.get_position().y1 + 0.04, headings[row], fontsize=9.5, weight="bold")

    for piece, panels in by_piece.items():
        if piece in ("T", "B"):
            lo, hi = -0.03, 1.05
        else:  # include zero, so a near-zero piece (like the Tail's tilt) reads as small
            values = np.concatenate([np.concatenate(curves) for _, curves in panels] + [[0.0]])
            pad = 0.08 * max(np.ptp(values), 1e-6)
            lo, hi = values.min() - pad, values.max() + pad
        for ax, _ in panels:
            ax.set_ylim(lo, hi)
            if lo < 0 < hi:
                ax.axhline(0, color=AXIS, lw=0.8, zorder=0)

    fig.text(0.09, 0.965, f"{label}: what each {name} parameter controls", fontsize=12.5, weight="bold")
    fig.text(0.09, 0.943, "μ(E, α) = T(E)·[ m(α) + s(α)·(E − 6 keV) + b(α)·B(E) ]. Each panel shows one piece of the formula "
             "with one parameter", fontsize=9, color=INK_2)
    fig.text(0.09, 0.927, "moved by ±δ from its fitted value and the rest held fixed; δ is a round step, chosen so the "
             "change is easy to see.", fontsize=9, color=INK_2)
    handles = [Line2D([], [], color=color, lw=1.8, label="as fitted"),
               Patch(facecolor=color, alpha=0.18, label="that parameter moved by ±δ"),
               Line2D([], [], color=color, lw=0.8, label="that parameter moved by +δ")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.08, 0.92), ncol=3, fontsize=8.5, handlelength=1.8)
    if key == "low":
        fig.text(0.09, 0.015, "Tail PI has few events below ~3 keV, so these parameters trade off against each other: "
                 "the panels show what each one does, not how well it is measured.", fontsize=8, color=INK_2)
    return fig


# %% [code cell 6]
def parse_args():
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description="Final simulation summary: mu(E) per alpha bin with the fitted formula.")
    parser.add_argument("selections", nargs="*", default=DEFAULT_SELECTIONS,
                        help="Cache labels, e.g. 2022_sim-du123. Default: the 2022, 2024.5 and 2027 epochs.")
    parser.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT),
                        help="Folder holding the fit-cache-<label> folders written by process-all-sim.py.")
    parser.add_argument("--plot-output-dir", default=str(DEFAULT_PLOT_OUTPUT_DIR), help="Directory for generated PDFs.")
    return parser.parse_args()


def main():
    """CLI entrypoint."""
    args = parse_args()
    cache_root = Path(args.cache_root).expanduser()
    missing = [label for label in args.selections if not (cache_root / f"fit-cache-{label}").is_dir()]
    if missing:
        print(f"No fit cache for {missing} in {cache_root}")
        return 1
    plot_output_dir = Path(args.plot_output_dir).expanduser()
    plot_output_dir.mkdir(parents=True, exist_ok=True)

    for label in args.selections:
        energies, alpha, grids = load_fit_grids(cache_root / f"fit-cache-{label}")
        fits = fit_formulas(energies, alpha, grids)
        filename = plot_output_dir / f"simulation-summary-final-{label}.pdf"
        with PdfPages(filename) as pdf:
            pages = [page_curves(label, energies, alpha, grids, fits), page_parameters(label, grids, fits)]
            pages += [page_parameter_effects(label, key, fits[key]) for key in COMPONENTS]
            for fig in pages:
                pdf.savefig(fig)
                plt.close(fig)
        print(f"{label}: " + "; ".join(fit_summary(key, fits[key], grids) for key in COMPONENTS))
        print(f"  -> {filename}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
