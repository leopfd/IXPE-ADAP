#!/usr/bin/env python3
"""Per-DU alpha-fraction tables for the alpha-split responses.

For every simulated energy E_i, track-ellipticity bin j and PI channel k this counts the simulated
events n_ijk. With R_ik from the standard IXPE RMF, the RMF of alpha bin j is R_ik * f_ijk, where
f_ijk = n_ijk / sum_j n_ijk. One FITS file per dataset (epoch) and DU.

The photopeak band edges are stored per energy so that each channel can be given the photopeak or
the tail modulation factor: raw edges from process-all-sim.py's find_pi_peak_band, and edges smoothed
with a cubic in energy and rounded to channel boundaries. PI uses process-all-sim.py's GAIN_ADC_PER_KEV.

usage: python make-alpha-table.py OUTDIR [DATASET ...] [--root-dir DIR] [--du du1 du2 du3] [--energies E1 E2 ...]
"""
import argparse
import importlib.util
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.optimize import curve_fit

_spec = importlib.util.spec_from_file_location("process_all_sim", Path(__file__).resolve().parent / "process-all-sim.py")
pas = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pas)

CHAN_WIDTH = pas.PI_CHANNEL_KEV  # keV per PI channel (IXPE convention)
N_CHAN = 375                     # PI channels 0..374, as in the IXPE RMFs
NALPHA = 10
ALPHA_EDGES = np.linspace(0.0, 1.0, NALPHA + 1)
COLS = ("PHA", "TRK_M2L", "TRK_M2T")
SMOOTH_RANGE = (1.5, 8.9)        # keV range of the cubic fit to the band edges (below the Cu K edge)


def read_events(files):
    parts = []
    for f in files:
        with fits.open(f, memmap=True) as h:
            d = h[1].data
            parts.append({c: np.asarray(d[c]) for c in COLS})
    return {c: np.concatenate([p[c] for p in parts]) for c in COLS}


def photopeak_centroid(pi):
    """Gaussian fit to the PI histogram around its mode."""
    h, ed = np.histogram(pi, bins=np.arange(0, N_CHAN + 1, 1.0))
    c = 0.5 * (ed[1:] + ed[:-1])
    k = np.argmax(h)
    win = (c > c[k] * 0.94) & (c < c[k] * 1.12)
    try:
        p, _ = curve_fit(lambda x, a, m, s: a * np.exp(-0.5 * ((x - m) / s) ** 2),
                         c[win], h[win], p0=[h[k], c[k], max(1.0, 0.05 * c[k])], maxfev=5000)
        return float(p[1])
    except Exception:
        return np.nan


def table_for_energy(ev, gain):
    pi = ev["PHA"].astype(float) / (gain * CHAN_WIDTH)
    tl, tw = ev["TRK_M2L"].astype(float), ev["TRK_M2T"].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        alpha = (tl - tw) / (tl + tw)
    good = np.isfinite(alpha)
    a = np.where(good, alpha, 0.0)
    abin = np.clip(np.floor(a * NALPHA).astype(np.int64), 0, NALPHA - 1)   # alpha = 1 goes in the last bin
    chan = np.floor(pi).astype(np.int64)
    use = good & (chan >= 0) & (chan < N_CHAN)
    counts = np.bincount(abin[use] * N_CHAN + chan[use], minlength=NALPHA * N_CHAN).reshape(NALPHA, N_CHAN)
    full = (pi > 1) & (pi <= 374)             # the pipeline's PI range for the band finder
    lo, hi = pas.find_pi_peak_band(pi[full], bin_width=1, min_prominence=0.1)
    info = dict(n_sim=pi.size, n_bad_alpha=int((~good).sum()), n_overflow=int((good & (chan >= N_CHAN)).sum()),
                n_alpha_clipped=int((good & ((alpha < 0) | (alpha >= 1))).sum()),
                peak_lo_raw=lo, peak_hi_raw=hi, centroid=photopeak_centroid(pi[full]))
    return counts.astype(np.int32), info


def smooth_edges(energies, lo_raw, hi_raw):
    """Cubic in energy over SMOOTH_RANGE, rounded to channel boundaries; raw edges outside that range."""
    E = np.asarray(energies)
    fit = (E >= SMOOTH_RANGE[0]) & (E <= SMOOTH_RANGE[1]) & np.isfinite(lo_raw) & np.isfinite(hi_raw)
    lo, hi = np.array(lo_raw, float), np.array(hi_raw, float)
    if fit.sum() >= 6:
        inside = (E >= SMOOTH_RANGE[0]) & (E <= SMOOTH_RANGE[1])
        lo[inside] = np.polyval(np.polyfit(E[fit], lo[fit], 3), E[inside])
        hi[inside] = np.polyval(np.polyfit(E[fit], hi[fit], 3), E[inside])
    return np.round(lo).astype(np.int16), np.round(hi).astype(np.int16)


def write_table(path, dataset, du, gain, energies, counts, infos):
    prim = fits.PrimaryHDU()
    h = prim.header
    h["CREATOR"] = ("make-alpha-table.py", "IXPE-ADAP alpha-split response inputs")
    h["DATE"] = (datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"), "UTC")
    h["DATASET"] = (dataset, "simulation dataset (epoch)")
    h["DETNAM"] = (du.upper(), "detector unit")
    h["GAIN"] = (gain, "[ADC/keV] PHA to energy conversion")
    h["CHANWID"] = (CHAN_WIDTH, "[keV] PI channel width")
    h["NCHAN"] = (N_CHAN, "PI channels 0..NCHAN-1")
    h["NALPHA"] = (NALPHA, "alpha bins of width 1/NALPHA on [0, 1]")
    h["NENERGY"] = (len(energies), "simulated energies")
    h["SMOOTHLO"] = (SMOOTH_RANGE[0], "[keV] band-edge smoothing range, low end")
    h["SMOOTHHI"] = (SMOOTH_RANGE[1], "[keV] band-edge smoothing range, high end")
    for line in (                      # FITS COMMENT cards hold 72 characters
        "PI channel k = floor(PHA / (GAIN * CHANWID))",
        "  = energies [k, k+1) * CHANWID keV, as in the IXPE RMF EBOUNDS.",
        "alpha = (TRK_M2L - TRK_M2T) / (TRK_M2L + TRK_M2T)",
        "alpha bin j covers [j, j+1) / NALPHA; alpha = 1 is in the last bin.",
        "COUNTS[i, j, k] (numpy order) = simulated events with energy",
        "  ENERGY[i], alpha bin j, PI channel k (IDL order: COUNTS[k, j, i]).",
        "alpha fraction: f[i,j,k] = COUNTS[i,j,k] / sum_j COUNTS[i,j,k]",
        "Photopeak channels: PEAK_LO <= k < PEAK_HI; tail: 1 <= k < PEAK_LO.",
        "Channels k >= PEAK_HI (<0.2% of events): use the photopeak mu.",
        "PEAK_LO/PEAK_HI: smoothed in energy (cubic over SMOOTHLO-SMOOTHHI);",
        "  PEAK_LO_RAW/PEAK_HI_RAW: per-energy edges from find_pi_peak_band.",
    ):
        assert len(line) <= 72, line
        h.add_comment(line)

    img = fits.ImageHDU(counts, name="COUNTS")
    img.header["BUNIT"] = "counts"
    img.header["CTYPE1"], img.header["CTYPE2"], img.header["CTYPE3"] = "PI", "ALPHA_BIN", "ENERGY_INDEX"

    lo_s, hi_s = smooth_edges(energies, [i["peak_lo_raw"] for i in infos], [i["peak_hi_raw"] for i in infos])
    col = lambda name, fmt, key, unit=None: fits.Column(name=name, format=fmt, unit=unit,
                                                        array=np.array([i[key] for i in infos]))
    tab = fits.BinTableHDU.from_columns([
        fits.Column(name="ENERGY", format="E", unit="keV", array=np.asarray(energies, float)),
        col("N_SIM", "J", "n_sim"),
        fits.Column(name="N_TABLE", format="J", array=counts.sum(axis=(1, 2))),
        col("N_OVERFLOW", "J", "n_overflow"),
        col("N_BADALPHA", "J", "n_bad_alpha"),
        col("N_ACLIP", "J", "n_alpha_clipped"),
        fits.Column(name="PEAK_LO", format="I", unit="chan", array=lo_s),
        fits.Column(name="PEAK_HI", format="I", unit="chan", array=hi_s),
        col("PEAK_LO_RAW", "E", "peak_lo_raw", "chan"),
        col("PEAK_HI_RAW", "E", "peak_hi_raw", "chan"),
        col("CENTROID", "E", "centroid", "chan"),
    ], name="ENERGIES")
    tab.header["COMMENT"] = "N_TABLE: events in COUNTS; N_OVERFLOW: events above channel 374"
    tab.header["COMMENT"] = "CENTROID: photopeak centroid in PI units; E_peak = CENTROID*CHANWID"

    abins = fits.BinTableHDU.from_columns([
        fits.Column(name="ALPHA_LO", format="E", array=ALPHA_EDGES[:-1]),
        fits.Column(name="ALPHA_HI", format="E", array=ALPHA_EDGES[1:]),
    ], name="ALPHA_BINS")
    fits.HDUList([prim, img, tab, abins]).writeto(path, overwrite=True)


def main():
    ap = argparse.ArgumentParser(description="Write per-DU alpha-fraction tables (FITS) from the simulations.")
    ap.add_argument("outdir", help="Directory for the alpha_table_<dataset>_<du>.fits files.")
    ap.add_argument("datasets", nargs="*", help="Dataset folders under the root, e.g. 2022_sim. Default: all found.")
    ap.add_argument("--root-dir", default=str(pas.DEFAULT_ROOT_DIR), help="Directory holding the dataset folders.")
    ap.add_argument("--du", nargs="+", default=["du1", "du2", "du3"], help="Detector units. Default: du1 du2 du3.")
    ap.add_argument("--energies", nargs="*", type=float, help="Only these energies (keV). Default: all.")
    ap.add_argument("--gain", type=float, default=pas.GAIN_ADC_PER_KEV,
                    help="ADC counts per keV. Default: process-all-sim.py's GAIN_ADC_PER_KEV; change only for tests.")
    args = ap.parse_args()
    out = Path(args.outdir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    dataset_dirs = pas.discover_dataset_dirs(args.root_dir)
    datasets = pas.select_items(args.datasets or "all", dataset_dirs.keys(), "dataset")
    t_start = time.time()
    for ds in datasets:
        for du in args.du:
            _, files = pas.list_sim_fits(dataset_dirs[ds], du_specifier=du, dataset_name=ds)
            by_e = {}
            for f in files:
                by_e.setdefault(pas.parse_energy(f), []).append(f)
            energies = sorted(e for e in by_e if np.isfinite(e))
            if args.energies:
                energies = [e for e in energies if any(abs(e - x) < 1e-6 for x in args.energies)]
            counts = np.zeros((len(energies), NALPHA, N_CHAN), np.int32)
            infos = []
            for i, e in enumerate(energies):
                counts[i], info = table_for_energy(read_events(by_e[e]), args.gain)
                infos.append(info)
            path = out / f"alpha_table_{ds}_{du}.fits"
            write_table(path, ds, du, args.gain, energies, counts, infos)
            print(f"{path.name}: {len(energies)} energies, {counts.sum():,} events "
                  f"({time.time() - t_start:.0f}s elapsed)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
