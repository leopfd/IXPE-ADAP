#!/usr/bin/env python3
"""Simulation processing pipeline for IXPE ADAP data."""

# %% [code cell 1]
import argparse
import json
import os, re
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt # Plotting interface
from astropy.io import fits
from scipy.optimize import minimize
from scipy.signal import find_peaks
from matplotlib.backends.backend_pdf import PdfPages
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from collections import defaultdict
from scipy.optimize import curve_fit, least_squares
from scipy.interpolate import UnivariateSpline
from scipy.special import erf
import warnings
from pathlib import Path
try:
    from tqdm.auto import tqdm
except Exception:
    class tqdm:  # type: ignore[no-redef]
        def __init__(self, iterable=None, **kwargs):
            self.iterable = iterable

        def __iter__(self):
            return iter(self.iterable if self.iterable is not None else [])

        def set_postfix(self, *args, **kwargs):
            return None

        def set_postfix_str(self, *args, **kwargs):
            return None

        def close(self):
            return None

        @staticmethod
        def write(message):
            print(message)

plt.rcParams['figure.dpi'] = 400
mpl.rcParams['figure.max_open_warning'] = 0

# %% [code cell 2]
# ---------- Globbing Functions ---------- #
DEFAULT_ROOT_DIR = Path(os.path.expanduser("~/Library/CloudStorage/Box-Box/IXPE_rmfs/sim_data_mit"))
DEFAULT_WORKING_DIR = Path(os.path.expanduser("~/Documents/IXPE"))
DEFAULT_PLOT_OUTPUT_DIR = Path(os.path.expanduser("~/MIT Dropbox/Leonardo Drake/IXPE"))

# PHA -> energy. GAIN_ADC_PER_KEV is Herman Marshall's IDL value: it puts the simulated photopeaks within 2% of
# the official IXPE response (RMF) over 2-8 keV, so PI channels line up with the RMF's 40 eV channels.
GAIN_ADC_PER_KEV = 3276.8  # ADC counts per keV
PI_CHANNEL_KEV = 0.04  # keV per PI channel


def normalize_specifier(specifier):
    """Normalize CLI and notebook-style selectors to a common form."""
    if specifier is None:
        return 'all'
    if isinstance(specifier, str):
        return 'all' if specifier.lower() == 'all' else [specifier]

    values = [str(item) for item in specifier]
    if any(value.lower() == 'all' for value in values):
        return 'all'
    return values


def select_items(specifier, available_items, item_label):
    """Validate a user-specified subset against discovered items."""
    available_items = sorted(available_items)
    normalized = normalize_specifier(specifier)
    if normalized == 'all':
        return available_items

    missing = [item for item in normalized if item not in available_items]
    if missing:
        raise ValueError(
            f"Unknown {item_label}(s): {missing}. Available {item_label}s: {available_items}"
        )
    return normalized


def discover_dataset_dirs(root_dir):
    """
    Discover simulation dataset directories that contain DU folders.

    Supports both of these layouts:
    - root/du1, root/du2, root/du3
    - root/<dataset>/du1, root/<dataset>/du2, root/<dataset>/du3
    """
    root_dir = Path(root_dir).expanduser()
    if not root_dir.is_dir():
        raise FileNotFoundError(f"Root directory '{root_dir}' not found.")

    dataset_dirs = {}

    direct_du_dirs = sorted(
        entry.name for entry in root_dir.iterdir()
        if entry.is_dir() and entry.name.lower().startswith('du')
    )
    if direct_du_dirs:
        dataset_dirs['root'] = root_dir

    for entry in sorted(root_dir.iterdir()):
        if not entry.is_dir() or entry.name.lower().startswith('du'):
            continue
        dataset_du_dirs = sorted(
            du_dir.name for du_dir in entry.iterdir()
            if du_dir.is_dir() and du_dir.name.lower().startswith('du')
        )
        if dataset_du_dirs:
            dataset_dirs[entry.name] = entry

    if not dataset_dirs:
        raise ValueError(f"No simulation dataset directories with DU folders found in '{root_dir}'.")

    return dataset_dirs


def build_du_label(selected_dus, all_dus):
    """Build a compact label for a DU selection."""
    if len(selected_dus) == len(all_dus):
        return 'du123'
    if len(selected_dus) == 1:
        return selected_dus[0]
    return f'du-{"-".join(sorted(selected_dus))}'


def list_sim_fits(root_dir, du_specifier='all', dataset_name=None, pattern='sim_*_pol_recon*.fits'):
    """
    Return a selection label and sorted FITS paths.

    Parameters
    ----------
    root_dir : str or Path
        Directory containing DU folders.
    du_specifier : str or list, optional
        If 'all', searches all 'du*' folders.
        If a string like 'du1', searches only that DU folder.
        If a list like ['du1', 'du2'], searches those DU folders.
        Defaults to 'all'.
    dataset_name : str, optional
        Dataset label used in output naming.
    pattern : str, optional
        The glob pattern for FITS files.

    Returns
    -------
    selection_label : str
        Output label including dataset and DU selection.
    files : list
        A sorted list of found FITS file paths.
    """
    root_dir = Path(root_dir).expanduser()
    if not root_dir.is_dir():
        raise FileNotFoundError(f"Root directory '{root_dir}' not found.")

    all_dus = sorted(
        entry.name for entry in root_dir.iterdir()
        if entry.is_dir() and entry.name.lower().startswith('du')
    )
    if not all_dus:
        raise ValueError(f"No DU folders found in '{root_dir}'.")

    subdirs_to_search = select_items(du_specifier, all_dus, 'DU')
    du_label = build_du_label(subdirs_to_search, all_dus)
    files = []
    for sd in subdirs_to_search:
        files.extend(str(path) for path in sorted((root_dir / sd).glob(pattern)))

    selection_label = du_label if dataset_name in (None, '', 'root') else f'{dataset_name}-{du_label}'

    if not files:
        print(f"Warning: No FITS files found for '{selection_label}' with pattern '{pattern}' in {root_dir}.")

    return selection_label, sorted(files)

def parse_energy(fname):
    """Extract energy in keV from 'sim_01000_...' filename."""
    # Search for energy value (5 digits) in filename
    m = re.search(r'sim_(\d{5})', os.path.basename(fname))
    # Convert matched digits to float in keV, or return NaN if no match
    return int(m.group(1)) / 1000.0 if m else np.nan

# %% [code cell 3]
# ---------- Helper Functions ---------- #

def bg_flag(alpha, nrg):
    """Determine if events are background based on alpha and energy."""
    # Define parameters for background region boundaries
    a1, a2, nrg0 = 0.35, 0.7, 2.0  # Thresholds and reference energy
    b1 = (1 - a1) / (5.5 - nrg0)  # Slope for first boundary line
    b2 = (0.95 - a2) / (8.0 - nrg0)  # Slope for second boundary line
    # Identify events above the defined boundary lines as bad
    bad = (alpha > (a1 + b1 * (nrg - nrg0))) | (alpha > (a2 + b2 * (nrg - nrg0)))
    return ~bad  # Return boolean array: True for good events, False for bad

# Extract arrays from simulation FITS (full PI range, no XY cut)
def extract_common_data(d, pi_min, pi_max, bgflag=False):
    """
    Extract pi, nrg_pi, alpha, and phi from simulation FITS using the raw PHA channel.

    Parameters
    ----------
    d : FITS_rec
        The table data for one simulation file.
    pi_min, pi_max : float
        Full-range PI limits in channel units.
    bgflag : bool
        If True, apply the background cut via bg_flag().

    Returns
    -------
    pi, nrg_pi, alpha, phi : tuple of 1D numpy arrays
    """
    # 1) Raw PHA counts (0–32768)
    pha = d['PHA'].astype(float)  # Extract PHA (Pulse Height Amplitude) column
    pha2pi = 1.0 / (GAIN_ADC_PER_KEV * PI_CHANNEL_KEV)  # PHA -> 40 eV PI channels

    # 2) Compute PI channels (0–250) and energy keV (0–10)
    pi_raw  = pha * pha2pi  # Convert PHA to PI channels
    nrg_raw = pha / GAIN_ADC_PER_KEV  # energy in keV

    # 3) Mask on the full PI range
    ok = (pi_raw > pi_min) & (pi_raw <= pi_max)  # Create boolean mask for events within PI range

    # 4) Slice out the selected events
    pi     = pi_raw[ok]  # PI channels for selected events
    nrg_pi = nrg_raw[ok]  # Energy (from PI) for selected events
    tl     = d['TRK_M2L'][ok]  # Track length proxy for selected events
    tw     = d['TRK_M2T'][ok]  # Track width proxy for selected events
    alpha  = (tl - tw) / (tl + tw)  # Calculate alpha parameter (shape parameter)
    phi    = d['DETPHI2'][ok]  # Detector phi angle for selected events

    # 5) Optional background filtering
    if bgflag:
        good = bg_flag(alpha, nrg_pi)  # Apply background flag
        # Filter data arrays based on good events
        pi, nrg_pi, alpha, phi = (
            pi[good], nrg_pi[good], alpha[good], phi[good]
        )

    return pi, nrg_pi, alpha, phi  # Return extracted and filtered arrays

def summarize_alpha_vs_pi_bins(pi, alpha, pi_min, pi_max, n_bins=4):
    """Compute mean alpha in PI bins for a low-PI range."""
    if n_bins <= 0:
        return np.array([]), np.array([]), np.array([], dtype=int)
    edges = np.linspace(pi_min, pi_max, n_bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    means = np.full(n_bins, np.nan)
    counts = np.zeros(n_bins, dtype=int)
    for i in range(n_bins):
        sel = (pi >= edges[i]) & (pi < edges[i + 1])
        counts[i] = int(np.sum(sel))
        if counts[i] > 0:
            means[i] = np.nanmean(alpha[sel])
    return centers, means, counts

def find_pi_peak_band(pi, bin_width=1, min_prominence=0.1, tail_frac=0.3):
    """
    Identify the *highest* peak in the PI histogram and return an expanded band.

    The peak band is defined as the full Gaussian core:
    - Low edge: where the data begin to exceed the Gaussian fit (tail transition).
    - High edge: where the histogram flattens to the background (or the PI limit).

    Parameters
    ----------
    pi              : 1D array of PI channels
    bin_width       : width of each PI bin
    min_prominence : minimal prominence for find_peaks (fraction of max count)
    tail_frac       : fractional excess above the Gaussian to flag tail transition

    Returns
    -------
    pi_min, pi_max : floats
        Lower and upper PI channel bounds of the Gaussian core.
    """
    # 1) Histogram the PI data
    pi = np.asarray(pi)  # Ensure PI is a numpy array
    if pi.size == 0:
        return np.nan, np.nan
    lo, hi = int(np.nanmin(pi)), int(np.nanmax(pi))  # Min/max PI values for binning
    if hi <= lo:
        return float(lo), float(hi)
    bins = np.arange(lo, hi + bin_width, bin_width)  # Define histogram bins
    counts, edges = np.histogram(pi, bins=bins)  # Calculate histogram
    centers = (edges[:-1] + edges[1:]) / 2  # Bin centers

    peak_idxs, _ = find_peaks(counts, prominence=min_prominence * counts.max())
    if peak_idxs.size == 0:
        # Fallback: if no peaks found, use the highest single bin
        idx = counts.argmax()
    else:
        # Choose the index of the peak with the largest height among found peaks
        idx = peak_idxs[np.argmax(counts[peak_idxs])]

    bg_bins = max(5, int(0.1 * len(counts)))
    bg_counts = counts[-bg_bins:]
    bg_level = float(np.median(bg_counts))
    bg_sigma = np.sqrt(bg_level) if bg_level > 0 else 1.0

    high_idx = len(counts) - 1
    for j in range(idx, len(counts)):
        if counts[j] <= bg_level + 2.0 * bg_sigma:
            high_idx = j
            break

    def _gaussian(x, a, mu, sigma):
        return a * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

    x_fit = centers[idx:high_idx + 1]
    y_fit = counts[idx:high_idx + 1] - bg_level
    fit_mask = y_fit > 0
    x_fit = x_fit[fit_mask]
    y_fit = y_fit[fit_mask]

    mu0 = centers[idx]
    sigma0 = max(bin_width, (centers[high_idx] - centers[idx]) / 2.355) if high_idx > idx else bin_width
    a0 = max(1.0, counts[idx] - bg_level)

    mu = mu0
    sigma = sigma0
    amp = a0
    if x_fit.size >= 3:
        try:
            popt, _ = curve_fit(_gaussian, x_fit, y_fit, p0=[a0, mu0, sigma0], maxfev=2000)
            amp, mu, sigma = popt
            sigma = abs(sigma) if sigma != 0 else sigma0
        except Exception:
            pass

    gaussian_total = _gaussian(centers, amp, mu, sigma) + bg_level

    low_edge = edges[0]
    tail_found = False
    for j in range(idx, -1, -1):
        if counts[j] > gaussian_total[j] * (1.0 + tail_frac):
            low_edge = centers[j] + bin_width / 2
            tail_found = True
            break

    if not tail_found:
        for j in range(idx, -1, -1):
            if counts[j] <= bg_level + 2.0 * bg_sigma:
                low_edge = centers[j] + bin_width / 2
                break

    high_edge = centers[high_idx] + bin_width / 2

    if high_edge <= low_edge:
        return float(edges[0]), float(edges[-1])
    return float(low_edge), float(high_edge)

def get_combined_data(file_list, log=None):
    """Reads FITS data from multiple files and concatenates them."""
    all_data = []
    for fname in file_list:
        try:
            all_data.append(fits.getdata(fname, 1))
        except Exception as e:
            if log is not None:
                log(f"Warning: Could not read {os.path.basename(fname)}: {e}")
    if not all_data:
        return None
    # Ensure all data tables have the same columns before concatenating
    if len(all_data) > 1:
        first_dtype = all_data[0].dtype
        if not all(d.dtype == first_dtype for d in all_data[1:]):
            if log is not None:
                log("Warning: FITS files have different structures. Cannot combine.")
            # For now, we'll return None to indicate failure.
            return None
    return np.concatenate(all_data)

# Build step-plot X,Y coordinates for histograms
def step_plot(x, y, binwidth):
    """Create x, y coordinates for a step plot from histogram data."""
    xsteps, ysteps = [], []  # Initialize lists for step plot coordinates
    # For each bin, create two x (left/right edge) and two y (height) points
    for xi, yi in zip(x, y):
        xsteps += [xi - binwidth/2, xi + binwidth/2]
        ysteps += [yi, yi]
    return xsteps, ysteps

# Retained as a science/diagnostic helper even though the batch CLI does not call it.
def plot_xy_vs_t(d, pi_min, pi_max, alpha_min, title):
    """Generates plots for XY vs Time and phi vs alpha."""
    pi, nrg_pi, alpha, phi = extract_common_data(d, pi_min, pi_max, bgflag=False)
    time0 = d['TIME'] - np.min(d['TIME'])
    X, Y = d['ABSX'], d['ABSY']
    figs = []

    fig, ax = plt.subplots()
    ax.scatter(time0, X, s=1)
    ax.set(title=f'{title} – X vs Time', xlabel='Time', ylabel='X')
    figs.append(fig)

    fig, ax = plt.subplots()
    ax.scatter(time0, Y, s=1)
    ax.set(title=f'{title} – Y vs Time', xlabel='Time', ylabel='Y')
    figs.append(fig)

    fig, ax = plt.subplots()
    ax.scatter(phi, alpha, s=1)
    ax.set(title=f'{title} – φ vs α', xlabel='φ', ylabel='α')
    figs.append(fig)

    return figs

# Plot PI & α distributions (Unchanged)
def plot_pi_alpha(d, pi_min, pi_max, title, dist_component='Full', a_color='blueviolet'):
    """Generates plots for PI and alpha distributions."""
    # Extract data; bgflag is False by default here
    pi, _, alpha, _ = extract_common_data(d, pi_min, pi_max, bgflag=False)
    pi_full, _, alpha_full, _ = extract_common_data(d, 1, 374, bgflag=False)
    figs = []  # List to store generated figures

    # PI distribution plot
    phist, edges = np.histogram(pi, bins=np.arange(pi_min, pi_max+1, 1))  # PI histogram (bin width 1)
    pval = (edges[:-1] + edges[1:]) / 2  # PI bin centers
    xs, ys = step_plot(pval, phist, 1)  # Get step plot coordinates
    fig, ax = plt.subplots(); ax.plot(xs, ys, 'k', label=f'{dist_component} distribution')
    ax.set(title=f'{title} – PI dist', xlabel='PI'); figs.append(fig)
    ax.legend()

    # α distribution plot
    ahist, edges = np.histogram(alpha, bins=np.arange(0, 1.0, 0.01))  # Alpha histogram (bin width 0.01)
    aval = (edges[:-1] + edges[1:]) / 2  # Alpha bin centers
    xs, ys = step_plot(aval, ahist, 0.01)  # Get step plot coordinates
    full_alpha_max = None
    if alpha_full.size:
        full_ahist, _ = np.histogram(alpha_full, bins=np.arange(0, 1.0, 0.01))
        full_alpha_max = full_ahist.max()
    fig, ax = plt.subplots(); ax.plot(xs, ys, a_color, label=f'{dist_component} distribution')
    ax.set(title=f'{title} – α dist', xlabel='α'); figs.append(fig)
    if full_alpha_max is not None and full_alpha_max > 0:
        ax.set_ylim(0, full_alpha_max * 1.05)
    legend = ax.legend()
    if pi_full.size:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        legend_bbox = legend.get_window_extent(renderer=renderer).transformed(ax.transAxes.inverted())
        width, height = 0.35, 0.35
        pad = 0.02
        gap = 0.02
        x0 = min(max(legend_bbox.x0, pad), 1.0 - width - pad)
        y0 = legend_bbox.y0 - gap - height
        if y0 < pad:
            y0 = min(legend_bbox.y1 + gap, 1.0 - height - pad)
        y0 = min(max(y0, pad), 1.0 - height - pad)
        axins = inset_axes(
            ax,
            width=f"{int(width*100)}%",
            height=f"{int(height*100)}%",
            bbox_to_anchor=(x0, y0, 1, 1),
            bbox_transform=ax.transAxes,
            loc="lower left",
            borderpad=0,
        )
        full_pi_min, full_pi_max = 1, 374
        phist_full, edges_full = np.histogram(pi_full, bins=np.arange(full_pi_min, full_pi_max + 1, 1))
        pval_full = (edges_full[:-1] + edges_full[1:]) / 2
        xs_full, ys_full = step_plot(pval_full, phist_full, 1)
        axins.plot(xs_full, ys_full, "k", lw=0.8)
        axins.axvline(pi_min, color=a_color, linestyle="--", lw=1)
        axins.axvline(pi_max, color=a_color, linestyle="--", lw=1)
        axins.set_xlim(full_pi_min, full_pi_max)
        axins.set_xticks([]); axins.set_yticks([])
        axins.patch.set_alpha(0.7)
        if dist_component.lower().startswith('tail') and pi_max > full_pi_min:
            axins.axvspan(full_pi_min, pi_max, color=a_color, alpha=0.05)
        elif dist_component.lower().startswith('peak'):
            axins.axvspan(pi_min, pi_max, color=a_color, alpha=0.05)
    return figs

# %% [code cell 4]
# ---------- Fitting Functions ---------- #

def minimizer(func, p0, args=(), tol=1e-6):
    """Wrapper for scipy.optimize.minimize using Nelder-Mead method."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = minimize(func, p0, args=args, method='Nelder-Mead', tol=tol)
    x = np.asarray(res.x, dtype=float)
    if not np.all(np.isfinite(x)):
        return np.asarray(p0, dtype=float)
    return x

def safe_polar_likelihood_1d(param, ci):
    """Calculates -2*log-likelihood for 1D polarization, with penalty for invalid parameters."""
    param = np.asarray(param, dtype=float)
    ci = np.asarray(ci, dtype=float)
    if not np.all(np.isfinite(param)):
        return 1e9

    with np.errstate(over='ignore', invalid='ignore'):
        val = 1 + param * ci
    if np.any(~np.isfinite(val)) or np.any(val <= 0):
        scale = float(np.sum(np.abs(np.nan_to_num(param, nan=1e3, posinf=1e3, neginf=1e3))))
        return 1e6 + 1e3 * scale

    with np.errstate(divide='ignore', invalid='ignore'):
        like = -2 * np.sum(np.log(val))
    return float(like) if np.isfinite(like) else 1e9

def invert_matrix(matrix):
    """Safely inverts a matrix, handling potential LinAlgError."""
    if not np.all(np.isfinite(matrix)):
        return 1, None
    try:
        return 0, np.linalg.inv(matrix)  # Return 0 (success) and inverted matrix
    except np.linalg.LinAlgError:
        return 1, None  # Return 1 (error) and None

def polar_likelihood(param, evtq, evtu):
    """Calculates -2*log-likelihood for Stokes Q, U parameters."""
    param = np.asarray(param, dtype=float)
    if not np.all(np.isfinite(param)):
        raise ValueError("Non-finite parameter encountered in likelihood")

    q, u = param  # Unpack Stokes Q and U from parameters
    with np.errstate(over='ignore', invalid='ignore'):
        arg = 1 + q*evtq + u*evtu  # Argument of log: 1 + Q*cos(2*phi) + U*sin(2*phi)
    if np.any(~np.isfinite(arg)) or np.any(arg <= 0):
        raise ValueError("Non-positive argument encountered in log")

    with np.errstate(divide='ignore', invalid='ignore'):
        like = -2 * np.sum(np.log(arg))
    if not np.isfinite(like):
        raise ValueError("Non-finite likelihood encountered")
    return float(like)  # Sum of -2*log values for all events

# Retained as a science helper for direct fitting in (P, EVPA) space.
def polar_evpa_likelihood(param, evtq, evtu):
    """Calculates -2*log-likelihood for polarization degree (P) and angle (EVPA)."""
    dtor = np.pi/180.0
    q = param[0]*np.cos(2*param[1]*dtor)
    u = param[0]*np.sin(2*param[1]*dtor)
    arg = 1 + q*evtq + u*evtu
    if np.any(arg <= 0):
        raise ValueError("Non-positive argument encountered in log")
    return -2 * np.sum(np.log(arg))

def pderiv(func, x, i, dx):
    """Computes partial derivative of func w.r.t. x[i] using central difference."""
    if not np.isfinite(dx) or dx == 0:
        return np.nan
    x0, x1 = x.copy(), x.copy()  # Create copies of parameter vector
    x0[i] -= 0.5*dx  # Perturb parameter x[i] backward
    x1[i] += 0.5*dx  # Perturb parameter x[i] forward
    try:
        f0 = func(x0)
        f1 = func(x1)
    except Exception:
        return np.nan
    if not np.isfinite(f0) or not np.isfinite(f1):
        return np.nan
    return (f1 - f0) / dx  # Central difference formula

def pderiv2(func, x, dx):
    """Computes the Hessian matrix (matrix of second partial derivatives) of func."""
    n = len(x)  # Number of parameters
    H = np.zeros((n,n))  # Initialize Hessian matrix
    # Iterate over upper triangle of the Hessian
    for i in range(n):
        for j in range(i, n):
            if not np.isfinite(dx[i]) or dx[i] == 0 or not np.isfinite(dx[j]) or dx[j] == 0:
                H[i,j] = np.nan
                continue
            x0, x1 = x.copy(), x.copy()
            # Perturb x[i] to compute derivative w.r.t x[j]
            x0[i] -= 0.5*dx[i]; x1[i] += 0.5*dx[i]
            # Compute partial derivative of (d func / d x[j]) at x0 and x1
            pd0 = pderiv(func, x0, j, dx[j])
            pd1 = pderiv(func, x1, j, dx[j])
            if not np.isfinite(pd0) or not np.isfinite(pd1):
                H[i,j] = np.nan
                continue
            # Second derivative (d^2 func / dx[i]dx[j])
            H[i,j] = (pd1 - pd0)/dx[i]
    # Symmetrize the Hessian (H[j,i] = H[i,j])
    return H + H.T - np.diag(np.diagonal(H))

def likelihood(evtq, evtu):
    """Estimates Stokes Q, U, polarization degree, EVPA, and errors."""
    # evtq = cos(2*phi_i), evtu = sin(2*phi_i) for each event i
    sumq2 = np.sum(evtq**2)  # Sum of cos^2(2*phi_i)
    sumu2 = np.sum(evtu**2)  # Sum of sin^2(2*phi_i)

    # Simple (approximate) initial estimates for Q, U errors
    qu_err_init = np.array([1/np.sqrt(sumq2) if sumq2>0 else np.nan,
                            1/np.sqrt(sumu2) if sumu2>0 else np.nan])
    # Simple initial estimates for Q, U values
    qu0 = np.array([np.sum(evtq)*(qu_err_init[0]**2) if sumq2>0 else 0.0,
                    np.sum(evtu)*(qu_err_init[1]**2) if sumu2>0 else 0.0])

    # Fit Q,U using Nelder-Mead minimization of polar_likelihood
    initial_like_val = 0  # Initialize
    try:
        initial_like_val = polar_likelihood(qu0, evtq, evtu)  # Calculate initial likelihood
        # Set tolerance for minimizer based on initial likelihood value
        tol = abs(0.01 / initial_like_val) if initial_like_val != 0 and (sumq2 + sumu2 > 0) else 1e-6
    except ValueError:  # Catch potential log error if qu0 is problematic
        tol = 1e-6

    try:
        # Perform minimization to find best-fit Q, U
        qu = minimizer(polar_likelihood, qu0, args=(evtq, evtu), tol=tol)
    except ValueError:  # If minimizer fails due to initial values
        qu = qu0.copy()  # Use initial estimates
    except Exception:  # Catch other minimization errors
        qu = qu0.copy()  # Use initial estimates
    if not np.all(np.isfinite(qu)):
        qu = qu0.copy()

    # Error estimation from Hessian matrix of the likelihood function
    qu_err_fit = qu_err_init.copy()  # Default to initial error estimates
    try:
        # Step sizes for numerical differentiation, use initial errors or small default
        hess_dx = qu_err_init if np.all(np.isfinite(qu_err_init)) and np.all(qu_err_init > 0) else np.ones_like(qu_err_init)*1e-3
        # Compute Hessian (0.5 factor for -2logL)
        H = 0.5 * pderiv2(lambda x: polar_likelihood(x, evtq, evtu), qu, hess_dx)
        _, M = invert_matrix(H)  # Invert Hessian to get covariance matrix
        if M is not None:  # If inversion successful
            qu_err_fit = np.sqrt(np.abs(np.diag(M)))  # Errors are sqrt of diagonal elements
        else:  # If inversion failed
            qu_err_fit = np.array([np.nan, np.nan])
    except:  # Catch any other errors during Hessian calculation/inversion
        qu_err_fit = np.array([np.nan, np.nan])

    # Calculate polarization degree (poln) and electric vector position angle (evpa)
    poln = np.linalg.norm(qu) if np.all(np.isfinite(qu)) else np.nan  # Polarization degree
    evpa = 0.5 * np.arctan2(qu[1], qu[0]) * (180.0/np.pi) if np.all(np.isfinite(qu)) else np.nan

    # Minimum Detectable Polarization (MDP) estimate
    mdp = 4.29/np.sqrt(sumq2+sumu2) if sumq2+sumu2>0 else np.nan
    # Note: Errors for poln and evpa are not calculated here via propagation from Q,U errors.
    # Return initial Q,U (qu0), their errors (qe0=qu_err_init),
    return qu0, qu_err_init, qu, qu_err_fit, poln, np.nan, evpa, np.nan, np.nan, mdp

def fit_mu_alpha(d, pi_min, pi_max, nalpha, title, bgflag=False, make_plots=True, ref_angle=None):
    """
    IDL-style fit_mu_alpha for SIM data, full-PI.
    Fits modulation factor mu in bins of alpha, measured along the polarization angle ref_angle (radians)
    if given, else along this selection's own fitted angle. The Tail PI fit passes the photopeak's angle.

    Returns: (outputs_dict, list_of_figures)
    """
    # 1) Extract common data arrays (pi, energy, alpha, phi)
    _, _, alpha, phi = extract_common_data(d, pi_min, pi_max, bgflag)
    figs = []  # Initialize list to store figures

    # 3) Phi distribution + model (Step 2 from IDL might be implicit or handled elsewhere)
    dphi = 0.001 * np.pi  # Bin width for phi histogram
    phist, edges = np.histogram(phi, bins=np.arange(-np.pi, np.pi + dphi, dphi))  # Compute phi histogram
    phival = (edges[:-1] + edges[1:]) / 2  # Phi bin centers
    evtq = np.cos(2*phi); evtu = np.sin(2*phi)  # Per-event Q and U proxies

    # Handle cases with no events in the selected PI band
    if len(evtq) == 0 or len(evtu) == 0:
        # Prepare an empty output structure
        outputs = {
            "mu_noweight": np.nan, "mu_noweight_err": np.nan,
            "alpha_bins": (np.arange(nalpha)+0.5)*(1.0/float(nalpha)),
            "mu_bins": np.full(nalpha, np.nan), "mu_bins_err": np.full(nalpha, np.nan),
            "nevt_bins": np.zeros(nalpha, int), "phase_angle": np.nan, "own_angle": np.nan
        }
        if make_plots:
            # Create an empty placeholder plot for phi distribution
            phi_fig, phi_ax = plt.subplots()
            phi_ax.set(title=rf"{title} – $\phi$ Dist. (No Data)", xlabel=r"$\phi$")
            figs.append(phi_fig)
        return outputs, figs

    # Calculate overall Q, U, polarization, etc. using the likelihood function
    qu0, qe0, qu, qe, mu_nw, mu_nw_err, evpa, evpa_err, dlike, mdp = likelihood(evtq, evtu)

    # Correct normalization: number of φ-bins = len(phist)
    nbin_phi_hist = len(phist)  # Number of bins in the phi histogram
    model = np.zeros_like(phival)  # Initialize model array
    # Calculate model if there are events and histogram bins
    if nbin_phi_hist > 0 and len(phi) > 0:
        # Model: N_total * (1 + Q*cos(2*phi_val) + U*sin(2*phi_val)) / N_bins
        model = len(phi) * (1 + qu[0]*np.cos(2*phival) + qu[1]*np.sin(2*phival)) / nbin_phi_hist
    else:  # If no phi values, fill model with NaNs
        model.fill(np.nan)

    if make_plots:
        # Plot phi distribution with the fitted model
        xs2, ys2 = step_plot(phival, phist, dphi)  # Coordinates for step plot of histogram
        phi_fig, phi_ax = plt.subplots()
        phi_ax.plot(xs2, ys2, 'darkseagreen', alpha=0.75, label="Data")  # Plot histogram
        phi_ax.plot(phival, model, 'k', label="Model")  # Plot model
        phi_ax.set(title=rf"{title} – $\phi$ Dist.", xlabel=r"$\phi$")
        # phi_ax.legend() # Optional: add legend if desired
        figs.append(phi_fig)

    # Handle qu being all NaNs (e.g., if likelihood fit failed or no data)
    own_angle = 0.5*np.arctan2(qu[1], qu[0]) if not np.all(np.isnan(qu)) else np.nan  # this selection's own angle
    phase_angle = own_angle if ref_angle is None else float(ref_angle)  # the angle mu is measured along
    phase = (phi - phase_angle) % np.pi if np.isfinite(phase_angle) else np.full_like(phi, np.nan)
    dalpha = 1.0/float(nalpha)  # Width of each alpha bin
    alpha_centers = (np.arange(nalpha)+0.5)*dalpha  # Center of each alpha bin

    mu_bins = np.zeros(nalpha)  # Initialize array for mu values in alpha bins
    mu_err  = np.full(nalpha, np.nan)  # Initialize array for mu errors (with NaNs)
    nevt    = np.zeros(nalpha, int)  # Initialize array for number of events in alpha bins

    MIN_EVENTS = 100  # Minimum number of events required in an alpha bin to perform fit
    phase_is_invalid = np.all(np.isnan(phase))

    # Iterate over alpha bins to fit mu
    for i, ac in enumerate(alpha_centers):
        # Select events within the current alpha bin
        sel = np.where((alpha >= ac - dalpha/2) & (alpha < ac + dalpha/2))[0]
        nevt[i] = sel.size  # Number of events in this bin

        # Only fit this bin if enough events and phase is valid
        if nevt[i] < MIN_EVENTS or phase_is_invalid:
            mu_bins[i] = np.nan  # Not enough events or invalid phase, set mu to NaN
            continue  # Skip to next alpha bin

        ci = np.cos(2*phase[sel])  # cos(2*aligned_phase) for selected events
        # Initial guess for mu parameter for 1D likelihood fit
        p0 = np.array([np.sum(ci)/np.sum(ci*ci)]) if np.sum(ci*ci)>0 else np.array([0.0])
        # Fit mu using safe_polar_likelihood_1d minimizer
        mu_bins[i] = minimizer(safe_polar_likelihood_1d, p0, args=(ci,), tol=1e-6)[0]
        # Calculate error for mu_bins[i] from the likelihood curvature (1/sqrt(Fisher_information))
        denom = np.sum(ci*ci/((1+mu_bins[i]*ci)**2))  # Denominator for error calculation
        mu_err[i] = np.sqrt(1/denom) if denom>0 else np.nan

        if make_plots:
            pbin = 0.01*np.pi  # Bin width for phase histogram in this alpha bin
            ph2, ed2 = np.histogram(phase[sel], bins=np.arange(0,np.pi+pbin,pbin))  # Histogram of aligned phases
            pv2 = (ed2[:-1]+ed2[1:])/2  # Phase bin centers
            norm = ph2/ph2.sum() if ph2.sum() > 0 else ph2  # Normalized counts (density)
            model_ph = 0.01*(1+mu_bins[i]*np.cos(2*pv2))  # Model for phase distribution: (1 + mu*cos(2*phase_val)) * dPhase

            fig, ax = plt.subplots()
            xs3, ys3 = step_plot(pv2, norm, pbin)  # Coordinates for step plot
            ax.plot(xs3, ys3, 'darkseagreen', label="Data")
            ax.plot(pv2, model_ph, 'k--', label=rf"$\mu={mu_bins[i]:.2f}$")  # Plot model with fitted mu
            ax.set(title=f"{title} – {ac-dalpha/2:.1f}<α<{ac+dalpha/2:.1f}",
                   xlabel="Phase (rel. to EVPA)", ylabel="Normalized Counts")
            ax.legend()
            figs.append(fig)

    # Store results in a dictionary
    outputs = {
        "mu_noweight": mu_nw,  # Overall modulation factor (no alpha weighting)
        "mu_noweight_err": mu_nw_err,  # Error for mu_noweight
        "alpha_bins": alpha_centers,  # Centers of alpha bins
        "mu_bins": mu_bins,  # Fitted mu in each alpha bin
        "mu_bins_err": mu_err,  # Error of mu in each alpha bin
        "nevt_bins": nevt,  # Number of events in each alpha bin
        "phase_angle": phase_angle,  # Polarization angle mu was measured along (radians)
        "own_angle": own_angle  # This selection's own fitted angle (radians)
    }
    return outputs, figs  # Return results dictionary and list of figures

# %% [code cell 5]
# ---------- Summary Figures ---------- #
import matplotlib.patheffects as pe  # Explicit import for text effects used in stackplot labels


TAIL_PI_SUBBINS = 3


def fit_tail_pi_alpha_grid(pi, alpha, phi, pi_min, pi_max, nalpha=10, n_pi_bins=TAIL_PI_SUBBINS, min_events=100,
                           ref_angle=None):
    """Fit tail-PI modulation in a compact PI-bin by alpha-bin grid, along ref_angle (radians) if given."""
    alpha_edges = np.linspace(0.0, 1.0, nalpha + 1)
    alpha_centers = (alpha_edges[:-1] + alpha_edges[1:]) / 2
    pi_edges = np.linspace(pi_min, pi_max, n_pi_bins + 1)
    pi_centers = (pi_edges[:-1] + pi_edges[1:]) / 2

    mu = np.full((n_pi_bins, nalpha), np.nan)
    mu_err = np.full((n_pi_bins, nalpha), np.nan)
    counts = np.zeros((n_pi_bins, nalpha), dtype=int)

    if len(phi) == 0:
        return pi_edges, pi_centers, alpha_centers, mu, mu_err, counts

    if ref_angle is None:
        evtq = np.cos(2 * phi)
        evtu = np.sin(2 * phi)
        _, _, qu, _, _, _, _, _, _, _ = likelihood(evtq, evtu)
        if not np.all(np.isfinite(qu)):
            return pi_edges, pi_centers, alpha_centers, mu, mu_err, counts
        ref_angle = 0.5 * np.arctan2(qu[1], qu[0])

    phase = (phi - ref_angle) % np.pi
    if not np.all(np.isfinite(phase)):
        return pi_edges, pi_centers, alpha_centers, mu, mu_err, counts

    for j in range(n_pi_bins):
        pi_sel = (pi >= pi_edges[j]) & (pi < pi_edges[j + 1])
        if j == n_pi_bins - 1:
            pi_sel = (pi >= pi_edges[j]) & (pi <= pi_edges[j + 1])
        for i in range(nalpha):
            sel = pi_sel & (alpha >= alpha_edges[i]) & (alpha < alpha_edges[i + 1])
            counts[j, i] = int(np.sum(sel))
            if counts[j, i] < min_events:
                continue

            ci = np.cos(2 * phase[sel])
            denom0 = np.sum(ci * ci)
            p0 = np.array([np.sum(ci) / denom0]) if denom0 > 0 else np.array([0.0])
            mu[j, i] = minimizer(safe_polar_likelihood_1d, p0, args=(ci,), tol=1e-6)[0]
            with np.errstate(divide='ignore', invalid='ignore'):
                denom = np.sum(ci * ci / ((1 + mu[j, i] * ci) ** 2))
            mu_err[j, i] = np.sqrt(1 / denom) if denom > 0 else np.nan

    return pi_edges, pi_centers, alpha_centers, mu, mu_err, counts

def peak_with_erf_tail(E, A_peak, E_break, alpha1, alpha2, C_tail, E_trans, W_trans):
    """
    A broken power-law peak that smoothly transitions to a flat, constant tail.
    C_tail: The constant height of the flat tail.
    E_trans: The energy where the transition to the tail occurs.
    W_trans: The width (speed) of the erf transition.
    """
    # Create the broken power-law core shape
    if E_break <= 0:
        return np.full_like(E, np.inf)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        term1 = (E / E_break)**(-alpha1)
        term2 = (E / E_break)**(-alpha2)
        peak = A_peak * (term1 + term2)**(-1)
    
    # Create the erf-based switch (goes smoothly from 0 to 1)
    switch = (1 + erf((E - E_trans) / W_trans)) / 2.0
    
    # Combine the two parts
    return peak * (1 - switch) + C_tail * switch

def compute_model(eplot, aa=-0.28, bb=0.2, cc=0.21, dd=1./24.):
    """
    Compute the IDL-like empirical model for modulation factor mu vs. energy.
    Model: mu = (1 / [(-aa - bb*E)^-4 + (-cc - dd*E)^-4])^0.25,
    handling non-finite values.
    """
    # Calculate the two terms in the denominator
    term1 = (-aa - bb * eplot)**(-4)
    term2 = (-cc - dd * eplot)**(-4)
    # Compute model, suppressing errors for invalid operations (e.g., division by zero)
    with np.errstate(divide='ignore', invalid='ignore'):
        model = (1.0 / (term1 + term2))**0.25
        model[~np.isfinite(model)] = np.nan  # Set non-finite results (e.g. from negative bases) to NaN
    return model

# ---------- mu(E) per alpha bin: one formula for every bin, and a spline per bin ---------- #
MU_FIT_RANGE = (1.5, 8.0)  # 1.5-2 keV anchors the low edge of the 2-8 keV band, where lower-energy photons spill in


def turn_on(E, e_on, w_on):
    """Logistic low-energy turn-on, 0 -> 1 around e_on (width w_on)."""
    return 1.0 / (1.0 + np.exp(-(E - e_on) / w_on))


def lognormal_bump(E, e_pk, sigma):
    """Unit-height bump centred on e_pk, with width sigma in ln(E)."""
    return np.exp(-0.5 * (np.log(E / e_pk) / sigma) ** 2)


# Per PI selection: does the bump energy move with alpha, the slope's polynomial degree in alpha, the upper limit
# on the turn-on energy, and parameters held fixed (by name, see alpha_formula_names).
# Peak PI: fixed shape, curved slope (12 params). Tail PI: moving bump with its width fixed at 0.35, no slope and
# no constant plateau term (8 params): fixing those three leaves the fit quality unchanged and lowers BIC in
# every epoch. The tail's turn-on was stuck at the old 3.5 keV limit, so it may go up to 5 keV.
FORMULA_FORMS = {
    "peak": dict(moving_pk=False, s_degree=2, e_on_max=3.5, fixed={}),
    "low": dict(moving_pk=True, s_degree=0, e_on_max=5.0, fixed={"sigma": 0.35, "m0": 0.0, "s0": 0.0}),
}


def alpha_formula_names(form):
    """Parameter names in the order of x (see alpha_formula_parts)."""
    return (["E_on", "w_on", "E_pk", "sigma"] + (["dE_pk"] if form["moving_pk"] else []) + ["m0", "m1"]
            + [f"s{k}" for k in range(form["s_degree"] + 1)] + ["b0", "b1", "b2"])


def formula_fixed_note(form):
    """'' or ' (fixed: sigma = 0.35, m0 = 0, s0 = 0)', for titles and printouts."""
    fixed = form.get("fixed", {})
    return " (fixed: " + ", ".join(f"{name} = {value:g}" for name, value in fixed.items()) + ")" if fixed else ""


def alpha_formula_parts(x, alpha, form):
    """
    Shape and heights of mu(E, alpha) = T(E) [m + s (E - 6) + b B(E)] at the given alpha.

    x = [E_on, w_on, E_pk, sigma, (dE_pk,) m0, m1, s0, (s1, s2,) b0, b1, b2], with
    m = m0 + m1 a, s = s0 + s1 a + s2 a^2 (up to form["s_degree"]), b = b0 + b1 a + b2 a^2.
    With form["moving_pk"] the bump energy shifts with alpha: E_pk + dE_pk (a - 0.5).
    """
    alpha = np.asarray(alpha, dtype=float)
    e_on, w_on, e_pk, sigma = x[:4]
    if form["moving_pk"]:
        e_pk = np.maximum(e_pk + x[4] * (alpha - 0.5), 0.1)  # keep the bump energy positive for every alpha
        x = np.concatenate([x[:4], x[5:]])
    n_s = form["s_degree"] + 1
    m = x[4] + x[5] * alpha
    s = sum(x[6 + k] * alpha**k for k in range(n_s))
    b = x[6 + n_s] + x[7 + n_s] * alpha + x[8 + n_s] * alpha**2
    return e_on, w_on, e_pk, sigma, m, s, b


def alpha_formula_mu(x, E, alpha, form, clip=True):
    """mu(E, alpha) from the one-formula model, clipped to the physical range [0, 1] (clip=False while fitting)."""
    e_on, w_on, e_pk, sigma, m, s, b = alpha_formula_parts(x, alpha, form)
    mu = turn_on(E, e_on, w_on) * (m + s * (E - 6.0) + b * lognormal_bump(E, e_pk, sigma))
    return np.clip(mu, 0.0, 1.0) if clip else mu


def fit_alpha_formula(energies, alpha, mu, mu_err, form):
    """Fit the formula to every (E, alpha) cell at once; a few bump-energy starts guard against local minima.

    Parameters named in form["fixed"] stay at their values. The returned x and cov still hold every parameter
    (in alpha_formula_names order, fixed ones with zero variance); n_params counts the free ones.
    """
    energy_grid, alpha_grid = np.meshgrid(energies, alpha, indexing="ij")
    ok = np.isfinite(mu) & np.isfinite(mu_err) & (mu_err > 0)
    e_ok, a_ok, y_ok, err_ok = energy_grid[ok], alpha_grid[ok], mu[ok], mu_err[ok]

    names = alpha_formula_names(form)
    fixed = form.get("fixed", {})
    free = np.array([name not in fixed for name in names])
    moving = form["moving_pk"]
    heights0 = [0.05, 0.7] + [0.0] * (form["s_degree"] + 1) + [0.1, 0.0, 0.0]
    lower = np.array([1.0, 0.05, 1.5, 0.05] + ([-6.0] if moving else []) + [-np.inf] * len(heights0))
    upper = np.array([form.get("e_on_max", 3.5), 1.5, 7.0, 2.0] + ([6.0] if moving else []) + [np.inf] * len(heights0))

    def full(x_free, x_start):
        x = x_start.copy()
        x[free] = x_free
        return x

    def resid(x):
        return (y_ok - alpha_formula_mu(x, e_ok, a_ok, form, clip=False)) / err_ok

    best = None
    for e_pk0 in (2.7, 3.5, 4.5):
        for d_pk0 in ((0.0, 2.0) if moving else (None,)):
            x_start = np.array([2.0, 0.3, e_pk0, 0.35] + ([d_pk0] if moving else []) + heights0, dtype=float)
            for name, value in fixed.items():
                x_start[names.index(name)] = value
            fit = least_squares(lambda x_free: resid(full(x_free, x_start)), x_start[free],
                                bounds=(lower[free], upper[free]), x_scale="jac", max_nfev=20000)
            if best is None or fit.cost < best[0].cost:
                best = (fit, full(fit.x, x_start))
    fit, x = best
    cov = np.zeros((x.size, x.size))
    cov[np.ix_(free, free)] = np.linalg.pinv(fit.jac.T @ fit.jac)
    r = resid(x)
    return dict(x=x, cov=cov, form=form, names=names, free=free,
                chi2_dof=np.sum(r**2) / (r.size - fit.x.size), n_params=fit.x.size)


def alpha_formula_height(fit, alpha, which):
    """m, s or b at the given alpha, with 1-sigma errors from the fit covariance."""
    form = fit["form"]
    n_s = form["s_degree"] + 1
    offset = 5 if form["moving_pk"] else 4
    local = {"m": [0, 1], "s": list(range(2, 2 + n_s)), "b": [2 + n_s, 3 + n_s, 4 + n_s]}[which]
    cols = [offset + k for k in local]
    powers = np.vstack([np.asarray(alpha, dtype=float) ** k for k in range(len(cols))])
    cov = fit["cov"][np.ix_(cols, cols)]
    return fit["x"][cols] @ powers, np.sqrt(np.einsum("ia,ij,ja->a", powers, cov, powers))


# Spline smoothing, as a multiple of the number of points (chi2 target). Chosen by fitting one epoch and
# scoring on the others: the Peak-PI wiggles at s = N recur in every epoch (real), the Tail-PI ones do not.
SPLINE_SMOOTHING = {"peak": 1.0, "low": 2.0}


def fit_mu_splines(energies, mu, mu_err, smoothing=1.0):
    """Weighted cubic smoothing spline per alpha bin, smoothed until chi2 ~ smoothing x number of points."""
    splines = []
    for i in range(mu.shape[1]):
        ok = np.isfinite(mu[:, i]) & np.isfinite(mu_err[:, i]) & (mu_err[:, i] > 0)
        if ok.sum() < 6:
            splines.append(None)
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            spline = UnivariateSpline(energies[ok], mu[ok, i], w=1.0 / mu_err[ok, i], k=3, s=smoothing * ok.sum())
        splines.append((spline, energies[ok].min(), energies[ok].max()))
    return splines


def spline_mu(entry, E):
    """Evaluate one alpha bin's spline, held at its end values outside the bin's data range."""
    spline, e_lo, e_hi = entry
    return spline(np.clip(E, e_lo, e_hi))


def generate_summary_sim_plots(energies_list, peak_results_list, low_results_list, du_label, filename="summary_plots_sim.pdf",
                               fit_energies=None, fit_peak_results=None, fit_low_results=None):
    """
    Create a multipage PDF of summary plots for simulation data.

    The per-alpha-bin mu(E) pages use one formula for every bin (Peak PI: 12 params; Tail PI: 8, with the bump
    energy moving with alpha and no slope; see FORMULA_FORMS) and a smoothing spline per bin. The fits use
    fit_energies / fit_*_results when given (process_selection passes MU_FIT_RANGE), else the plotted energies.
    """
    def result_is_valid(res):
        """Helper function to check if a result dictionary is valid (contains finite mu_noweight)."""
        return (
            res is not None and
            ("mu_noweight" in res) and
            np.isfinite(res["mu_noweight"])
        )

    valid_indices = [
        i for i, (p, l, e) in enumerate(zip(peak_results_list, low_results_list, energies_list))
        if result_is_valid(p) and result_is_valid(l) and np.isfinite(e)
    ]

    if not valid_indices:
        print(f"Error: No valid results found for DU {du_label}. Cannot generate summary plots.")
        return

    energies = np.array([energies_list[i] for i in valid_indices])
    peak_results = [peak_results_list[i] for i in valid_indices]
    low_results  = [low_results_list[i] for i in valid_indices]

    if len(energies) == 0:
        print(f"Error: No valid data remain after filtering for DU {du_label}. Cannot generate summary plots.")
        return

    print(f"\nGenerating summary plots for {len(energies)} valid simulations ({du_label}) in '{filename}'...")

    tot_hi = np.array([np.sum(res["nevt_bins"]) if "nevt_bins" in res and res["nevt_bins"] is not None else 0 for res in peak_results])
    tot_lo = np.array([np.sum(res["nevt_bins"]) if "nevt_bins" in res and res["nevt_bins"] is not None else 0 for res in low_results])
    valid_evt_mask = ((tot_hi + tot_lo) > 0)
    mu_noweight_hi = np.array([res["mu_noweight"] for res in peak_results])
    mu_noweight_hi_err = np.array([res["mu_noweight_err"] for res in peak_results])
    mu_noweight_lo = np.array([res["mu_noweight"] for res in low_results])
    mu_noweight_lo_err = np.array([res["mu_noweight_err"] for res in low_results])
    mu_noweight_combined = np.full_like(mu_noweight_hi, np.nan)
    numerator_combined = np.nan_to_num(tot_hi * mu_noweight_hi) + np.nan_to_num(tot_lo * mu_noweight_lo)
    denominator_combined = tot_hi + tot_lo
    mu_noweight_combined[valid_evt_mask] = numerator_combined[valid_evt_mask] / denominator_combined[valid_evt_mask]

    eplot = np.linspace(min(energies), max(energies), 500)
    mu_model_orig   = compute_model(eplot, aa=-0.28, bb=0.2, cc=0.21, dd=1./24.)
    mu_model_better = compute_model(eplot, aa=-0.28, bb=0.2, cc=0.21, dd=1./18.5)

    with PdfPages(filename) as pdf:
        fig1, ax1 = plt.subplots();
        ax1.errorbar(energies, mu_noweight_hi, yerr=mu_noweight_hi_err, c='deeppink', fmt='.', capsize=3, label="Peak PI")
        ax1.errorbar(energies, mu_noweight_lo, yerr=mu_noweight_lo_err, c='cornflowerblue', fmt='s', markersize=3, capsize=3, label="Tail PI")
        ax1.plot(energies, mu_noweight_combined, 'd', markersize=3, c='blueviolet', label="All PI")
        ax1.plot(eplot, mu_model_better, 'k', label="Peak Only Model", zorder=10)
        ax1.plot(eplot, mu_model_orig, 'k--', label="All PI Model (Di Marco+)", zorder=9)
        ax1.set(xlabel="Energy (keV)", ylabel=r"$\mu$", title=f"IXPE Simulations {du_label}"); ax1.legend()
        pdf.savefig(fig1); plt.close(fig1)

        a_ref, b_ref = 0.05, 0.8; a_line_ref = np.linspace(0,1,200); mu_line_ref = a_ref + b_ref*a_line_ref
        norm = plt.Normalize(vmin=np.min(energies), vmax=np.max(energies))
        fig2, ax2 = plt.subplots();
        for E_val, res_dict in zip(energies, peak_results):
            mask = res_dict["nevt_bins"] > 100
            ax2.plot(res_dict["alpha_bins"][mask], res_dict["mu_bins"][mask], color=plt.cm.rainbow_r(norm(E_val)), lw=1)
        ax2.plot(a_line_ref, mu_line_ref, 'k--', linewidth=3, label="Di Marco et al.")
        ax2.set(title="Peak PI: μ vs α", xlabel="α", ylabel="μ"); ax2.legend()
        fig2.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="rainbow_r"), ax=ax2, label="Energy (keV)")
        plt.tight_layout(); pdf.savefig(fig2); plt.close(fig2)

        fig3, ax3 = plt.subplots()
        for E_val, res_dict in zip(energies, low_results):
            mask = res_dict["nevt_bins"] > 100
            ax3.plot(res_dict["alpha_bins"][mask], res_dict["mu_bins"][mask], color=plt.cm.rainbow_r(norm(E_val)), lw=1)
        ax3.plot(a_line_ref, mu_line_ref, 'k--', linewidth=3, label="Di Marco et al.")
        ax3.set(title="Tail PI: μ vs α", xlabel="α", ylabel="μ"); ax3.legend()
        fig3.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="rainbow_r"), ax=ax3, label="Energy (keV)")
        plt.tight_layout(); pdf.savefig(fig3); plt.close(fig3)
        
        fig4, ax4 = plt.subplots()
        a_model_linear, b_model_linear = 0.05, 0.8
        for E_val, res_dict in zip(energies, peak_results):
            mask = res_dict["nevt_bins"] > 100
            mu_improvement = res_dict["mu_bins"] - (a_model_linear + b_model_linear * res_dict["alpha_bins"])
            ax4.plot(res_dict["alpha_bins"][mask], mu_improvement[mask], color=plt.cm.rainbow_r(norm(E_val)), linewidth=1)
        ax4.axhline(0, color='k', linestyle='--', linewidth=3)
        ax4.set(title="Peak PI: Model Improvement", xlabel="α", ylabel="μ − model (linear)")
        fig4.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="rainbow_r"), ax=ax4, label="Energy (keV)")
        plt.tight_layout(); pdf.savefig(fig4); plt.close(fig4)

        fig4b, ax4b = plt.subplots()
        series_plotted = 0
        for E_val, res_dict in zip(energies, low_results):
            centers = res_dict.get("alpha_pi_low_centers")
            means = res_dict.get("alpha_pi_low_mean")
            if centers is None or means is None:
                continue
            centers = np.asarray(centers)
            means = np.asarray(means)
            counts = res_dict.get("alpha_pi_low_counts")
            if counts is None:
                mask = np.isfinite(means)
            else:
                mask = (np.asarray(counts) > 0) & np.isfinite(means)
            if np.any(mask):
                ax4b.plot(centers[mask], means[mask], color=plt.cm.rainbow_r(norm(E_val)), lw=1)
                series_plotted += 1
        if series_plotted == 0:
            print("   -> Tail PI alpha vs PI bin: no valid bins to plot.")
        else:
            ax4b.set(title="Tail PI: mean alpha vs PI bin", xlabel="PI bin center", ylabel="Mean alpha")
            fig4b.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="rainbow_r"), ax=ax4b, label="Energy (keV)")
            plt.tight_layout(); pdf.savefig(fig4b)
        plt.close(fig4b)

        # Helper variables
        n_alpha_bins = len(peak_results[0]["alpha_bins"])
        alpha_bin_centers = peak_results[0]["alpha_bins"]
        d_alpha = 1.0 / n_alpha_bins

        labels = [fr"${center-d_alpha/2.0:.2f} \leq \alpha < {center+d_alpha/2.0:.2f}$" for center in alpha_bin_centers]
        colors = plt.cm.viridis(np.linspace(0, 1, n_alpha_bins))

        # We will normalize so the total stack height is 1.0
        stack_data = [[] for _ in range(2 * n_alpha_bins)]
        energies_for_stackplot = []
        boundary_line = []  # To draw the line between Low and Peak
        
        for E_val, res_p, res_l in zip(energies, peak_results, low_results):
            n_peak = res_p["nevt_bins"]
            n_low  = res_l["nevt_bins"]
            
            tot_peak = np.sum(n_peak)
            tot_low  = np.sum(n_low)
            total = tot_peak + tot_low
            
            if total > 0:
                energies_for_stackplot.append(E_val)
                
                # Fractions of the TOTAL for Low PI (Bottom half)
                fracs_low = n_low / total
                for i in range(n_alpha_bins):
                    stack_data[i].append(fracs_low[i])
                    
                # Fractions of the TOTAL for Peak PI (Top half)
                fracs_peak = n_peak / total
                for i in range(n_alpha_bins):
                    # stack_data index shifted by n_alpha_bins
                    stack_data[n_alpha_bins + i].append(fracs_peak[i])
                
                # The boundary line is the total fraction of Low PI events
                boundary_line.append(tot_low / total)

        if energies_for_stackplot:
            fig5, ax5 = plt.subplots(figsize=(12, 7))
            
            # We recycle the 'colors' list so both blocks look like full gradients.
            full_colors = list(colors) + list(colors)
            
            # We only want 1 set of labels for the legend, so we use labels for first N, then None
            full_labels = labels + [None] * n_alpha_bins
            
            ax5.stackplot(energies_for_stackplot, stack_data, labels=full_labels, colors=full_colors)
            
            # Plot the Boundary Line
            ax5.plot(energies_for_stackplot, boundary_line, color='white', linewidth=3, linestyle='-')
            ax5.plot(energies_for_stackplot, boundary_line, color='black', linewidth=1.5, linestyle='--')
            
            # Add Text Annotations to clarify regions using 'pe' for path effects
            mid_energy = (min(energies) + max(energies)) / 2
            ax5.text(7, 0.09, "Tail PI", ha='center', va='center',
                     fontsize=12, fontweight='bold', color='white',  path_effects=[pe.withStroke(linewidth=3, foreground="black")])
            ax5.text(mid_energy, 0.9, "Peak PI", ha='center', va='center',
                     fontsize=12, fontweight='bold', color='white', path_effects=[pe.withStroke(linewidth=3, foreground="black")])

            ax5.set(title="Alpha Fraction Distribution (Split by PI Selection)",
                    xlabel="Energy (keV)",
                    ylabel="Fraction of Total Events (stacked)",
                    ylim=(0, 1),
                    xlim=(min(energies), max(energies)))
            
            # Legend (only shows the alpha bins once)
            ax5.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize='small', title="Alpha Bins")
            fig5.tight_layout(rect=[0, 0, 0.8, 1])
            pdf.savefig(fig5); plt.close(fig5)

        print("   -> Fitting μ(E) per alpha bin: one formula for every bin, and a spline per bin...")
        if fit_energies is None:
            fit_energies, fit_peak_results, fit_low_results = energies_list, peak_results_list, low_results_list
        fit_keep = [
            i for i, (p, l, e) in enumerate(zip(fit_peak_results, fit_low_results, fit_energies))
            if result_is_valid(p) and result_is_valid(l) and np.isfinite(e)
        ]
        fit_keep = sorted(fit_keep, key=lambda i: fit_energies[i])
        e_fit = np.array([fit_energies[i] for i in fit_keep], dtype=float)
        bands = {}
        for key, results in [("peak", fit_peak_results), ("low", fit_low_results)]:
            mu_grid = np.array([results[i]["mu_bins"] for i in fit_keep], dtype=float)
            err_grid = np.array([results[i]["mu_bins_err"] for i in fit_keep], dtype=float)
            fit = fit_alpha_formula(e_fit, alpha_bin_centers, mu_grid, err_grid, FORMULA_FORMS[key])
            bands[key] = dict(mu=mu_grid, err=err_grid, fit=fit,
                              splines=fit_mu_splines(e_fit, mu_grid, err_grid, SPLINE_SMOOTHING[key]))
            print(f"      {'Peak' if key == 'peak' else 'Tail'} PI formula: {fit['n_params']} params"
                  f"{formula_fixed_note(fit['form'])}, chi2/dof = {fit['chi2_dof']:.2f} "
                  f"({e_fit.min():g}-{e_fit.max():g} keV)")

        e_fit_plot = np.linspace(energies.min(), energies.max(), 300)
        curve_styles = [("peak", "Peak PI", "deeppink", "-", 2), ("low", "Tail PI", "cornflowerblue", "--", 1.5)]
        for i in range(n_alpha_bins):
            alpha_low, alpha_high = alpha_bin_centers[i] - d_alpha/2.0, alpha_bin_centers[i] + d_alpha/2.0
            mu_peak_slice = np.array([res['mu_bins'][i] for res in peak_results])
            mu_err_peak_slice = np.array([res['mu_bins_err'][i] for res in peak_results])
            mu_low_slice = np.array([res['mu_bins'][i] for res in low_results])
            mu_err_low_slice = np.array([res['mu_bins_err'][i] for res in low_results])

            fig_bin, ax_bin = plt.subplots()
            ax_bin.errorbar(energies, mu_peak_slice, yerr=mu_err_peak_slice, c='deeppink', fmt='.', capsize=3, label="Peak PI")
            ax_bin.errorbar(energies, mu_low_slice, yerr=mu_err_low_slice, c='cornflowerblue', fmt='s', markersize=3, capsize=3, label="Tail PI")

            # Spline: wide translucent band under the data, over the bin's data range only.
            # Formula: black on top, solid where the bin has data, faint where it extrapolates.
            for key, name, color, ls, lw in curve_styles:
                band = bands[key]
                has_data = np.isfinite(band["mu"][:, i]) & (band["err"][:, i] > 0)
                if not has_data.any():
                    continue
                covered = (e_fit_plot >= e_fit[has_data].min()) & (e_fit_plot <= e_fit[has_data].max())
                if band["splines"][i] is not None:
                    ax_bin.plot(e_fit_plot[covered], spline_mu(band["splines"][i], e_fit_plot[covered]),
                                color=color, lw=6, alpha=0.35, solid_capstyle='round', zorder=1, label=f"spline ({name})")
                curve = alpha_formula_mu(band["fit"]["x"], e_fit_plot, alpha_bin_centers[i], band["fit"]["form"])
                ax_bin.plot(e_fit_plot, curve, color='k', ls=ls, lw=lw, alpha=0.25, zorder=3)
                ax_bin.plot(e_fit_plot[covered], curve[covered], color='k', ls=ls, lw=lw, zorder=3, label=f"formula ({name})")

            ax_bin.set(xlabel="Energy (keV)", ylabel=r"$\mu$", title=fr"Modulation vs. Energy for ${alpha_low:.2f} \leq \alpha < {alpha_high:.2f}$")
            ax_bin.legend(fontsize='small'); ax_bin.grid(True, linestyle='--', alpha=0.6); ax_bin.set_ylim(-0.15, 1.05)
            pdf.savefig(fig_bin); plt.close(fig_bin)

        print("   -> Generating formula parameter plots...")
        alpha_fine = np.linspace(0.0, 1.0, 200)
        e_shape = np.linspace(1.0, 8.0, 400)
        check_energies = [2.5, 3.0, 4.0, 6.0, 8.0]
        e_norm = plt.Normalize(vmin=2.0, vmax=8.0)
        for key, name, color, _, _ in curve_styles:
            fit = bands[key]["fit"]
            moving_pk = fit["form"]["moving_pk"]
            x, errors = fit["x"], np.sqrt(np.diag(fit["cov"]))
            fixed = fit["form"].get("fixed", {})
            sigma_note = " (fixed)" if "sigma" in fixed else ""
            fig_par = plt.figure(figsize=(12, 15), constrained_layout=True)
            grid = fig_par.add_gridspec(3, 2)
            fig_par.suptitle(f"Formula for {name}:  μ(E, α) = T(E) · [ m(α) + s(α)·(E − 6 keV) + b(α)·B(E) ]\n"
                             f"{fit['n_params']} parameters{formula_fixed_note(fit['form'])}, "
                             f"χ²/dof = {fit['chi2_dof']:.2f}", fontsize=15)

            # The energy shape: turn-on T(E) and bump shape B(E), both between 0 and 1
            ax = fig_par.add_subplot(grid[0, 0])
            ax.plot(e_shape, turn_on(e_shape, x[0], x[1]), color='0.3', lw=2,
                    label=f"turn-on T(E): halfway at E_on = {x[0]:.2f} ± {errors[0]:.2f} keV,\nwidth w_on = {x[1]:.2f} ± {errors[1]:.2f} keV")
            if moving_pk:
                for a_val, ls in [(0.05, ':'), (0.5, '-'), (0.95, '--')]:
                    e_pk = max(x[2] + x[4] * (a_val - 0.5), 0.1)
                    ax.plot(e_shape, lognormal_bump(e_shape, e_pk, x[3]), color=color, lw=2, ls=ls,
                            label=f"bump shape B(E) at α = {a_val:.2f}: peak at {e_pk:.2f} keV")
                ax.set_title(f"Energy shape: bump width σ = {x[3]:.2f}{sigma_note};\nbump energy moves {x[4]:+.2f} keV per unit α")
            else:
                ax.plot(e_shape, lognormal_bump(e_shape, x[2], x[3]), color=color, lw=2,
                        label=f"bump shape B(E): peak at E_pk = {x[2]:.2f} ± {errors[2]:.2f} keV,\nwidth σ = {x[3]:.2f} ± {errors[3]:.2f} (in ln E)")
                ax.set_title("Energy shape: the same for every α bin")
            ax.set(xlabel="Energy (keV)", ylabel="0 to 1", ylim=(0, 1.35))
            ax.legend(fontsize='small', loc='upper right'); ax.grid(True, ls=':')

            # The three heights, each a smooth function of alpha
            height_panels = [(grid[0, 1], "m", "Plateau m(α): the level μ settles to (μ at 6 keV)", "m"),
                             (grid[1, 0], "b", "Bump height b(α): extra μ at the bump peak", "b"),
                             (grid[1, 1], "s", "Slope s(α): tilt of the plateau around 6 keV", "s (per keV)")]
            for pos, which, title, ylabel in height_panels:
                ax = fig_par.add_subplot(pos)
                if which == "s" and fit["form"]["s_degree"] == 0:
                    title = "Slope s: tilt of the plateau around 6 keV (one constant for every α)"
                if which == "s" and all(f"s{k}" in fixed for k in range(fit["form"]["s_degree"] + 1)):
                    title = "Slope s: held fixed for this PI selection (no tilt)"
                fine, fine_err = alpha_formula_height(fit, alpha_fine, which)
                value, _ = alpha_formula_height(fit, alpha_bin_centers, which)
                ax.fill_between(alpha_fine, fine - fine_err, fine + fine_err, color=color, alpha=0.2, lw=0, label="±1σ")
                ax.plot(alpha_fine, fine, color=color, lw=2, label="formula")
                ax.plot(alpha_bin_centers, value, 'o', color=color, label="value at each α bin")
                if key == "low" and which == "b":
                    span = max(value.max() - value.min(), 0.1)
                    ax.set_ylim(value.min() - span, value.max() + span)
                    if fine_err.max() > span:
                        title += "\n(errors run off this axis: not determined for the tail)"
                ax.axhline(0, color='0.5', lw=0.8)
                ax.set(title=title, xlabel="α", ylabel=ylabel, xlim=(0, 1))
                ax.legend(fontsize='small'); ax.grid(True, ls=':')

            # Check: what the formula gives, mu against alpha at fixed energies, over the data
            ax = fig_par.add_subplot(grid[2, :])
            for e_val in check_energies:
                c = plt.cm.rainbow_r(e_norm(e_val))
                k = int(np.argmin(np.abs(e_fit - e_val)))
                ok = np.isfinite(bands[key]["mu"][k]) & (bands[key]["err"][k] > 0)
                curve = alpha_formula_mu(x, np.full_like(alpha_fine, e_fit[k]), alpha_fine, fit["form"])
                ax.plot(alpha_fine, curve, color=c, lw=1, alpha=0.3)
                if ok.any():
                    inside = alpha_fine <= alpha_bin_centers[ok].max() + d_alpha / 2
                    ax.plot(alpha_fine[inside], curve[inside], color=c, lw=2, label=f"{e_fit[k]:g} keV")
                    ax.errorbar(alpha_bin_centers[ok], bands[key]["mu"][k, ok], yerr=bands[key]["err"][k, ok],
                                fmt='o', color=c, capsize=3, ms=4)
            ax.set(title="Check: μ against α at fixed energies (lines = formula, faint where there is no data; points = data)",
                   xlabel="α", ylabel=r"$\mu$", xlim=(0, 1), ylim=(-0.15, 1.05))
            ax.legend(title="Energy", fontsize='small'); ax.grid(True, ls=':')

            if key == "low":
                fig_par.text(0.5, -0.01, "Tail PI has few events below ~3 keV, so its turn-on and bump trade off: the μ(E) curves "
                             "are well determined, but the individual shape parameters are not physically meaningful.",
                             ha='center', fontsize=10, color='0.3')
            pdf.savefig(fig_par, bbox_inches='tight'); plt.close(fig_par)

    print(f"Summary plots saved to '{filename}'.")


def generate_tail_pi_subbin_mu_pdf(energies_list, low_results_list, du_label, filename):
    """Create a PDF showing Tail PI mu(E), counts, and compact heatmap summaries."""
    valid_indices = [
        i for i, (res, energy) in enumerate(zip(low_results_list, energies_list))
        if (
            res is not None and
            np.isfinite(energy) and
            "tail_pi_mu_grid" in res and
            "tail_pi_mu_err_grid" in res and
            "tail_pi_nevt_grid" in res and
            "tail_pi_edges" in res and
            "tail_pi_centers" in res
        )
    ]
    if not valid_indices:
        print("Tail PI sub-bin PDF skipped: no cached low-PI sub-bin grids found.")
        return

    energies = np.array([energies_list[i] for i in valid_indices], dtype=float)
    low_results = [low_results_list[i] for i in valid_indices]
    order = np.argsort(energies)
    energies = energies[order]
    low_results = [low_results[i] for i in order]
    first = low_results[0]
    alpha_bin_centers = np.asarray(first.get("tail_pi_alpha_bins", first["alpha_bins"]), dtype=float)
    n_tail_pi_bins = len(np.asarray(first["tail_pi_centers"], dtype=float))
    n_alpha_bins = len(alpha_bin_centers)
    d_alpha = 1.0 / n_alpha_bins
    min_events = int(first.get("tail_pi_min_events", 100))
    alpha_edges = np.linspace(0.0, 1.0, n_alpha_bins + 1)
    energy_edges = centers_to_edges(energies)

    mu_cube = np.full((len(low_results), n_tail_pi_bins, n_alpha_bins), np.nan)
    err_cube = np.full_like(mu_cube, np.nan)
    count_cube = np.zeros((len(low_results), n_tail_pi_bins, n_alpha_bins), dtype=float)
    full_count_grid = np.zeros((len(low_results), n_alpha_bins), dtype=float)

    for energy_idx, res in enumerate(low_results):
        mu_grid = np.asarray(res.get("tail_pi_mu_grid", []), dtype=float)
        err_grid = np.asarray(res.get("tail_pi_mu_err_grid", []), dtype=float)
        count_grid = np.asarray(res.get("tail_pi_nevt_grid", []), dtype=float)
        if mu_grid.shape == (n_tail_pi_bins, n_alpha_bins):
            mu_cube[energy_idx] = mu_grid
        if err_grid.shape == (n_tail_pi_bins, n_alpha_bins):
            err_cube[energy_idx] = err_grid
        if count_grid.shape == (n_tail_pi_bins, n_alpha_bins):
            count_cube[energy_idx] = count_grid
        nevt_bins = np.asarray(res.get("nevt_bins", []), dtype=float)
        if nevt_bins.shape == (n_alpha_bins,):
            full_count_grid[energy_idx] = nevt_bins

    print(f"Generating Tail PI sub-bin modulation PDF in '{filename}'...")

    with PdfPages(filename) as pdf:
        base_colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]
        colors = base_colors[:n_tail_pi_bins]
        markers = ["o", "s", "^", "D", "v", "P"][:n_tail_pi_bins]
        unique_energies = np.unique(energies[np.isfinite(energies)])
        if len(unique_energies) > 1:
            energy_step = np.nanmedian(np.diff(unique_energies))
        else:
            energy_step = 0.1
        offsets = (np.arange(n_tail_pi_bins) - (n_tail_pi_bins - 1) / 2.0) * 0.10 * energy_step

        for alpha_idx in range(n_alpha_bins):
            alpha_low = alpha_bin_centers[alpha_idx] - d_alpha / 2.0
            alpha_high = alpha_bin_centers[alpha_idx] + d_alpha / 2.0
            fig, (ax, ax_counts) = plt.subplots(
                2,
                1,
                figsize=(11, 8.4),
                sharex=True,
                gridspec_kw={"height_ratios": [3.2, 1.0], "hspace": 0.08},
            )

            for pi_idx in range(n_tail_pi_bins):
                mu_vals = mu_cube[:, pi_idx, alpha_idx]
                err_vals = err_cube[:, pi_idx, alpha_idx]
                count_vals = count_cube[:, pi_idx, alpha_idx]
                valid = (
                    np.isfinite(mu_vals) &
                    np.isfinite(err_vals) &
                    (err_vals > 0) &
                    (count_vals >= min_events)
                )
                label = tail_pi_bin_label(pi_idx, n_tail_pi_bins)
                if np.any(valid):
                    ax.errorbar(
                        energies[valid] + offsets[pi_idx],
                        mu_vals[valid],
                        yerr=err_vals[valid],
                        color=colors[pi_idx],
                        fmt=markers[pi_idx],
                        markersize=4.0,
                        capsize=2.5,
                        elinewidth=1.0,
                        lw=1.0,
                        alpha=0.9,
                        label=label,
                    )

                count_valid = np.isfinite(count_vals) & (count_vals > 0)
                if np.any(count_valid):
                    ax_counts.plot(
                        energies[count_valid] + offsets[pi_idx],
                        count_vals[count_valid],
                        color=colors[pi_idx],
                        marker=markers[pi_idx],
                        markersize=3.0,
                        lw=0.9,
                        alpha=0.8,
                    )

            full_mu_vals = np.array([
                res["mu_bins"][alpha_idx]
                if len(np.asarray(res.get("mu_bins", []))) == n_alpha_bins
                else np.nan
                for res in low_results
            ], dtype=float)
            full_err_vals = np.array([
                res["mu_bins_err"][alpha_idx]
                if len(np.asarray(res.get("mu_bins_err", []))) == n_alpha_bins
                else np.nan
                for res in low_results
            ], dtype=float)
            full_valid = np.isfinite(full_mu_vals) & np.isfinite(full_err_vals) & (full_err_vals > 0)
            if np.any(full_valid):
                ax.plot(
                    energies[full_valid],
                    full_mu_vals[full_valid],
                    color="black",
                    linestyle="-",
                    lw=1.8,
                    alpha=0.9,
                    label="Full low PI: [1, peak_lo(E)]",
                    zorder=10,
                )

            ax.set(
                title=fr"Tail PI sub-bins: $\mu(E)$ for ${alpha_low:.2f} \leq \alpha < {alpha_high:.2f}$ ({du_label})",
                ylabel=r"$\mu$",
                ylim=(-0.15, 1.05),
            )
            ax_counts.axhline(min_events, color="0.35", linestyle="--", lw=0.9)
            ax_counts.text(
                0.995,
                min_events,
                f" N={min_events}",
                transform=ax_counts.get_yaxis_transform(),
                va="center",
                ha="right",
                fontsize=8,
                color="0.25",
                backgroundcolor="white",
            )
            ax_counts.set(
                xlabel="Energy (keV)",
                ylabel="Events",
                yscale="log",
            )
            ax_counts.set_xlim(np.nanmin(energies) - 0.2, np.nanmax(energies) + 0.2)
            ax.grid(True, linestyle=':', alpha=0.65)
            ax_counts.grid(True, linestyle=':', alpha=0.55)
            ax.legend(loc="upper left", fontsize=9, frameon=True)
            fig.text(
                0.5,
                0.02,
                f"Definition: for each true-energy point, low PI is PI=[1, peak_lo(E)]. "
                f"Pk(E)=1 + k/{n_tail_pi_bins}*(peak_lo(E)-1). "
                f"Mu points require N >= {min_events}; lower panel shows sub-bin event counts.",
                ha="center",
                fontsize=8.5,
            )
            fig.tight_layout(rect=[0, 0.05, 1, 1])
            pdf.savefig(fig)
            plt.close(fig)

        ncols = min(2, n_tail_pi_bins)
        nrows = int(np.ceil(n_tail_pi_bins / ncols))

        fig_mu = plt.figure(figsize=(12.5, 3.6 * nrows + 1.2), constrained_layout=True)
        gs_mu = fig_mu.add_gridspec(
            nrows,
            ncols + 1,
            width_ratios=[1.0] * ncols + [0.045],
            wspace=0.08,
            hspace=0.22,
        )
        axes_mu = np.empty((nrows, ncols), dtype=object)
        cax_mu = fig_mu.add_subplot(gs_mu[:, -1])
        cmap_mu = plt.get_cmap("viridis").copy()
        cmap_mu.set_bad("#d9d9d9")
        mappable_mu = None
        for pi_idx in range(nrows * ncols):
            row = pi_idx // ncols
            col = pi_idx % ncols
            ax_hm = fig_mu.add_subplot(
                gs_mu[row, col],
                sharex=axes_mu[0, 0] if pi_idx else None,
                sharey=axes_mu[0, 0] if pi_idx else None,
            )
            axes_mu[row, col] = ax_hm
            if pi_idx >= n_tail_pi_bins:
                ax_hm.axis("off")
                continue
            data = mu_cube[:, pi_idx, :].T
            err = err_cube[:, pi_idx, :].T
            counts = count_cube[:, pi_idx, :].T
            mask = (~np.isfinite(data)) | (~np.isfinite(err)) | (err <= 0) | (counts < min_events)
            data_masked = np.ma.masked_where(mask, data)
            mappable_mu = ax_hm.pcolormesh(
                energy_edges,
                alpha_edges,
                data_masked,
                shading="auto",
                cmap=cmap_mu,
                vmin=0.0,
                vmax=1.0,
                linewidth=0,
                edgecolors="none",
                rasterized=True,
            )
            ax_hm.set_title(tail_pi_bin_label(pi_idx, n_tail_pi_bins), fontsize=10)
            if col == 0:
                ax_hm.set_ylabel(r"$\alpha$")
            else:
                ax_hm.tick_params(labelleft=False)
            if row == nrows - 1:
                ax_hm.set_xlabel("Energy (keV)")
            else:
                ax_hm.tick_params(labelbottom=False)
            ax_hm.set_xlim(np.nanmin(energies), np.nanmax(energies))
            ax_hm.set_ylim(0.0, 1.0)
            ax_hm.grid(False)
        fig_mu.suptitle(f"Tail PI sub-bin projected modulation heatmaps ({du_label})", fontsize=14)
        if mappable_mu is not None:
            fig_mu.colorbar(mappable_mu, cax=cax_mu, label=r"$\mu$")
        else:
            cax_mu.axis("off")
        fig_mu.text(
            0.5,
            0.01,
            f"Gray cells have no valid fit or N < {min_events}. Each panel uses the same full-low-PI phase convention as the line plots.",
            ha="center",
            fontsize=8.5,
        )
        pdf.savefig(fig_mu)
        plt.close(fig_mu)

        fig_frac = plt.figure(figsize=(12.5, 3.6 * nrows + 1.2), constrained_layout=True)
        gs_frac = fig_frac.add_gridspec(
            nrows,
            ncols + 1,
            width_ratios=[1.0] * ncols + [0.045],
            wspace=0.08,
            hspace=0.22,
        )
        axes_frac = np.empty((nrows, ncols), dtype=object)
        cax_frac = fig_frac.add_subplot(gs_frac[:, -1])
        cmap_frac = plt.get_cmap("Blues").copy()
        cmap_frac.set_bad("#d9d9d9")
        mappable_frac = None
        with np.errstate(divide="ignore", invalid="ignore"):
            fraction_cube = count_cube / full_count_grid[:, np.newaxis, :]
        for pi_idx in range(nrows * ncols):
            row = pi_idx // ncols
            col = pi_idx % ncols
            ax_hm = fig_frac.add_subplot(
                gs_frac[row, col],
                sharex=axes_frac[0, 0] if pi_idx else None,
                sharey=axes_frac[0, 0] if pi_idx else None,
            )
            axes_frac[row, col] = ax_hm
            if pi_idx >= n_tail_pi_bins:
                ax_hm.axis("off")
                continue
            frac = fraction_cube[:, pi_idx, :].T
            frac_masked = np.ma.masked_where(~np.isfinite(frac), frac)
            mappable_frac = ax_hm.pcolormesh(
                energy_edges,
                alpha_edges,
                frac_masked,
                shading="auto",
                cmap=cmap_frac,
                vmin=0.0,
                vmax=1.0,
                linewidth=0,
                edgecolors="none",
                rasterized=True,
            )
            ax_hm.set_title(tail_pi_bin_label(pi_idx, n_tail_pi_bins), fontsize=10)
            if col == 0:
                ax_hm.set_ylabel(r"$\alpha$")
            else:
                ax_hm.tick_params(labelleft=False)
            if row == nrows - 1:
                ax_hm.set_xlabel("Energy (keV)")
            else:
                ax_hm.tick_params(labelbottom=False)
            ax_hm.set_xlim(np.nanmin(energies), np.nanmax(energies))
            ax_hm.set_ylim(0.0, 1.0)
            ax_hm.grid(False)
        fig_frac.suptitle(f"Tail PI sub-bin event fraction heatmaps ({du_label})", fontsize=14)
        if mappable_frac is not None:
            fig_frac.colorbar(mappable_frac, cax=cax_frac, label="Fraction of full low-PI events")
        else:
            cax_frac.axis("off")
        fig_frac.text(
            0.5,
            0.01,
            "Fraction is N(sub-bin) / N(full low PI) within the same energy and alpha bin.",
            ha="center",
            fontsize=8.5,
        )
        pdf.savefig(fig_frac)
        plt.close(fig_frac)

    print(f"Tail PI sub-bin modulation PDF saved to '{filename}'.")


# %% [code cell 6]

def tail_pi_bin_label(pi_idx, n_tail_pi_bins):
    """Human-readable label for a fractional low-PI sub-bin."""
    if pi_idx == 0:
        return "PI [1, P1(E)]"
    if pi_idx == n_tail_pi_bins - 1:
        return f"PI [P{pi_idx}(E), peak_lo(E)]"
    return f"PI [P{pi_idx}(E), P{pi_idx + 1}(E)]"


def centers_to_edges(centers):
    """Convert sorted bin centers to plot edges for pcolormesh."""
    centers = np.asarray(centers, dtype=float)
    if centers.size == 0:
        return np.array([])
    if centers.size == 1:
        return np.array([centers[0] - 0.05, centers[0] + 0.05])
    mids = 0.5 * (centers[:-1] + centers[1:])
    first = centers[0] - (mids[0] - centers[0])
    last = centers[-1] + (centers[-1] - mids[-1])
    return np.concatenate([[first], mids, [last]])


def summarize_tail_alpha(outputs_low, pi_low, alpha_low, non_lo, non_hi, n_tail_pi_bins=TAIL_PI_SUBBINS):
    """Add tail-PI alpha summaries used by downstream plots."""
    low_pi_centers, low_pi_alpha_mean, low_pi_counts = summarize_alpha_vs_pi_bins(
        pi_low, alpha_low, non_lo, non_hi, n_bins=n_tail_pi_bins
    )
    outputs_low["alpha_pi_low_centers"] = low_pi_centers
    outputs_low["alpha_pi_low_mean"] = low_pi_alpha_mean
    outputs_low["alpha_pi_low_counts"] = low_pi_counts

    alpha_edges = np.linspace(0, 1.0, 21)
    tail_pi_edges = np.linspace(non_lo, non_hi, n_tail_pi_bins + 1)
    tail_hist = np.zeros((n_tail_pi_bins, len(alpha_edges) - 1), dtype=float)
    tail_median = np.full(n_tail_pi_bins, np.nan)
    tail_q1 = np.full(n_tail_pi_bins, np.nan)
    tail_q3 = np.full(n_tail_pi_bins, np.nan)

    for i in range(n_tail_pi_bins):
        sel = (pi_low >= tail_pi_edges[i]) & (pi_low < tail_pi_edges[i + 1])
        if np.any(sel):
            tail_hist[i], _ = np.histogram(alpha_low[sel], bins=alpha_edges)
            tail_median[i] = np.nanmedian(alpha_low[sel])
            tail_q1[i] = np.nanpercentile(alpha_low[sel], 25)
            tail_q3[i] = np.nanpercentile(alpha_low[sel], 75)

    outputs_low["alpha_pi_tail_hist"] = tail_hist
    outputs_low["alpha_pi_tail_edges"] = alpha_edges
    outputs_low["alpha_pi_tail_pi_edges"] = tail_pi_edges
    outputs_low["alpha_pi_tail_median"] = tail_median
    outputs_low["alpha_pi_tail_q1"] = tail_q1
    outputs_low["alpha_pi_tail_q3"] = tail_q3


def summarize_tail_pi_modulation(outputs_low, pi_low, alpha_low, phi_low, non_lo, non_hi,
                                 nalpha=10, n_tail_pi_bins=TAIL_PI_SUBBINS, ref_angle=None):
    """Add low-PI sub-bin modulation grids used by the Tail PI detail PDF (measured along ref_angle if given)."""
    min_events = 100
    pi_edges, pi_centers, alpha_centers, mu_grid, mu_err_grid, nevt_grid = fit_tail_pi_alpha_grid(
        pi_low,
        alpha_low,
        phi_low,
        non_lo,
        non_hi,
        nalpha=nalpha,
        n_pi_bins=n_tail_pi_bins,
        min_events=min_events,
        ref_angle=ref_angle,
    )
    outputs_low["tail_pi_edges"] = pi_edges
    outputs_low["tail_pi_centers"] = pi_centers
    outputs_low["tail_pi_alpha_bins"] = alpha_centers
    outputs_low["tail_pi_mu_grid"] = mu_grid
    outputs_low["tail_pi_mu_err_grid"] = mu_err_grid
    outputs_low["tail_pi_nevt_grid"] = nevt_grid
    outputs_low["tail_pi_min_events"] = min_events
    outputs_low["tail_pi_n_subbins"] = n_tail_pi_bins


def describe_selection(selection_label, fits_files):
    """Print a compact summary of a dataset selection."""
    energies = sorted({
        parse_energy(fname) for fname in fits_files
        if not np.isnan(parse_energy(fname))
    })
    if energies:
        print(
            f"{selection_label}: {len(fits_files)} FITS files across "
            f"{len(energies)} energies ({energies[0]:.2f}-{energies[-1]:.2f} keV)"
        )
    else:
        print(f"{selection_label}: {len(fits_files)} FITS files, no parseable energies found")


# Settings that change what the per-energy fit caches hold. Every cache stores them; a cache written with other
# settings (or before this check existed) is moved to <cache dir>/old/ and recomputed, never silently reused.
CACHE_SETTINGS = {"gain_adc_per_kev": GAIN_ADC_PER_KEV, "pi_channel_kev": PI_CHANNEL_KEV, "tail_mu_angle": "photopeak"}


def cache_settings_match(outputs):
    """True if a loaded cache dict was written with the current CACHE_SETTINGS."""
    stored = outputs.get("cache_settings")
    try:
        return stored is not None and json.loads(str(stored)) == CACHE_SETTINGS
    except ValueError:
        return False


def process_selection(dataset_root, dataset_name, du_specifier, working_dir, plot_output_dir,
                      force_recompute=False, generate_individual_plots=True):
    """Process one dataset/DU selection end to end."""
    selection_label, fits_files = list_sim_fits(
        dataset_root, du_specifier=du_specifier, dataset_name=dataset_name
    )

    print(f"\n--- Processing {selection_label} ---")
    if force_recompute:
        print("--- Caching is OFF (force_recompute = True) ---")

    if not fits_files:
        print(f"No FITS files found for {selection_label} in {dataset_root}. Skipping.")
        return False

    files_by_energy = defaultdict(list)
    for fname in fits_files:
        energy = parse_energy(fname)
        if not np.isnan(energy):
            files_by_energy[energy].append(fname)

    all_energies_found = sorted(files_by_energy.keys())
    if not all_energies_found:
        print(f"No parseable energies found for {selection_label}. Skipping.")
        return False

    print(f"Found {len(fits_files)} files. Processing {len(all_energies_found)} energy points.")

    cache_dir = working_dir / f'NewRMFsADP/fit-cache-{selection_label}'
    cache_dir.mkdir(parents=True, exist_ok=True)

    all_energies_for_selection = []
    all_peak_results_for_selection = []
    all_low_results_for_selection = []
    stats = {"cached": 0, "computed": 0, "stale": 0, "skipped": 0, "errors": 0}

    output_pdf_individual = plot_output_dir / f'process-all-sim-{selection_label}.pdf'
    pdf = None

    if generate_individual_plots:
        print(f"Individual plots: {output_pdf_individual}")
        pdf = PdfPages(output_pdf_individual)

    progress = tqdm(all_energies_found, desc=selection_label, unit="energy", dynamic_ncols=True)
    for e_kev_current_file in progress:
        base_name = f"sim-{e_kev_current_file*1000:05.0f}-{selection_label}"
        cache_path_peak = cache_dir / f"{base_name}-peak.npz"
        cache_path_low = cache_dir / f"{base_name}-low.npz"

        try:
            use_cache = cache_path_peak.exists() and cache_path_low.exists() and not force_recompute
            if use_cache:
                with np.load(cache_path_peak, allow_pickle=True) as data:
                    outputs_peak = {key: data[key].item() if data[key].ndim == 0 else data[key] for key in data}
                with np.load(cache_path_low, allow_pickle=True) as data:
                    outputs_low = {key: data[key].item() if data[key].ndim == 0 else data[key] for key in data}
                if not (cache_settings_match(outputs_peak) and cache_settings_match(outputs_low)):
                    # Written with other settings (e.g. the old 3000 ADC/keV gain): keep it in old/ and recompute.
                    stale_dir = cache_dir / "old"
                    stale_dir.mkdir(exist_ok=True)
                    for path in (cache_path_peak, cache_path_low):
                        path.replace(stale_dir / path.name)
                    if stats["stale"] == 0:
                        tqdm.write(f"{selection_label}: caches made with other settings are moved to {stale_dir} "
                                   "and recomputed")
                    stats["stale"] += 1
                    use_cache = False

            if use_cache:
                tail_pi_required_keys = {
                    "tail_pi_mu_grid",
                    "tail_pi_mu_err_grid",
                    "tail_pi_nevt_grid",
                    "tail_pi_edges",
                    "tail_pi_centers",
                }
                cached_tail_pi_bins = len(np.asarray(outputs_low.get("tail_pi_centers", [])))
                cached_tail_pi_version = int(outputs_low.get("tail_pi_n_subbins", cached_tail_pi_bins))
                tail_pi_cache_stale = (
                    not tail_pi_required_keys.issubset(outputs_low) or
                    cached_tail_pi_bins != TAIL_PI_SUBBINS or
                    cached_tail_pi_version != TAIL_PI_SUBBINS
                )
                if tail_pi_cache_stale:
                    current_files = files_by_energy[e_kev_current_file]
                    d = get_combined_data(
                        current_files,
                        log=lambda msg, e=e_kev_current_file: tqdm.write(f"{selection_label} {e:.2f} keV: {msg}")
                    )
                    if d is not None:
                        pi_full, _, _, _ = extract_common_data(d, 1, 374, bgflag=False)
                        if len(pi_full) > 0:
                            peak_lo, _ = find_pi_peak_band(pi_full, bin_width=1, min_prominence=0.1)
                            non_lo, non_hi = 1, peak_lo
                            pi_low, _, alpha_low, phi_low = extract_common_data(d, non_lo, non_hi, bgflag=False)
                            if tail_pi_cache_stale or "alpha_pi_low_centers" not in outputs_low:
                                summarize_tail_alpha(outputs_low, pi_low, alpha_low, non_lo, non_hi)
                            summarize_tail_pi_modulation(outputs_low, pi_low, alpha_low, phi_low, non_lo, non_hi,
                                                         ref_angle=outputs_peak.get("phase_angle"))
                            np.savez_compressed(cache_path_low, **outputs_low)
                elif "tail_pi_min_events" not in outputs_low:
                    outputs_low["tail_pi_min_events"] = 100
                    outputs_low["tail_pi_n_subbins"] = TAIL_PI_SUBBINS
                    np.savez_compressed(cache_path_low, **outputs_low)

                all_energies_for_selection.append(e_kev_current_file)
                all_peak_results_for_selection.append(outputs_peak)
                all_low_results_for_selection.append(outputs_low)
                stats["cached"] += 1
                progress.set_postfix_str(f"{e_kev_current_file:.2f} keV", refresh=False)
                continue

            current_files = files_by_energy[e_kev_current_file]
            d = get_combined_data(
                current_files,
                log=lambda msg, e=e_kev_current_file: tqdm.write(f"{selection_label} {e:.2f} keV: {msg}")
            )
            if d is None:
                stats["skipped"] += 1
                tqdm.write(f"{selection_label} {e_kev_current_file:.2f} keV: no data loaded")
                progress.set_postfix_str(f"{e_kev_current_file:.2f} keV", refresh=False)
                continue

            pi_full, _, _, _ = extract_common_data(d, 1, 374, bgflag=False)
            if len(pi_full) == 0:
                stats["skipped"] += 1
                tqdm.write(f"{selection_label} {e_kev_current_file:.2f} keV: no data in full PI range")
                progress.set_postfix_str(f"{e_kev_current_file:.2f} keV", refresh=False)
                continue

            peak_lo, peak_hi = find_pi_peak_band(pi_full, bin_width=1, min_prominence=0.1)
            non_lo, non_hi = 1, peak_lo

            base_title = f"SIM {e_kev_current_file:.2f} keV ({selection_label}) "
            title_non = f"{base_title}– Tail PI {int(non_lo)}–{int(non_hi)}"
            title_pk = f"{base_title}– PI {int(peak_lo)}–{int(peak_hi)}"

            outputs_peak, fit_figs_peak = fit_mu_alpha(
                d, peak_lo, peak_hi, nalpha=10, title=title_pk, make_plots=generate_individual_plots
            )
            # Tail mu is measured along the photopeak's polarization angle: both see the same beam, and the
            # photopeak's angle is far better determined than the tail's own.
            outputs_low, fit_figs_low = fit_mu_alpha(
                d, non_lo, non_hi, nalpha=10, title=title_non, make_plots=generate_individual_plots,
                ref_angle=outputs_peak["phase_angle"]
            )

            pi_low, _, alpha_low, phi_low = extract_common_data(d, non_lo, non_hi, bgflag=False)
            summarize_tail_alpha(outputs_low, pi_low, alpha_low, non_lo, non_hi)
            summarize_tail_pi_modulation(outputs_low, pi_low, alpha_low, phi_low, non_lo, non_hi,
                                         ref_angle=outputs_peak["phase_angle"])

            all_energies_for_selection.append(e_kev_current_file)
            all_peak_results_for_selection.append(outputs_peak)
            all_low_results_for_selection.append(outputs_low)

            outputs_peak["cache_settings"] = outputs_low["cache_settings"] = json.dumps(CACHE_SETTINGS, sort_keys=True)
            np.savez_compressed(cache_path_peak, **outputs_peak)
            np.savez_compressed(cache_path_low, **outputs_low)
            stats["computed"] += 1

            if pdf:
                figs_full = plot_pi_alpha(d, 1, 374, base_title + '- PI 1-374')
                for fig in figs_full or []:
                    pdf.savefig(fig)
                    plt.close(fig)

                figs_non = plot_pi_alpha(d, non_lo, non_hi, title_non, dist_component='Tail', a_color='cornflowerblue')
                if figs_non and len(figs_non) > 1:
                    pdf.savefig(figs_non[1])
                for fig in figs_non or []:
                    plt.close(fig)

                figs_peak = plot_pi_alpha(d, peak_lo, peak_hi, title_pk, dist_component='Peak', a_color='deeppink')
                if figs_peak and len(figs_peak) > 1:
                    pdf.savefig(figs_peak[1])
                for fig in figs_peak or []:
                    plt.close(fig)

                for fig in fit_figs_peak or []:
                    pdf.savefig(fig)
                    plt.close(fig)
                for fig in fit_figs_low or []:
                    plt.close(fig)

            progress.set_postfix_str(f"{e_kev_current_file:.2f} keV", refresh=False)

        except Exception as e:
            stats["errors"] += 1
            tqdm.write(f"ERROR {selection_label} {e_kev_current_file:.2f} keV: {e}")
            progress.set_postfix_str(f"{e_kev_current_file:.2f} keV", refresh=False)
    progress.close()

    if pdf:
        pdf.close()
        print("Individual PDF generation complete.")

    if all_energies_for_selection:
        summary_mask = [(2.0 <= e <= 8.0) for e in all_energies_for_selection]
        if any(summary_mask):
            summary_energies = [e for e, m in zip(all_energies_for_selection, summary_mask) if m]
            summary_peak_results = [r for r, m in zip(all_peak_results_for_selection, summary_mask) if m]
            summary_tail_results = [r for r, m in zip(all_low_results_for_selection, summary_mask) if m]
            summary_filename = plot_output_dir / f"simulation-summary-plots-{selection_label}.pdf"
            fit_mask = [(MU_FIT_RANGE[0] <= e <= MU_FIT_RANGE[1]) for e in all_energies_for_selection]
            generate_summary_sim_plots(
                summary_energies,
                summary_peak_results,
                summary_tail_results,
                selection_label,
                filename=str(summary_filename),
                fit_energies=[e for e, m in zip(all_energies_for_selection, fit_mask) if m],
                fit_peak_results=[r for r, m in zip(all_peak_results_for_selection, fit_mask) if m],
                fit_low_results=[r for r, m in zip(all_low_results_for_selection, fit_mask) if m],
            )
            tail_detail_filename = plot_output_dir / f"tail-pi-subbin-mu-vs-energy-{selection_label}.pdf"
            generate_tail_pi_subbin_mu_pdf(
                summary_energies,
                summary_tail_results,
                selection_label,
                filename=str(tail_detail_filename),
            )
        else:
            print("No energies in 2–8 keV range. Skipping summary.")
    else:
        print("No valid data processed. Skipping summary.")

    print(
        f"--- Processing complete for {selection_label}: "
        f"cached={stats['cached']}, computed={stats['computed']} "
        f"(replacing {stats['stale']} caches made with other settings), "
        f"skipped={stats['skipped']}, errors={stats['errors']} ---"
    )
    return True


def parse_args():
    """Parse command-line options for simulation processing."""
    parser = argparse.ArgumentParser(description="Process IXPE simulation FITS files.")
    parser.add_argument(
        "datasets",
        nargs="*",
        help=(
            "Simulation dataset folders under the root that contain DU folders, "
            "for example: 2022_sim 2024p5_sim. Default: all discovered datasets."
        ),
    )
    parser.add_argument(
        "--root-dir",
        default=str(DEFAULT_ROOT_DIR),
        help="Directory containing either DU folders or dataset folders with DU folders.",
    )
    parser.add_argument(
        "--du",
        nargs="+",
        default=["all"],
        help="Detector units to process, e.g. du1 du2. Default: all.",
    )
    parser.add_argument(
        "--working-dir",
        default=str(DEFAULT_WORKING_DIR),
        help="Directory for caches and intermediate products.",
    )
    parser.add_argument(
        "--plot-output-dir",
        default=str(DEFAULT_PLOT_OUTPUT_DIR),
        help="Directory for generated PDFs.",
    )
    parser.add_argument(
        "--force-recompute",
        action="store_true",
        help="Ignore caches and recompute all selected energies.",
    )
    parser.add_argument(
        "--skip-individual-plots",
        action="store_true",
        help="Only write summary outputs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only report discovered datasets/files without processing.",
    )
    return parser.parse_args()


def main():
    """CLI entrypoint."""
    args = parse_args()

    root_dir = Path(args.root_dir).expanduser()
    working_dir = Path(args.working_dir).expanduser()
    plot_output_dir = Path(args.plot_output_dir).expanduser()

    dataset_dirs = discover_dataset_dirs(root_dir)
    dataset_selection = args.datasets if args.datasets else 'all'
    selected_datasets = select_items(dataset_selection, dataset_dirs.keys(), 'dataset')

    print(f"Input root: {root_dir}")
    print(f"Discovered datasets: {', '.join(sorted(dataset_dirs))}")
    print(f"Selected datasets: {', '.join(selected_datasets)}")
    if normalize_specifier(args.du) == 'all':
        print("Selected DUs: all")
    else:
        print(f"Selected DUs: {', '.join(select_items(args.du, ['du1', 'du2', 'du3'], 'DU'))}")
    print(f"Working directory: {working_dir}")
    print(f"Plot output directory: {plot_output_dir}")

    for dataset_name in selected_datasets:
        selection_label, fits_files = list_sim_fits(
            dataset_dirs[dataset_name], du_specifier=args.du, dataset_name=dataset_name
        )
        describe_selection(selection_label, fits_files)

    if args.dry_run:
        return 0

    try:
        working_dir.mkdir(parents=True, exist_ok=True)
        os.chdir(working_dir)
        print(f"Working directory set to: {os.getcwd()}")
    except Exception as e:
        print(f"Warning: Could not set directory to {working_dir}: {e}")

    try:
        plot_output_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        print(f"Warning: Could not create plot directory {plot_output_dir}: {e}")

    processed_any = False
    for dataset_name in selected_datasets:
        processed = process_selection(
            dataset_dirs[dataset_name],
            dataset_name,
            args.du,
            working_dir,
            plot_output_dir,
            force_recompute=args.force_recompute,
            generate_individual_plots=not args.skip_individual_plots,
        )
        processed_any = processed_any or processed

    if not processed_any:
        print("No selections were processed successfully.")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
