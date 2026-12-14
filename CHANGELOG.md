# THz Image Explorer changelog

All notable changes to the `thz-deconvolution` project will be documented in this file.

# 2.0.0 - Unreleased

**Breaking change**, matching the new PSF Tool in [thz-image-explorer](https://github.com/unibe-icelab/thz-image-explorer):

* Replaced the discrete per-filter PSF representation (`filters`/`filt_freqs`/`[x_0,w_x]`/`[y_0,w_y]` arrays) with a
  continuous model: a physical `a/f + b` fit plus a cubic-spline correction for beam widths (`wx`/`wy`), and a plain
  cubic spline for beam centers (`x0`/`y0`). `.npz` PSF files are now interchangeable with thz-image-explorer's
  "PSF Tool" in both directions — a PSF exported from the GUI tool can be loaded with `psf_path=`, and a PSF fitted
  here can be imported into the GUI tool.
* PSF fitting now processes the X and Y knife-edge measurement files independently (each split into left/right
  halves and averaged) instead of jointly, matching the GUI tool's pipeline. A single axis file is now also
  supported on its own (mirrored to both dimensions), previously both files were required.
* Old-format `.npz` PSF files (v1.x) can no longer be loaded — regenerate them from the knife-edge measurements.
  This matches thz-image-explorer itself, which dropped support for the old format too. Projects that need the old
  behavior can stay on `thz_deconvolution==1.1.1`. The example PSFs under `psf_data/` are regenerated in the new
  format (`psf.npz` with the default parameters).
* The deconvolution-time filter bank is now rebuilt from the scan's own time axis at `apply_deconvolution`/
  `apply_single_pulse_deconvolution` time (new `times=` parameter, falling back to the knife-edge measurement's time
  axis when the PSF was fitted here), decoupled from the filter bank used to fit the PSF. The PSF's 2D Gaussian grid
  now uses the scan's own pixel pitch instead of the knife-edge measurement's point spacing: pass it as the new
  `dx=`/`dy=` parameters (a `.thzimg` file's `dx [mm]`/`dy [mm]` metadata, as the GUI tool does); without them it is
  derived from `x_min/x_max/nx` and `y_min/y_max/ny` as `(x_max - x_min) / (nx - 1)`, which is off by one pitch for
  `.thzimg` metadata (0.504 mm instead of 0.5 mm on the sample scan).
* Checked step by step against thz-image-explorer on the example data, and aligned where they differed:
  * FIR filters (both banks) are designed as the GUI tool designs them: a Kaiser-windowed sinc lowpass normalized to
    unit DC gain, highpasses by spectral inversion, bandpasses as the difference of two highpasses. scipy's
    `firwin(scale=False)` used before left the lowest bandpass passing DC (gain 0.07) and the apply-time lowpass at
    0.95 at DC, which moved the lowest filter's fitted beam width by 8 % on the example data.
  * Beam fits use the GUI tool's optimizer (argmin's Nelder-Mead, bounds as a penalty, its error-function
    approximation) instead of `scipy.optimize.curve_fit`. On the noise-dominated highest filter the two solvers
    landed 0.3 mm apart; the fits now agree with the GUI tool to about 1e-6.
  * The 2D PSF is indexed `[x, y]`, like the scan (`(nx, ny, n_time)`) and like the GUI tool; it was transposed
    before, which applied the y beam profile along x (and the y centre offset along x). `create_psf_2d` now returns
    `indexing="ij"` grids.
  * `richardson_lucy_unclipped` reflect-pads each axis by half the PSF's size along that axis (non-square PSFs were
    padded by the row half-size on both axes).
  * No `+ 1.0` is added to the filtered image any more; a pixel with zero filtered energy gets a zero gain.
  * Scans under 16 x 16 pixels, or too small for the widest PSF, are returned unchanged with a warning, as the GUI
    tool does.
  * The 2D PSF spans ±floor(range) mm at the scan's pitch, centred on its middle pixel, at any pitch. The grid was
    `np.arange(-r, r + dx, dx)`, which is off-centre when the range is not a multiple of the pitch (e.g. a 0.504 mm
    pitch). The GUI tool had the opposite bug (±floor(range) pixels, so half the PSF at 0.5 mm and a quarter at
    0.25 mm) and also correlated, instead of convolving, PSFs of up to 256 pixels; both are fixed there in the same
    way, with three more of its bugs (a band dropped for some image sizes, x and y swapped in the PSF-size limits of
    non-square scans, NaN on pixels with no energy). With those fixes the two agree to about 1e-6 on the sample
    scan and on a non-square crop of it.
* Default fitting-time frequency range changed from 0.25-4.0 THz to 0.15-5.0 THz to match the GUI tool's defaults.
* Dropped the `scan_type` ('reflectance'/'transmission') Gaussian flip — the GUI tool no longer distinguishes these.
* Removed the old discrete-filter functions (`create_filters`, `load_knife_edge_meas`, `fit_mean_beam`,
  `fit_beam_widths`, `create_psf_2d`, `richardson_lucy_freq`, `richardson_lucy_single_pulse`, `error_f`, `beam_w`)
  from `thz_deconvolution.utils`; equivalents now live in the new `psf`, `data_loader`, `filters`, and `fitting`
  modules. Generic utilities unrelated to the PSF model (FFT/windowing helpers, `richardson_lucy`,
  `wiener_freq`/`wiener_worker`) are unchanged; `bandpass_kaiser` and `richardson_lucy_unclipped` changed as
  described above.
* The `Deconvolution` constructor and `apply_deconvolution`/`apply_single_pulse_deconvolution` keep the same
  call shape as 1.x (same positional/keyword arguments), aside from the additions above.

# Unreleased 1.1.X - X.X.2025

* Documented the Git LFS requirement for fetching example data (`psf_data/`, `sample_data/`) in the README
* Fixed README usage examples referencing the non-existent `apply_deconvolution_single_trace` method (now `apply_single_pulse_deconvolution`) and a wrong `.thz` extension for the PSF file example (now `.npz`)
* Fixed a stale placeholder DOI in the README's publication badge
* Added missing `scipy` entry to the README's Dependencies list
* Added titles, axis labels, and a legend to the figures in `examples/simple.py`

# 1.1.0 - 17.10.2025
* Added example scripts for beam width fitting and deconvolution in the README.md
* Added Deconvolution class that tracks hashed filter settings/deconvolved traces
* Added example data with git LFS
* Added citation file