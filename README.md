# IFUL: Integral Field Unit Lensing <img src="https://raw.githubusercontent.com/williyamshoe/iful/main/docs/assets/logo.png" align="right" height="138" alt="" />

<!-- badges: start -->
[![Tests Status](https://github.com/williyamshoe/iful/actions/workflows/test.yml/badge.svg)](https://github.com/williyamshoe/iful/actions/workflows/test.yml)
[![PyPI version](https://img.shields.io/pypi/v/iful.svg)](https://pypi.org/project/iful/)
[![Python Versions](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![Python Versions](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Documentation Status](https://readthedocs.org/projects/iful/badge/?version=latest)](https://iful.readthedocs.io/en/latest/)
<!-- badges: end -->

A Python pipeline for joint-modeling and simulation of strong gravitational lensing and their source kinematics.

# <img src="https://raw.githubusercontent.com/williyamshoe/iful/main/docs/assets/animation_iful_final.gif" align="center" height="250" alt="" />

<!-- docs-intro-start -->
Strong gravitational lensing is a cornerstone probe of observational cosmology—enabling independent measurements of the Hubble constant ($H_0$) to break the Hubble tension via time-delay cosmography, constraining the dark energy equation-of-state ($w$) and matter density ($\Omega_{\rm m, 0}$) via compound lensing systems, and probing dark matter substructure and high-redshift galaxy structures. All of these cosmological and astrophysical applications fundamentally depend on the ability to precisely and accurately model the lensing mass distribution.

**`IFUL` (Integral Field Unit Lensing)** introduces an **end-to-end forward-modeling framework** that incorporates the spatially resolved dynamics of the source galaxy directly into the macro lens model. Observed with modern Integral Field Spectroscopy instruments (e.g., *JWST* NIRSpec, VLT MUSE, Keck KCWI/KCRM, and OSIRIS), `IFUL` forward-models every individual spatial pixel (spaxel) in the 3D IFU datacube from a joint parameterization of:
- **Macro Lens Mass & Light Profiles** (via [`lenstronomy`](https://github.com/lenstronomy/lenstronomy), or binned profiles),
- **Source Line-of-Sight Velocity Fields ($v_{\mathrm{los}}$)** (Arctan, Tanh, Multi-parameter, or binned profiles),
- **Source Velocity Dispersion Fields ($\sigma_v$)** (Exponential, constant, Keplerian, or binned profiles).

By leveraging dynamical markers within lensed arcs as additional kinematic constraints, isolating source emission line light to completely remove lens-light contamination, and reconstructing unlensed source dynamics across multiple lensed images, **`IFUL`** provides tighter constraints on lens mass profiles, profile slopes, and high-redshift source dynamics than imaging data alone.

## Key Features

- **Joint Lensing & Kinematics Modeling**: Simultaneously model 2D image-plane lensing light/mass distributions and 3D IFU datacube velocity and dispersion fields.
- **Emission & Absorption Lines**: Model source emission lines, absorption lines, or a mix of both from the continuum-subtracted datacube, with a per-line `line_types` setting.
- **Non-Gaussian Line Profiles**: Gaussian, Lorentzian, Voigt, Gauss-Hermite ($h_3$, $h_4$), or skew-Gaussian line shapes per line, with global shape parameters either fixed from the aperture fit or free in the 3D fit.
- **Flexible Kinematic Profiles**: Support for standard kinematic models including Arctan velocity curves, Tanh profiles, multi-parameter profiles, central supermassive black hole (BH) influence, and custom dispersion profiles.
- **Datacube Processing (`ImageSet`)**: Built-in continuum subtraction, outlier rejection (IQR), custom aperture masking, white-light image collapse, and noise estimation.
- **Fast Linear Inversion**: Accelerated linear solver for source plane flux maps to reduce MCMC/optimization overhead.
- **Simulation API (`simulation_api`)**: Generate mock *JWST* NIRSpec or ground-based IFU lensed galaxy datacubes with realistic PSF convolution and instrument noise for mock challenges and forecast studies.
- **Power Binning Support**: Integrated adaptive Power spatial binning (an improvement to traditional Voronoi binning) using `powerbin`.

<!-- docs-intro-end -->
## Installation

### Option 1: Install via `pip` (Recommended)

```bash
pip install iful
```

### Option 2: Install from Source

Clone the repository and install in editable mode:

```bash
git clone https://github.com/williyamshoe/iful.git
cd iful
pip install -e .
```

To install with testing dependencies:

```bash
pip install -e .[test]
```

<!-- docs-rest-start -->
## Quickstart Example

Here is a quick example creating a mock lensed IFU datacube and configuring the lensing and kinematics models:

```python
import numpy as np
from iful.util import *
from iful.simulation_api import (
    SimulationMockImageSet, 
    create_simulation_models, 
    run_galaxy_simulation, 
    add_instrument_noise,
    export_to_fits
)

psf_path = "path/to/psf"
zs = 3.8

imset = SimulationMockImageSet(
    size=40,
    pixscale_arcsec=0.075,
    zs=zs,
    wavelengths_full=np.linspace(23650.0 - 300, 24250.0 + 300, 120),
    psf_path=psf_path
)
imset.restwave_peaks = [4959.0, 5007.0]
# parameters format: [z, sigma_ang, amp_0, ratio (5007/4959 = 3.0)]
imset.init_spec_fit = np.array([zs, 24.0, 1.0, 3.0])

# Setup FlatModel and IFULModel from simulation API
fm, ifulmodel = create_simulation_models(
    imset,
    theta_E=1.0,
    source_x=-0.01,
    source_y=-0.01,
    iful_profiles=["ARCTAN", "EXPONENTIAL", "SERSIC"]
)

# Extract parameters
sim_params = [
    # EPL_Q_PHI (6 params): theta_E, gamma, q, phi, center_x, center_y
    1., 1.8, 0.75, 0.5, -0.1, -0.1,
    # SHEAR (2 params): gamma1, gamma2
    0.05, -0.05,
    # Source (6 params): R_sersic, n_sersic, e1, e2, center_x, center_y
    0.3, 1.2, 0.0, 0.0, -0.01, -0.01,
    # v_los (4 params): v_pa, v_a, v_b, v_c (sys_vel = zs * c)
    -45.0, 300.0, 15, zs * 299792,
    # v_disp (3 params): central_vd, scale_rad, flat_vd
    40.0, 0.02, 175.0,
    # flx (1 param): scale factor
    1e6
]

# Run galaxy simulation from API
results = run_galaxy_simulation(
    ifulmodel, 
    sim_params, 
    source_grid_size=100,
    source_grid_scale=0.015
)
lensed_image, unlensed_source, ra_crit, dec_crit, ra_caustic, dec_caustic = results

res, simulated_datacube = ifulmodel.generate_residuals(
    sim_params, 
    return_datacube=True, 
    vd_plots=False
)
simulated_datacube_noisy, bg_noise = add_instrument_noise(
    simulated_datacube, 
    bg_noise_std_frac=0.02, 
    seed=42
)

# Save simulated datacube using simulation API
fits_filename = "simulated_lensed_galaxy_datacube.fits"
export_to_fits(
    fits_filename,
    simulated_datacube_noisy,
    imset.wavelengths_full,
    imset.aux_info["header_wcs"],
    redshift=zs,
    exptime=1000.0
)

# Display the generated GIF
gif_filename = "simulated_datacube.gif"
gen_obs_gif(
    simulated_datacube_noisy,
    ifulmodel.datacube_mask,
    imset.wavelength,
    gif_filename,
    overwrite=True,
    pixscale=0.075
)

from IPython.display import Image as imp
imp(filename=gif_filename)
```

## Modeling Absorption Lines

By default every line in `restwave_peaks` is treated as an emission line. To model absorption lines in the lensed source, set `line_types`, either as one string for all lines or as a list with one entry per line:

```python
imset = ImageSet(
    datacube, wavelengths, zs, pixscale, gap, spectra_background,
    line_types="absorption",            # or e.g. ["absorption", "emission"]
)
# Alternatively: imset.set_line_types("absorption"), or pass
# line_types=... to imset.get_initial_spec_fit(...)

# Simulations take the same argument:
imset = SimulationMockImageSet(..., line_types="absorption")
```

Absorption lines are modeled as troughs in the continuum-subtracted datacube, so the lens-light continuum is still removed. Each absorption line enters the spectral template with a negative sign. As a result, `amp_0`, the line ratios in `init_spec_fit`, and the source-plane flux profile are all **positive line depths** (absorbed flux), and the linear (NNLS) flux solve works unchanged. When all lines are absorption lines, the white-light image used for 2D lens modeling and outlier masking is sign-flipped so that the absorbed flux is positive.

Current assumptions and limitations:
- Lines are additive troughs, not `continuum * exp(-tau)`, so saturated absorption lines are not modeled exactly (a Voigt profile captures damping wings, but not saturation).
- The lens galaxy should have no spectral features at the modeled wavelengths.
- When emission and absorption lines are mixed, they share a single flux profile and kinematic field.
- The noise model does not include Poisson noise from the subtracted source continuum.

## Line Profiles

By default every line is a Gaussian whose width is set by the velocity dispersion and the instrumental resolution, $\sigma = \sqrt{\sigma_v^2 + \sigma_{\rm inst}^2}$. Set `line_profiles` to use another shape, either one string for all lines or one entry per line (in the same way as `line_types`):

| Profile | Shape parameters | Description |
|---|---|---|
| `"GAUSSIAN"` (default) | none | $\exp(-\Delta\lambda^2 / 2\sigma^2)$ |
| `"LORENTZIAN"` | none | Lorentzian with the same FWHM as the Gaussian of width $\sigma$ |
| `"VOIGT"` | `gamma` | Gaussian ($\sigma$) convolved with a Lorentzian of HWHM `gamma` (observed-frame Å, like `sigma_ang`) |
| `"GAUSS_HERMITE"` | `h3`, `h4` | Gauss-Hermite series (skewness $h_3$, kurtosis $h_4$) |
| `"SKEW_GAUSSIAN"` | `alpha` | Skew-normal with scale $\sigma$ and shape `alpha` |

Every shape is peak-normalized, so `amp_0`, the line ratios and the source flux profile mean the same thing for every profile. Shape parameters are global (not spatially resolved): there is one shared set per distinct profile, in order of first appearance. They come right after the line ratios in `init_spec_params` / `init_spec_fit`:

```python
# [OIII] doublet with Voigt lines: [z, sigma_ang, amp_0, ratio_5007, gamma]
imset.get_initial_spec_fit(
    [4959.0, 5007.0], [zs, 20.0, 1.0, 3.0, 2.0], line_profiles="VOIGT"
)
imset.line_shape_param_names   # ['VOIGT_gamma']

# Fixed (default): gamma is held at its value in imset.init_spec_fit
ifulmodel = IFULModel(imset, fm, iful_profiles, ...)

# Free: gamma is fit, placed after the velocity dispersion parameters
ifulmodel = IFULModel(imset, fm, iful_profiles, ..., free_line_shape_params=True)
params = [*lens_params, *v_los_params, *v_disp_params, *ifulmodel.init_line_shape_params, *flux_params]
```

Mixed profiles are allowed, e.g. `line_profiles=["VOIGT", "GAUSSIAN", "GAUSS_HERMITE"]` adds `[gamma, h3, h4]` after the ratios. `SimulationMockImageSet(..., line_profiles=...)` and `create_simulation_models(..., free_line_shape_params=...)` take the same options. Note that the instrumental resolution is added to $\sigma$ in quadrature, which is exact for the Gaussian and Voigt profiles and approximate for the others. For the asymmetric profiles (`GAUSS_HERMITE` with $h_3 \neq 0$ and `SKEW_GAUSSIAN`), $z$ sets the line location, not the peak.

For comprehensive tutorials, check out the notebooks in the [`examples/`](https://github.com/williyamshoe/iful/tree/main/examples) directory. In particular, see the `s4c_` series of notebooks for a tutorial on simulating and fitting to real data.

## Repository & Package Structure

```
iful/
├── src/iful/                # Package source code 
│   ├── __init__.py
│   ├── image_set.py         # 3D Datacube processing & masking
│   ├── flat_modeling.py     # Lensing model wrapper
│   ├── iful_modeling.py     # Joint lensing + IFU kinematics model
│   ├── simulation_api.py    # Mock dataset creation & FITS export
│   └── util.py              # Mathematical profiles & utilities
├── examples/                # Jupyter notebook tutorials 
├── tests/                   # Automated pytest suite
├── docs/                    # Documentation assets
└── paper/                   # Paper-related files
```

## Documentation

See [https://iful.readthedocs.io/en/latest/](https://iful.readthedocs.io/en/latest/) for the readthedocs API documentation.

## Contributing

Contributions, bug reports, and feature requests are welcome! Please feel free to open an issue or submit a pull request on GitHub.

See [`CONTRIBUTING.md`](https://github.com/williyamshoe/iful/blob/main/CONTRIBUTING.md) for details on guidelines and local setup.

## License

Distributed under the **MIT License**. See [`LICENSE`](https://github.com/williyamshoe/iful/blob/main/LICENSE) for details.

## Citation

If you use **IFUL** in your research, please cite this paper (while the JOSS submission is under review):


```
@ARTICLE{Sheu2026_carousel3,
       author = {{Sheu}, William and {Huang}, Xiaosheng and {Barone}, Tania M. and {Bian}, Fuyan and {Cikota}, Aleksandar and {Glazebrook}, Karl and {Jeltema}, Tesla and {Odell}, Evan and {O'Donnell}, Jackson H. and {Upson}, Linus and et al.},
        title = "{The Carousel Lens III: Joint lens convergence and source kinematic modeling}",
      journal = {arXiv e-prints},
     keywords = {Astrophysics of Galaxies, Cosmology and Nongalactic Astrophysics},
         year = 2026,
        month = oct,
          eid = {arXiv:2610.37971},
        pages = {arXiv:2610.37971},
          doi = {10.48550/arXiv.2610.37971},
archivePrefix = {arXiv},
       eprint = {2610.37971},
 primaryClass = {astro-ph.GA},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2026arXiv261037971S},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```
