"""
ImageSet class for managing IFU datacubes, continuum subtraction, masking, and noise calculation.

This module provides data handling functionality for 3D spectroscopic datacubes, including
continuum model subtraction, spatial mask management, noise level calculation, and initial 1D/2D
emission line fitting.
"""

import numpy as np
import scipy as sp
import copy
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import minimize

from .util import *


class ImageSet:
    """
    Class to hold, preprocess, mask, and analyze an IFU spectroscopic datacube.

    Attributes
    ----------
    zs : float
        Redshift of the source object.
    size : int
        Spatial dimension (pixel size along x/y).
    pixscale : float
        Pixel scale in degrees or arcseconds.
    var_datacube : numpy.ndarray or None
        Variance cube associated with the datacube (if provided).
    aux_info : dict
        Auxiliary metadata dictionary (e.g., WCS header, exposure time, PSF).
    datacube : numpy.ndarray
        3D continuum-subtracted data cube of shape (N_x, N_y, N_wave).
    wavelength : numpy.ndarray
        1D wavelength array corresponding to the spectral axis of `datacube`.
    datacube_whitelight : numpy.ndarray
        2D white-light image collapse (median over wavelength axis).
    mask : numpy.ndarray
        2D binary spatial mask (1 = unmasked, 0 = masked).
    mask_3d : numpy.ndarray
        3D binary mask broadcast to match `datacube` shape.
    brms_2d : float
        Background RMS noise estimated from 2D white light image.
    brms_3d : float
        Background RMS noise estimated across 3D datacube spaxels.
    img_locations : numpy.ndarray
        Array of (x, y) coordinates marking lensed image positions.
    out_mask : numpy.ndarray
        2D outlier mask computed via IQR thresholding.
    aperature_spec : numpy.ndarray
        1D aperture-extracted spectrum integrated over unmasked region.
    init_spec_fit : numpy.ndarray
        Best-fit parameters from initial spectral template fit.
    restwave_peaks : list of float
        Rest-frame emission line peak wavelengths (Angstroms).
    """

    def __init__(self, datacube, wavelengths, zs, pixscale, gap, spectra_background, var_datacube=None, line_types=None,
                 line_profiles=None):
        """
        Initialize an ImageSet object and perform continuum subtraction.

        Parameters
        ----------
        datacube : numpy.ndarray
            Input 3D spectroscopic datacube of shape (N_x, N_y, N_wave).
        wavelengths : numpy.ndarray
            1D array of observed wavelengths (Angstroms).
        zs : float
            Redshift of the source.
        pixscale : float
            Pixel scale.
        gap : int
            Buffer pixel count before and after spectral background regions.
        spectra_background : int
            Number of spectral channels at start and end used to measure continuum slope.
        var_datacube : numpy.ndarray, optional
            Variance datacube matching `datacube` shape. Default is None.
        line_types : None, str, or list of str, optional
            "emission" or "absorption" for each line in `restwave_peaks` (a single string
            applies to all lines). Default None means all lines are emission. Absorption
            lines are modeled as continuum-subtracted troughs with a positive depth profile.
        line_profiles : None, str, or list of str, optional
            Line shape for each line in `restwave_peaks` (a single string applies to all
            lines): "GAUSSIAN" (default), "LORENTZIAN", "VOIGT", "GAUSS_HERMITE" or
            "SKEW_GAUSSIAN". See `iful.util.line_shape`.
        """
        self.zs = zs
        self.size = datacube.shape[0]
        self.pixscale = pixscale
        # self.wavelength_interval = wavelengths[1] - wavelengths[0]
        self.var_datacube = None
        self.line_types = line_types
        self.line_profiles = line_profiles
        self.continuum_subtraction(datacube, wavelengths, gap, spectra_background, var_datacube)
        self.aux_info = {}

    @property
    def line_signs(self):
        """
        numpy.ndarray : +1 / -1 sign per line in `restwave_peaks` (emission / absorption).
        """
        return line_types_to_signs(getattr(self, "line_types", None), len(self.restwave_peaks))

    @property
    def whitelight_sign(self):
        """
        float : -1 if every line is an absorption line, otherwise +1.

        Continuum-subtracted absorption troughs are negative, so the collapsed white-light
        image is multiplied by this sign to give a positive (absorbed-flux) image for the
        2D lens modeling and outlier masking.
        """
        line_types = getattr(self, "line_types", None)
        if line_types is None:
            return 1.0
        if isinstance(line_types, str):
            line_types = [line_types]
        signs = line_types_to_signs(line_types, len(line_types))
        return -1.0 if np.all(signs < 0) else 1.0

    def collapse_whitelight(self):
        """
        Collapse the continuum-subtracted datacube to a sign-corrected white-light image.

        Returns
        -------
        numpy.ndarray
            2D median-collapsed image, multiplied by `whitelight_sign`.
        """
        return self.whitelight_sign * np.nanmedian(self.datacube, axis=2)

    def set_line_types(self, line_types):
        """
        Set line types and recompute the sign-corrected white-light image.

        Parameters
        ----------
        line_types : None, str, or list of str
            "emission" or "absorption" per line (or a single string for all lines).
        """
        self.line_types = line_types
        self.datacube_whitelight = self.collapse_whitelight()

    @property
    def line_profile_list(self):
        """
        list of str : Validated, upper-case line profile per line in `restwave_peaks`.
        """
        return line_profiles_to_list(getattr(self, "line_profiles", None), len(self.restwave_peaks))

    @property
    def line_shape_param_names(self):
        """
        list of str : Names of the global line-shape parameters, e.g. `["VOIGT_gamma"]`.

        These follow the line ratios in `init_spec_fit` (and in `init_spec_params`), one shared
        set per distinct profile in order of first appearance. VOIGT `gamma` is in observed-frame
        Angstroms, like `sigma_ang`; GAUSS_HERMITE `h3`, `h4` and SKEW_GAUSSIAN `alpha` are
        dimensionless.
        """
        return [
            f"{p}_{name}" for p, names in line_shape_param_layout(self.line_profile_list) for name in names
        ]

    @property
    def n_line_shape_params(self):
        """
        int : Number of global line-shape parameters for the current `line_profiles`.
        """
        return len(self.line_shape_param_names)

    def set_line_profiles(self, line_profiles):
        """
        Set the line shape(s) used for the spectral template.

        Parameters
        ----------
        line_profiles : None, str, or list of str
            Profile per line (or a single string for all lines); see `iful.util.LINE_PROFILES`.
        """
        self.line_profiles = line_profiles

    def spec_fit_parts(self, params=None, slope=False):
        """
        Split a spectral-template parameter vector into its components.

        The layout is `[z, sigma_ang, amp_0, ratio_1, ..., ratio_{N-1}, shape_params..., (m, b)]`.

        Parameters
        ----------
        params : array-like, optional
            Parameter vector. Defaults to `self.init_spec_fit`.
        slope : bool, default=False
            Whether the trailing `(m, b)` slope parameters are present. When False, any
            entries after the shape parameters are ignored.

        Returns
        -------
        dict
            Keys `z`, `sigma`, `amp`, `ratios` (length N, first entry 1), `shape_params`, `m`, `b`.
        """
        if params is None:
            params = self.init_spec_fit
        params = np.asarray(params, dtype=float)
        n_lines = len(self.restwave_peaks)
        n_shape = self.n_line_shape_params
        n_min = 3 + (n_lines - 1) + n_shape + (2 if slope else 0)
        if len(params) < n_min:
            raise ValueError(
                f"Spectral parameter vector has {len(params)} entries; expected at least {n_min} "
                f"([z, sigma, amp_0] + {n_lines - 1} ratios + {n_shape} line-shape params "
                f"{self.line_shape_param_names}" + (" + (m, b)" if slope else "") + ")."
            )
        i_shape = 3 + n_lines - 1
        return {
            "z": params[0],
            "sigma": params[1],
            "amp": params[2],
            "ratios": np.concatenate([[1.0], params[3:i_shape]]),
            "shape_params": params[i_shape : i_shape + n_shape],
            "m": params[-2] if slope else 0.0,
            "b": params[-1] if slope else 0.0,
        }

    def continuum_subtraction(self, datacube, wavelengths, gap, spectra_background, var_datacube=None):
        """
        Estimate and subtract a spaxel-by-spaxel linear spectral continuum background.

        Parameters
        ----------
        datacube : numpy.ndarray
            Input 3D spectroscopic datacube.
        wavelengths : numpy.ndarray
            1D observed wavelength array.
        gap : int
            Gap size (number of spectral channels) to ignore between background and line region.
        spectra_background : int
            Number of spectral channels at the ends of the wavelength axis to sample continuum.
        var_datacube : numpy.ndarray, optional
            Variance cube matching input `datacube`.
        """
        buffer = gap + spectra_background
        # Estimate median flux at blue end of spectrum for each spaxel
        y1 = np.median(datacube[:, :, :spectra_background], axis=2)
        x1 = np.ones(y1.shape) * np.mean(wavelengths[:spectra_background])

        # Estimate median flux at red end of spectrum for each spaxel
        y2 = np.median(datacube[:, :, -1 * spectra_background :], axis=2)
        x2 = np.ones(y2.shape) * np.mean(wavelengths[-1 * spectra_background :])

        # Linear slope m = (y2 - y1) / (x2 - x1) per spaxel
        m = (y2 - y1) / (x2 - x1)
        continuum = np.zeros(datacube.shape)
        for x in np.arange(continuum.shape[0]):
            for y in np.arange(continuum.shape[1]):
                continuum_spax = m[x, y] * wavelengths - m[x, y] * x1[x, y] + y1[x, y]
                continuum[x, y, :] = continuum_spax
        datacube = datacube - continuum

        # Truncate datacube along wavelength axis to discard background buffer regions
        trunc_inds = np.array(
            [
                i
                for i, w in enumerate(wavelengths)
                if i >= buffer and i < len(wavelengths) - buffer
            ]
        )

        self.datacube = datacube[:, :, np.min(trunc_inds) : np.max(trunc_inds) + 1]
        if var_datacube is not None:
            self.var_datacube = var_datacube[:, :, np.min(trunc_inds) : np.max(trunc_inds) + 1]
        else:
            self.var_datacube = None
        self.wavelength = wavelengths[np.min(trunc_inds) : np.max(trunc_inds) + 1]

        # Generate 2D white light collapsed image (sign-corrected for absorption lines)
        self.datacube_whitelight = self.collapse_whitelight()
        self.mask = np.ones(self.datacube_whitelight.shape)

        # Broadcast 2D mask to 3D cube shape
        mask_3d = np.array([self.mask for _ in np.arange(self.datacube.shape[-1])])
        self.mask_3d = np.moveaxis(mask_3d, [0], [2])

    def noise_level_set(
        self, mask_img_size, vminmax=[None, None], additional_mask=None
    ):
        """
        Estimate 2D and 3D background RMS noise levels after masking out central source images.

        Parameters
        ----------
        mask_img_size : float
            Radius of circular mask (in pixels) placed around each lensed image position.
        vminmax : list of float, optional
            Display bounds `[vmin, vmax]` for imshow visualization plot.
        additional_mask : numpy.ndarray, optional
            Additional 2D binary mask array to apply.
        """
        img_mask = np.ones(self.datacube_whitelight.shape)
        for l in self.img_locations:
            img_mask *= mask_circle(l[0], l[1], mask_img_size, img_mask.shape)

        if additional_mask is not None:
            img_mask *= additional_mask

        img_mask_3d = np.array([img_mask for _ in np.arange(self.datacube.shape[-1])])
        img_mask_3d = np.moveaxis(img_mask_3d, [0], [2])

        bkg_std_cutout3d_img = self.datacube * self.mask_3d * img_mask_3d

        bkg_std_cutout3d_img_nan = copy.deepcopy(bkg_std_cutout3d_img)
        bkg_std_cutout3d_img_nan[bkg_std_cutout3d_img_nan == 0.0] = np.nan
        median_bkg_spec = np.nanmedian(bkg_std_cutout3d_img_nan, axis=[0, 1])
        median_bkg_spec_3d = np.broadcast_to(
            median_bkg_spec,
            (self.datacube.shape[0], self.datacube.shape[1], len(median_bkg_spec)),
        )

        bkg_std_cutout3d_img -= median_bkg_spec_3d
        self.datacube -= median_bkg_spec_3d
        self.datacube_whitelight = self.collapse_whitelight()

        # Compute 3D RMS noise level
        bkg_std_cutout3d = bkg_std_cutout3d_img.reshape(-1)
        bkg_std_cutout3d = bkg_std_cutout3d[~np.isnan(bkg_std_cutout3d)]
        self.brms_3d = (np.nansum(bkg_std_cutout3d**2) / len(bkg_std_cutout3d)) ** 0.5

        # Compute 2D RMS noise level
        bkg_std_cutout_img = self.datacube_whitelight * self.mask * img_mask
        bkg_std_cutout = bkg_std_cutout_img.reshape(-1)
        bkg_std_cutout = bkg_std_cutout[~np.isnan(bkg_std_cutout)]
        self.brms_2d = (np.sum(bkg_std_cutout**2) / len(bkg_std_cutout)) ** 0.5

        pltimage = bkg_std_cutout_img
        pltimage -= np.nanmedian(pltimage)
        plt.figure(figsize=(8, 8))
        plt.imshow(np.rot90(pltimage.T, 3), vmin=vminmax[0], vmax=vminmax[1])

        plt.gca().invert_yaxis()
        plt.gca().invert_xaxis()
        plt.show()

    def mask_outliers(self, scale_l=5, scale_u=100, vminmax=[None, None]):
        """
        Identify and mask spatial intensity outliers in the datacube using IQR clipping.

        Parameters
        ----------
        scale_l : float, default=5
            Lower IQR multiplier threshold.
        scale_u : float, default=100
            Upper IQR multiplier threshold.
        vminmax : list of float, optional
            Display bounds `[vmin, vmax]` for visualization plot.
        """
        # Sign-correct so absorption troughs are not clipped by the (tighter) lower IQR bound
        t_whiteimage = self.whitelight_sign * np.nansum(self.datacube, axis=2)

        out_mask = get_outlier_mask_iqr(
            t_whiteimage, scale_l=scale_l, scale_u=scale_u
        ).astype(float)
        out_mask *= (~np.isnan(np.sum(self.datacube, axis=2))).astype(float)
        self.out_mask = out_mask
        self.mask = out_mask

        pltimage = self.datacube_whitelight * self.out_mask
        pltimage -= np.nanmedian(pltimage)
        plt.figure(figsize=(8, 8))
        plt.imshow(np.rot90(pltimage.T, 3), vmin=vminmax[0], vmax=vminmax[1])

        plt.gca().invert_yaxis()
        plt.gca().invert_xaxis()
        plt.show()

    def mark_image_locations(self, locations_plt):
        """
        Mark and store lensed image position coordinates on the white light image.

        Parameters
        ----------
        locations_plt : array-like
            List of (x, y) coordinate pairs in display pixel orientation.
        """
        plt.figure(figsize=(8, 8))
        plt.imshow(np.rot90((self.datacube_whitelight * self.mask).T, 3))

        locations = np.array(
            [
                [
                    j,  # -(j - (self.size / 2 - 0.5)) + (self.size / 2 - 0.5),
                    -(i - (self.size / 2 - 0.5)) + (self.size / 2 - 0.5),
                ]
                for i, j in locations_plt
            ]
        )
        plt.scatter(locations_plt.T[0], locations_plt.T[1], c="r", s=5)
        self.img_locations = locations

        plt.gca().invert_yaxis()
        plt.gca().invert_xaxis()
        plt.show()

    def set_mask(self, mask):
        """
        Apply a custom 2D binary spatial mask combined with the outlier mask.

        Parameters
        ----------
        mask : numpy.ndarray
            2D binary array (1 for valid pixels, 0 for masked pixels).
        """
        plt.figure(figsize=(8, 8))
        plt.imshow(np.rot90((self.datacube_whitelight * mask * self.out_mask).T, 3))
        self.mask = mask * self.out_mask

        mask_3d = np.array([self.mask for _ in np.arange(self.datacube.shape[-1])])
        self.mask_3d = np.moveaxis(mask_3d, [0], [2])

        plt.gca().invert_yaxis()
        plt.gca().invert_xaxis()
        plt.show()

    def get_initial_spec_fit_mask(self, img_size, vminmax=[None, None]):
        """
        Extract background aperture spectrum by masking out image regions of given radius.

        Parameters
        ----------
        img_size : float
            Radius around lensed images to exclude (in pixels).
        vminmax : list of float, optional
            Display bounds `[vmin, vmax]` for visualization plot.
        """
        img_mask = np.ones(self.datacube_whitelight.shape)
        for l in self.img_locations:
            img_mask *= mask_circle(l[0], l[1], img_size, img_mask.shape)
        img_mask = (~img_mask.astype(bool)).astype(float)

        img_mask_3d = np.array([img_mask for _ in np.arange(self.datacube.shape[-1])])
        img_mask_3d = np.moveaxis(img_mask_3d, [0], [2])

        self.aperature_spec = np.nansum(
            np.nansum((self.datacube * img_mask_3d * self.mask_3d), axis=0), axis=0
        )

        pltimage = self.datacube_whitelight * self.mask * img_mask
        pltimage -= np.nanmedian(pltimage)
        plt.figure(figsize=(8, 8))
        plt.imshow(np.rot90((pltimage).T, 3), vmin=vminmax[0], vmax=vminmax[1])

        plt.gca().invert_yaxis()
        plt.gca().invert_xaxis()
        plt.show()

    def get_initial_spec_fit(
        self, restwave_peaks, init_spec_params, rewrite_zs=True, adjust_slope=False, line_types=None,
        line_profiles=None,
    ):
        """
        Fit emission/absorption line template model to extracted aperture spectrum.

        Parameters
        ----------
        restwave_peaks : list of float
            Rest-frame peak wavelengths for the spectral lines (Angstroms).
        init_spec_params : list of float
            Initial parameters `[z, sigma_ang, amp_0, ratio_1, ..., shape_params..., (m, b)]`. For
            absorption lines `amp_0` and the ratios are positive depths; the sign comes from
            `line_types`. `shape_params` are the global line-shape parameters for non-Gaussian
            `line_profiles` (see `line_shape_param_names`); none for all-Gaussian lines.
        rewrite_zs : bool, default=True
            If True, update `self.zs` attribute with best-fit redshift.
        adjust_slope : bool, default=False
            If True, include linear slope and baseline offset parameters in template.
        line_types : None, str, or list of str, optional
            If given, overrides `self.line_types` (and recomputes the white-light image).
        line_profiles : None, str, or list of str, optional
            If given, overrides `self.line_profiles`.
        """
        if line_types is not None:
            self.set_line_types(line_types)
        if line_profiles is not None:
            self.set_line_profiles(line_profiles)
        self.restwave_peaks = restwave_peaks
        line_types_to_signs(getattr(self, "line_types", None), len(restwave_peaks))  # validate
        n_expected = 3 + len(restwave_peaks) - 1 + self.n_line_shape_params + (2 if adjust_slope else 0)
        if len(init_spec_params) != n_expected:
            raise ValueError(
                f"init_spec_params has {len(init_spec_params)} entries; expected {n_expected} "
                f"([z, sigma, amp_0] + {len(restwave_peaks) - 1} ratios + line-shape params "
                f"{self.line_shape_param_names}" + (" + (m, b)" if adjust_slope else "") + ")."
            )

        init_spec = self.gen_2d_spec(init_spec_params, adjust_slope)

        def min_fnc(x):
            return np.sum(
                (self.aperature_spec - (self.gen_2d_spec(x, adjust_slope))) ** 2
            )

        self.init_spec_fit = minimize(min_fnc, init_spec_params).x
        # Widths enter the shapes as |value|; store them as positive numbers
        self.init_spec_fit[1] = np.abs(self.init_spec_fit[1])
        i_shape = 3 + len(restwave_peaks) - 1
        for k, name in enumerate(self.line_shape_param_names):
            if name.endswith("_gamma"):
                self.init_spec_fit[i_shape + k] = np.abs(self.init_spec_fit[i_shape + k])

        plt.plot(self.wavelength, self.aperature_spec, c="blue", label="aperture data")
        plt.plot(self.wavelength, init_spec, ls="--", c="red", label="initial fit")
        plt.plot(
            self.wavelength,
            self.gen_2d_spec(self.init_spec_fit, adjust_slope),
            c="orange",
            label="aperture fit",
        )
        plt.xlabel("Observed wavelength (Angstrom)")
        plt.legend()

        if rewrite_zs:
            self.zs = self.init_spec_fit[0]
        print(self.init_spec_fit)

    def gen_2d_spec(self, params, slope=False, wavelength_range=None):
        """
        Generate 1D emission/absorption line spectral model evaluated across wavelength array.

        Parameters
        ----------
        params : list or array-like
            Parameters formatted as `[z, sigma_ang, amp_0, ratio_1, ..., shape_params..., (m, b)]`
            (see `spec_fit_parts`).
        slope : bool, default=False
            Whether linear baseline slope `m` and intercept `b` are included in params.
        wavelength_range : numpy.ndarray, optional
            Custom 1D wavelength array to evaluate model on. Defaults to `self.wavelength`.

        Returns
        -------
        numpy.ndarray
            Modeled flux array across `wavelength_range`.
        """
        parts = self.spec_fit_parts(params, slope=slope)
        if wavelength_range is None:
            wavelength_range = self.wavelength
        return self._line_spectrum(
            wavelength_range, parts["z"], parts["sigma"], parts["amp"], parts["ratios"], parts["shape_params"]
        ) + (np.asarray(wavelength_range) - np.mean(self.wavelength)) * parts["m"] + parts["b"]

    def gen_2d_spec_fixratios(self, params):
        """
        Generate spectral model fixing line flux ratios and line-shape parameters to `self.init_spec_fit`.

        Parameters
        ----------
        params : list or array-like
            Parameters `[z, sigma_ang, amp_0]`.

        Returns
        -------
        numpy.ndarray
            Modeled flux array evaluated over `self.wavelength`.
        """
        fixed = self.spec_fit_parts()
        return self._line_spectrum(
            self.wavelength, params[0], params[1], params[2], fixed["ratios"], fixed["shape_params"]
        )

    def _line_spectrum(self, wave, z, sigma, amp, ratios, shape_params):
        """
        Signed sum of line shapes `amp * sum_i sign_i * ratio_i * shape_i(w - lambda_i (1 + z))`.
        """
        centers = np.array(self.restwave_peaks) * (1 + z)
        weights = amp * np.asarray(ratios) * self.line_signs
        return line_template(
            np.asarray(wave, dtype=float), centers, weights, sigma, self.line_profile_list, shape_params
        )

    def add_aux_info(self, add_aux):
        """
        Merge additional dictionary items into `aux_info`.

        Parameters
        ----------
        add_aux : dict
            Dictionary of metadata entries to add or update.
        """
        self.aux_info = {**self.aux_info, **add_aux}

