"""
3D IFU Lensing modeling module (IFULModel).

This module provides the core `IFULModel` class, which evaluates 3D lensed spectroscopic data cubes,
models velocity/dispersion/flux distributions on the source plane, performs ray-shooting, handles
Voronoi spatial binning, and calculates likelihood residuals and image diagnostics.
"""

import numpy as np
import scipy as sp
import copy
import gc
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.cm as cm
from scipy.stats import norm
from scipy.optimize import minimize
import lenstronomy.Util.class_creator as class_creator
from lenstronomy.Util import param_util
from powerbin import PowerBin
from tqdm import tqdm
import astropy.units as u
from astropy.cosmology import FlatLambdaCDM

from lenstronomy.LightModel.Profiles.shapelets import ShapeletSet
from lenstronomy.Util import param_util
import math

from .util import *
from .image_set import *
from .flat_modeling import *


class IFULModel:
    """
    3D IFU Lensing Model class combining 2D lens light models with source plane kinematics and spectra.

    Attributes
    ----------
    imset : ImageSet
        ImageSet instance containing the 3D data cube and noise characteristics.
    sourceplane_size : int
        Pixel resolution of the source-plane grid.
    num_bins : int
        Number of Voronoi spatial bins on the source plane (0 if binning disabled).
    num_rsersics : float
        Radius multiplier in Sersic scale lengths for source-plane grid bounds.
    init_fitting_seq : Lenstronomy FittingSequence
        Fitting sequence reference from `FlatModel`.
    spectral_res : float
        Spectral resolution R = lambda / delta_lambda of the instrument.
    constant_val : float
        Baseline constant offset value for kinematic profiles.
    iful_profiles : list of str
        Profile specification names `[v_los_profile, v_disp_profile, flux_profile]`.
    equal_weight_voronoi : bool
        Whether equal weight Voronoi binning is enabled.
    d_s : float
        Angular diameter distance to the source in kpc.
    imModel_classcreator : Lenstronomy ImageModel
        Base Lenstronomy ImageModel creator instance.
    immodel_init : Lenstronomy ImageModel
        Initialized Lenstronomy ImageModel with linear solver solved.
    sm_init : SourceMapping
        Source mapping object from Lenstronomy for ray-shooting.
    init_sersic_amp : float
        Initial Sersic flux amplitude from 2D fit.
    len_model_numparams : int
        Number of free lens model parameters.
    v_los_fnc, v_los_numparams : callable, int
        Line-of-sight velocity function and parameter count.
    v_disp_fnc, v_disp_numparams : callable, int
        Velocity dispersion function and parameter count.
    flx_fnc, flx_numparams : callable, int
        Flux surface brightness function and parameter count.
    obs_datacube : numpy.ndarray
        Transposed observed datacube array of shape (N_wave, N_x, N_y).
    datacube_mask : numpy.ndarray
        Transposed 3D mask array.
    datacube_unc : numpy.ndarray
        Uncertainty 3D array matching datacube shape.
    central_wave : float
        Central observed wavelength in Angstroms.
    init_lenstronomy_args : list
        Vectorized Lenstronomy initial arguments list.
    init_x_source_vals, init_y_source_vals : numpy.ndarray
        Source plane position coordinates resulting from ray shooting the image grid.
    """

    def __init__(
        self,
        imageset,
        flatmodel,
        iful_profiles,
        sourceplane_size,
        num_bins,
        num_rsersics,
        spectral_res,
        equal_weight_voronoi=False,
        constant_val=0.0,
        d_s=None,
        free_line_shape_params=False,
    ):
        """
        Initialize an IFULModel object.

        Parameters
        ----------
        imageset : ImageSet
            ImageSet object containing the data cube and auxiliary parameters.
        flatmodel : FlatModel
            FlatModel instance providing the 2D lens and source fit initializations.
        iful_profiles : list of str
            Profile names for line-of-sight velocity, velocity dispersion, and flux surface brightness.
        sourceplane_size : int
            Size of the source plane grid (e.g. 100).
        num_bins : int
            Target number of Voronoi bins.
        num_rsersics : float
            Source plane domain radius factor.
        spectral_res : float
            Instrument spectral resolution (R = lambda / delta_lambda).
        equal_weight_voronoi : bool, default=False
            If True, perform equal weight Voronoi binning.
        constant_val : float, default=0.0
            Constant offset value for kinematic profiles.
        d_s : float, optional
            Angular diameter distance to source in kpc. Calculated from redshift if None.
        free_line_shape_params : bool, default=False
            If True, the global line-shape parameters of non-Gaussian `imageset.line_profiles`
            (e.g. VOIGT `gamma`, GAUSS_HERMITE `h3, h4`) are free parameters, placed after the
            velocity dispersion parameters in the fitted parameter vector. If False they are
            held fixed at their values in `imageset.init_spec_fit`. See `line_shape_param_names`
            and `init_line_shape_params`.
        """
        self.imset = imageset
        self.sourceplane_size = sourceplane_size
        self.num_bins = num_bins
        self.num_rsersics = num_rsersics
        self.init_fitting_seq = flatmodel.init_fitting_seq
        self.spectral_res = spectral_res
        self.constant_val = constant_val
        self.iful_profiles = iful_profiles
        self.equal_weight_voronoi = equal_weight_voronoi
        self.free_line_shape_params = free_line_shape_params

        # Angular diameter distance D_s only used if using a BH profile
        if d_s is None:
            self.d_s = FlatLambdaCDM(H0=70, Om0=0.3).angular_diameter_distance(imageset.zs).to(u.kpc).value
        else:
            self.d_s = d_s

        if "SERSIC" not in iful_profiles:
            self.init_fitting_seq.fit_sequence(
                [
                    ["update_settings", {"source_add_fixed": [[0, ["n_sersic"]]]}],
                ]
            )

        self.imModel_classcreator = class_creator.create_im_sim(
            self.init_fitting_seq.multi_band_list,
            "multi-linear",
            self.init_fitting_seq._updateManager.kwargs_model,
            bands_compute=None,
            linear_solver=False,
            image_likelihood_mask_list=np.array([imageset.mask]),
        )
        kwargs_params = copy.deepcopy(flatmodel.init_pso_fit)
        kwargs_params.pop("kwargs_tracer_source", None)

        self.immodel_init = copy.deepcopy(self.imModel_classcreator)
        self.immodel_init.image_linear_solve(inv_bool=True, **kwargs_params)

        # Extract source mapping handler from Lenstronomy image model
        self.sm_init = (self.immodel_init._imageModel_list if hasattr(self.immodel_init, "_imageModel_list") else self.immodel_init._image_model_list)[0].source_mapping

        self.get_sourceplane_img(flatmodel)

        # Set up Voronoi spatial binning if requested
        if np.sum(["VORONOI" in s for s in self.iful_profiles]) >= 1 and self.equal_weight_voronoi:
            source_fluxes_arg = copy.deepcopy(self.source_fluxes)
            source_fluxes_arg[~np.isnan(source_fluxes_arg)] = 1.
            self.voronoi_given_nbins(
                num_bins,
                np.nanmax(source_fluxes_arg) * 2,
                np.nansum(source_fluxes_arg) / np.sum(~np.isnan(source_fluxes_arg)) ** 0.5 / 2,
                flatmodel.init_pso_fit["kwargs_source"],
                source_fluxes_arg
            )
        elif np.sum(["VORONOI" in s for s in self.iful_profiles]) >= 1:
            source_fluxes_arg = np.log10(copy.deepcopy(self.source_fluxes))
            self.voronoi_given_nbins(
                num_bins,
                np.nanmax(source_fluxes_arg) * 2,
                np.nansum(source_fluxes_arg) / np.sum(~np.isnan(source_fluxes_arg)) ** 0.5 / 2,
                flatmodel.init_pso_fit["kwargs_source"],
                source_fluxes_arg
            )
        else:
            self.num_bins = 0

        self.init_sersic_amp = flatmodel.init_pso_fit["kwargs_source"][0]["amp"]

        self.len_model_numparams = self.init_fitting_seq.param_class.num_param()[0]
        self.v_los_fnc, self.v_los_numparams = self.decide_profiles_fnc(
            iful_profiles[0], self.num_bins
        )
        self.v_disp_fnc, self.v_disp_numparams = self.decide_profiles_fnc(
            iful_profiles[1], self.num_bins
        )
        self.flx_fnc, self.flx_numparams = self.decide_profiles_fnc(
            iful_profiles[2], self.num_bins
        )

        self.obs_datacube = np.transpose(self.imset.datacube, (2, 0, 1))

        self.datacube_mask = np.transpose(self.imset.mask_3d, (2, 0, 1))
        
        # Calculate 3D uncertainty map combining read noise and Poisson noise
        exptime = self.imset.aux_info.get("exptime", 1.0)
        poisson_obs = np.maximum(self.obs_datacube, 0.0) / exptime
        datacube_variance = (self.imset.brms_3d)**2 + (poisson_obs)
        datacube_variance = np.where(
            np.isnan(datacube_variance) | (datacube_variance <= 0),
            1e10,
            datacube_variance
        )
        self.datacube_unc = np.sqrt(datacube_variance)

        self.central_wave = np.mean(self.imset.wavelength)

        self.init_lenstronomy_args = self.init_fitting_seq.param_class.kwargs2args(
            **flatmodel.init_pso_fit
        )

        # Ray shoot pixel coordinates to source plane coordinates
        ra_grid, dec_grid = (self.immodel_init._imageModel_list if hasattr(self.immodel_init, "_imageModel_list") else self.immodel_init._image_model_list)[
            0
        ].ImageNumerics.coordinates_evaluate
        self.init_x_source_vals, self.init_y_source_vals = (
            self.sm_init._lens_model.ray_shooting(
                ra_grid, dec_grid, kwargs_params["kwargs_lens"]
            )
        )


    def get_num_free_params(self, linear_solve=False):
        """
        Compute total number of free parameters for the IFULModel.

        Parameters
        ----------
        linear_solve : bool, default=False
            If True, flux parameters are solved analytically via NNLS rather than fit as free optimizer parameters.

        Returns
        -------
        int
            Total count of free parameters.
        """
        num_params = (
            self.len_model_numparams
            + self.v_los_numparams
            + self.v_disp_numparams
            + self.line_shape_numparams
        )
        # If we are linearly solving for flux, they aren't free parameters in the optimizer
        if not linear_solve:
            num_params += self.flx_numparams
        elif self.iful_profiles[-1].startswith("SHAPELETS"):
            num_params += 1
        return num_params

    @property
    def line_shape_param_names(self):
        """
        list of str : Names of the global line-shape parameters (see `ImageSet.line_shape_param_names`).
        """
        return self.imset.line_shape_param_names

    @property
    def init_line_shape_params(self):
        """
        numpy.ndarray : Line-shape parameters from `imageset.init_spec_fit` (useful as initial values
        when `free_line_shape_params` is True).
        """
        return self.imset.spec_fit_parts()["shape_params"]

    @property
    def line_shape_numparams(self):
        """
        int : Number of free line-shape parameters in the fitted vector (0 unless `free_line_shape_params`).
        """
        if getattr(self, "free_line_shape_params", False):
            return self.imset.n_line_shape_params
        return 0

    def get_sourceplane_img(self, flatmodel):
        """
        Evaluate surface brightness on a source-plane grid bounded by Sersic radius.

        Parameters
        ----------
        flatmodel : FlatModel
            FlatModel instance containing initial Sersic source kwargs parameters.
        """
        self.sourcecenter = np.array(
            [
                flatmodel.init_pso_fit["kwargs_source"][0]["center_x"],
                flatmodel.init_pso_fit["kwargs_source"][0]["center_y"],
            ]
        )
        center_pixel = self.sourceplane_size // 2
        dict_sersic = copy.deepcopy(flatmodel.init_pso_fit["kwargs_source"][0])

        dpix_mult = 1.0
        not_valid = True

        while not_valid:
            dpix = (
                dict_sersic["R_sersic"]
                / self.sourceplane_size
                * 2
                * self.num_rsersics
                * dpix_mult
            )

            pixel_locations = []
            values = []

            teste1 = dict_sersic["e1"]
            teste2 = dict_sersic["e2"]

            source_img = np.zeros((self.sourceplane_size, self.sourceplane_size))
            for x in np.arange(self.sourceplane_size):
                for y in np.arange(self.sourceplane_size):
                    centered_x, centered_y = (
                        (x - center_pixel) * dpix,
                        (y - center_pixel) * dpix,
                    )

                    xval = self.sourcecenter[0] + centered_x
                    yval = self.sourcecenter[1] + centered_y

                    x_, y_ = param_util.transform_e1e2_product_average(
                        centered_x, centered_y, teste1, teste2, center_x=0, center_y=0
                    )
                    d = (x_**2 + y_**2) ** 0.5

                    v = self.sm_init._light_model.surface_brightness(
                        xval, yval, [dict_sersic]
                    )

                    if d >= dict_sersic["R_sersic"] * self.num_rsersics:
                        source_img[x, y] = np.nan
                        continue

                    pixel_locations += [[x, y]]
                    values += [v]

                    source_img[x, y] = v

            pixel_locations = np.array(pixel_locations)
            values = np.array(values)

            not_valid = not is_border_all_nan(source_img)
            if not_valid:
                dpix_mult += 0.01

        self.pixel_locations = pixel_locations
        self.source_fluxes = values
        self.dpix = dpix

    def voronoi_given_nbins(self, target_y, low, high, kwargs_source, source_fluxes_arg, epsilon=1e-7):
        """
        Perform Voronoi binning on source-plane grid targeting a specified number of bins.

        Parameters
        ----------
        target_y : int
            Target number of Voronoi bins.
        low : float
            Lower search bound for target bin capacity.
        high : float
            Upper search bound for target bin capacity.
        kwargs_source : list of dict
            Lenstronomy source light parameters.
        source_fluxes_arg : numpy.ndarray
            Flux or signal-to-noise values per pixel used for Voronoi binning capacity.
        epsilon : float, default=1e-7
            Bisection convergence tolerance threshold.
        """
        xy = np.column_stack((self.pixel_locations.T[1], self.pixel_locations.T[0]))

        def capacity_spec(index):
            sn = np.sum(source_fluxes_arg[index]) / np.sqrt(len(index))
            return sn**2

        # Bisection search to match target number of Voronoi bins
        while (high - low) > epsilon:
            mid = low + (high - low) / 2.0
            pow_bin = PowerBin(
                xy,
                capacity_spec,
                target_capacity=mid**2,
                pixelsize=None,
                verbose=0,
                regul=True,
            )
            mid_y = len(pow_bin.xybin)
            if mid_y == target_y:
                break
            elif mid_y < target_y:
                high = mid
            else:
                low = mid

        pow_bin = PowerBin(
            xy,
            capacity_spec,
            target_capacity=mid**2,
            pixelsize=None,
            verbose=0,
            regul=True,
        )
        pow_bin.plot(capacity_scale='sqrt')

        bin_number = pow_bin.bin_num
        y_gen = pow_bin.xybin[:, 0]
        x_gen = pow_bin.xybin[:, 1]
        y_bar = pow_bin.xybin[:, 0]
        x_bar = pow_bin.xybin[:, 1]
        sn = np.sqrt(pow_bin.bin_capacity)
        nPixels = pow_bin.npix
        scale = None

        self.init_bin_sourceflux = self.sm_init._light_model.surface_brightness(
            self.sourcecenter[0] + (x_bar - self.sourceplane_size // 2) * self.dpix,
            self.sourcecenter[1] + (y_bar - self.sourceplane_size // 2) * self.dpix,
            kwargs_source,
        )

        x_, y_ = param_util.transform_e1e2_product_average(
            (x_gen - self.sourceplane_size // 2) * self.dpix,
            (y_gen - self.sourceplane_size // 2) * self.dpix,
            kwargs_source[0]["e1"],
            kwargs_source[0]["e2"],
            center_x=0,
            center_y=0,
        )
        points_rot = rotate_points(
            np.array([x_, y_]).T, kwargs_source[0]["e1"], kwargs_source[0]["e2"]
        )
        x_, y_ = points_rot[:, 0], points_rot[:, 1]

        self.x_bins = x_ / kwargs_source[0]["R_sersic"]
        self.y_bins = y_ / kwargs_source[0]["R_sersic"]
        self.num_bins = len(self.y_bins)

    def given_ra_dec_return_bin_no(
        self, x_source, y_source, source_params, return_dist=False
    ):
        """
        Map source-plane (x, y) coordinates to nearest Voronoi bin index.

        Parameters
        ----------
        x_source : float or numpy.ndarray
            Source plane x coordinates.
        y_source : float or numpy.ndarray
            Source plane y coordinates.
        source_params : dict
            Source model parameters (center, e1, e2, R_sersic).
        return_dist : bool, default=False
            If True, also return array of radial distances from source center.

        Returns
        -------
        numpy.ndarray or tuple of (numpy.ndarray, numpy.ndarray)
            Voronoi bin index array (and radial distances if return_dist=True).
        """
        x_ra, y_dec = param_util.transform_e1e2_product_average(
            x_source - source_params["center_x"],
            y_source - source_params["center_y"],
            source_params["e1"],
            source_params["e2"],
            center_x=0,
            center_y=0,
        )
        points_rot = rotate_points(
            np.array([x_ra, y_dec]).T, source_params["e1"], source_params["e2"]
        )
        x_ra, y_dec = points_rot[:, 0], points_rot[:, 1]

        x_ra, y_dec = (x_ra, y_dec) / source_params["R_sersic"]

        dists = (x_ra**2 + y_dec**2) ** 0.5 * source_params["R_sersic"]
        res = find_closest_point_indices(
            np.array([self.x_bins, self.y_bins]).T,
            np.array([x_ra, y_dec]).T,
            self.num_rsersics,
        )

        if return_dist:
            return res, dists
        return res


    def unit_line_profile(self, z_los, sigma_total, shape_params=None):
        """
        Evaluate the signed, unit-amplitude line profile for every source-plane pixel.

        Each line i contributes `sign_i * ratio_i * shape_i(w - lambda_i (1 + z); sigma, shape_params)`,
        where `sign_i` is +1 for emission and -1 for absorption lines (`ImageSet.line_types`) and
        `shape_i` is the peak-normalized line shape from `ImageSet.line_profiles` (Gaussian by
        default; see `iful.util.line_shape`), so the flux profile multiplying this template is a
        positive line strength / depth.

        Parameters
        ----------
        z_los : numpy.ndarray
            Redshift per pixel, shape (N_pix,).
        sigma_total : numpy.ndarray
            Total (intrinsic + instrumental) Gaussian line width in Angstroms per pixel, shape (N_pix,).
        shape_params : array-like, optional
            Global line-shape parameters. Defaults to the values in `imageset.init_spec_fit`.

        Returns
        -------
        numpy.ndarray
            Line profile array of shape (N_pix, N_wave); rows with invalid z or sigma are zero.
        """
        w = self.imset.wavelength
        parts = self.imset.spec_fit_parts()
        if shape_params is None:
            shape_params = parts["shape_params"]
        rp = np.array(self.imset.restwave_peaks)
        weights = parts["ratios"] * self.imset.line_signs

        sig_safe = np.where(np.isnan(sigma_total) | (sigma_total <= 0), 1.0, sigma_total)
        z_safe = np.where(np.isnan(z_los), 0.0, z_los)
        centers = rp[np.newaxis, np.newaxis, :] * (1.0 + z_safe[:, np.newaxis, np.newaxis])
        profile = line_template(
            w[np.newaxis, :], centers, weights, sig_safe[:, np.newaxis],
            self.imset.line_profile_list, shape_params,
        )

        nan_mask = np.isnan(z_los) | np.isnan(sigma_total) | (sigma_total <= 0)
        profile[nan_mask] = 0.0
        return profile

    def generate_residuals(self, all_fitted_params, return_datacube=False, linear_solve=False, vd_plots=False, trim_vd_plot=0):
        """
        Evaluate 3D datacube model residuals (chi-squared loss) for a set of input parameters.

        Parameters
        ----------
        all_fitted_params : array-like
            Concatenated list of fitted parameters `[lens_params, v_los_params, v_disp_params, (flux_params)]`.
        return_datacube : bool, default=False
            If True, return modeled 3D datacube (and flx_params if linear_solve is True).
        linear_solve : bool, default=False
            If True, solve for flux amplitudes analytically via non-negative least squares (NNLS).
        vd_plots : bool, default=False
            If True, generate kinematic (v_los, v_disp, flux) diagnostic plots.
        trim_vd_plot : int, default=0
            Number of border pixels to crop out when displaying velocity dispersion plots.

        Returns
        -------
        float or tuple
            Chi-squared loss value `res` (or `(res, model_datacube)` or `(res, model_datacube, flx_params)`).
        """
        assert self.get_num_free_params(linear_solve=linear_solve) == len(all_fitted_params)

        # Layout: [lens, v_los, v_disp, (free line-shape params), flux]
        i_vlos = self.len_model_numparams
        i_vdisp = i_vlos + self.v_los_numparams
        i_shape = i_vdisp + self.v_disp_numparams
        i_flx = i_shape + self.line_shape_numparams

        lens_model_params = all_fitted_params[:i_vlos]
        v_los_params = all_fitted_params[i_vlos:i_vdisp]
        v_disp_params = all_fitted_params[i_vdisp:i_shape]
        if self.line_shape_numparams > 0:
            line_shape_params = np.asarray(all_fitted_params[i_shape:i_flx], dtype=float)
        else:
            line_shape_params = None  # fixed at imageset.init_spec_fit

        # If linear_solve is True, flx_params are omitted because we solve for them analytically
        # (SHAPELETS keeps its leading scale parameter as the last entry).
        if linear_solve and not self.iful_profiles[-1].startswith("SHAPELETS"):
            flx_params_base = []
            num_linparam = self.flx_numparams
        elif linear_solve and self.iful_profiles[-1].startswith("SHAPELETS"):
            flx_params_base = list(all_fitted_params[i_flx:])
            num_linparam = self.flx_numparams - 1
        else:
            flx_params_base = list(all_fitted_params[i_flx:])
            num_linparam = 0
            flx_params = np.array(flx_params_base)

        kwargs_lenstronomy = self.init_fitting_seq.param_class.args2kwargs(lens_model_params)
        kwargs_lenstronomy.pop("kwargs_tracer_source", None)

        if np.any((np.array(self.init_lenstronomy_args) - np.array(lens_model_params)) ** 2 > 1e-8):
            immodel = copy.deepcopy(self.imModel_classcreator)
            immodel.image_linear_solve(inv_bool=True, **kwargs_lenstronomy)
            immodel = (immodel._imageModel_list if hasattr(immodel, "_imageModel_list") else immodel._image_model_list)[0]

            sm = immodel.source_mapping
            ra_grid, dec_grid = immodel.ImageNumerics.coordinates_evaluate
            x_source_vals, y_source_vals = sm._lens_model.ray_shooting(ra_grid, dec_grid, kwargs_lenstronomy["kwargs_lens"])

        else:
            immodel = (self.immodel_init._imageModel_list if hasattr(self.immodel_init, "_imageModel_list") else self.immodel_init._image_model_list)[0]
            x_source_vals, y_source_vals = (self.init_x_source_vals, self.init_y_source_vals,)
            sm = self.sm_init

        if self.num_bins > 0:
            binno = self.given_ra_dec_return_bin_no(x_source_vals, y_source_vals, kwargs_lenstronomy["kwargs_source"][0])
        else:
            binno = np.ones(x_source_vals.shape)
            
        aux_params = [kwargs_lenstronomy["kwargs_source"], sm, self.constant_val, self.d_s]

        c = 299792
        z_los = self.v_los_fnc(
            x_source_vals, y_source_vals, binno, aux_params, v_los_params
        ) / c
        v_disp = self.v_disp_fnc(
            x_source_vals, y_source_vals, binno, aux_params, v_disp_params
        )

        sigma_model = v_disp * self.central_wave / c
        sigma_total = (
            sigma_model**2 + (self.central_wave / (2.355 * self.spectral_res)) ** 2
        ) ** 0.5

        # ==========================================
        # LINEAR INVERSION BLOCK
        # ==========================================
        if linear_solve:
            unit_source_light = self.unit_line_profile(z_los, sigma_total, line_shape_params)

            mask_bool = self.datacube_mask.astype(bool)
            valid_pixels = mask_bool # Keeping your custom masking rule
            
            # Count pixels to pre-allocate exact matrix size
            num_valid_pixels = np.sum(valid_pixels)
            
            # Cast W and b_data down to 32-bit floats
            if isinstance(self.datacube_unc, np.ndarray):
                W = (1.0 / self.datacube_unc).astype(np.float32)
                b_data = (self.obs_datacube[valid_pixels] * W[valid_pixels]).astype(np.float32)
            else:
                W = (1.0 / self.datacube_unc).astype(np.float32)
                b_data = (self.obs_datacube[valid_pixels] * W).astype(np.float32)

            # Pre-allocate A_matrix as a 32-bit float array
            A_matrix = np.empty((num_valid_pixels, num_linparam), dtype=np.float32)
            
            for k in range(num_linparam):
                test_flx = np.zeros(num_linparam)
                test_flx[k] = 1.0 
                test_flx = np.array(flx_params_base + list(test_flx))
                basis_flxs = self.flx_fnc(x_source_vals, y_source_vals, binno, aux_params, test_flx)
                basis_source_light = np.nan_to_num(unit_source_light * basis_flxs[:, np.newaxis], nan=0.0)
                
                basis_datacube = np.zeros_like(self.obs_datacube)
                for ii in range(basis_source_light.shape[1]):
                    basis_datacube[ii] = immodel.ImageNumerics.re_size_convolve(
                        basis_source_light[:, ii], unconvolved=False
                    )
                
                # Assign directly to pre-allocated matrix and ensure it's a 32-bit float
                if isinstance(self.datacube_unc, np.ndarray):
                    A_matrix[:, k] = (basis_datacube[valid_pixels] * W[valid_pixels]).astype(np.float32)
                else:
                    A_matrix[:, k] = (basis_datacube[valid_pixels] * W).astype(np.float32)
                
                # Aggressive memory cleanup
                del basis_source_light
                del basis_datacube
                if k % 10 == 0:
                    gc.collect()
            
            try:
                # Cholesky NNLS for extreme speedup on large matrices
                C = A_matrix.T @ A_matrix
                C.flat[::num_linparam + 1] += 1e-12
                v = A_matrix.T @ b_data
                R = sp.linalg.cholesky(C, lower=False)
                d = sp.linalg.solve_triangular(R, v, trans='T', lower=False)
                flx_params, _ = sp.optimize.nnls(R, d)
            except sp.linalg.LinAlgError:
                flx_params, _ = sp.optimize.nnls(A_matrix, b_data)
            flx_params = np.array(list(flx_params_base) + list(flx_params))
            
            # Clean up the large matrix right after solving
            del A_matrix
            del W
            gc.collect()

        # ==========================================
        # STANDARD MODEL GENERATION
        # ==========================================
        flxs = self.flx_fnc(x_source_vals, y_source_vals, binno, aux_params, flx_params)

        # Absorption lines enter with a negative sign, so flxs is a positive line depth
        source_light = np.nan_to_num(
            self.unit_line_profile(z_los, sigma_total, line_shape_params) * flxs[:, np.newaxis], nan=0.0
        )

        model_datacube = []
        for ii in np.arange(source_light.shape[1]):
            model_datacube += [
                immodel.ImageNumerics.re_size_convolve(
                    source_light[:, ii], unconvolved=False
                )
            ]
        model_datacube = np.array(model_datacube)

        res = np.nansum(
            ((model_datacube - self.obs_datacube) ** 2 / self.datacube_unc**2) 
            * self.datacube_mask
        )

        if vd_plots:
            if self.iful_profiles[0] in ["ARCTAN", "TANH", "MULTIPARAM"]:
                v_sys = v_los_params[-1]
            else:
                v_sys = self.imset.zs * c

            valid_mask = ~np.isnan(z_los) & ~np.isnan(v_disp)
            v_rel_valid = np.where(valid_mask, z_los * c - v_sys, 0.0)
            indicator = valid_mask.astype(float)

            magn = immodel.ImageNumerics.re_size_convolve(indicator, unconvolved=False)
            v_conv = immodel.ImageNumerics.re_size_convolve(v_rel_valid, unconvolved=False)

            with np.errstate(divide="ignore", invalid="ignore"):
                v_los_plot = np.where(magn > 1e-4, v_conv / magn, np.nan)

            vd_valid = np.where(valid_mask, v_disp, 0.0)
            vd_valid_flat = vd_valid[valid_mask]
            p99 = np.percentile(vd_valid_flat, 99.99) if len(vd_valid_flat) > 0 else 500
            mean_vd = np.mean(vd_valid_flat) if len(vd_valid_flat) > 0 else 50
            vd_clean = np.array([v if v < p99 else mean_vd for v in vd_valid])

            vd_conv = immodel.ImageNumerics.re_size_convolve(vd_clean**2, unconvolved=False)
            with np.errstate(divide="ignore", invalid="ignore"):
                vd_plot = np.where(magn > 1e-4, (vd_conv / magn) ** 0.5, np.nan)

            diag_plots = np.array([v_los_plot, vd_plot])

            # binary_mask = np.where(np.sum(model_datacube, axis=0) > , 1.0, np.nan)

            # Calculate physical scale and extent
            pixscale = self.imset.pixscale
            if pixscale < 1e-3:
                pixscale_arcsec = pixscale * 3600.0
            else:
                pixscale_arcsec = pixscale
            
            N_x, N_y = diag_plots[0, :, :].shape
            half_x = (N_x / 2.0) * pixscale_arcsec
            half_y = (N_y / 2.0) * pixscale_arcsec
            extent = [half_x, -half_x, -half_y, half_y]

            fig, axs = plt.subplots(1, 3, figsize=(18, 5))
            
            col = axs[0].imshow(diag_plots[0, :, :], cmap="bwr", extent=extent)
            axs[0].invert_yaxis()
            axs[0].set_xlabel("RA offset (arcsecs)")
            axs[0].set_ylabel("Dec offset (arcsecs)")
            fig.colorbar(col, ax=axs[0], label="LOS (convolved)")

            vd_plot = diag_plots[1, :, :]

            if trim_vd_plot > 0:
                vd_plot[:trim_vd_plot, :] = np.nan
                vd_plot[-trim_vd_plot:, :] = np.nan
                vd_plot[:, :trim_vd_plot] = np.nan
                vd_plot[:, -trim_vd_plot:] = np.nan
                
            col = axs[1].imshow(vd_plot, extent=extent)
            axs[1].invert_yaxis()
            axs[1].set_xlabel("RA offset (arcsecs)")
            # axs[1].set_ylabel("Dec offset (arcsecs)")
            fig.colorbar(col, ax=axs[1], label="velocity dispersion (convolved)")
            
            wl_sign = self.imset.whitelight_sign
            col = axs[2].imshow(wl_sign * np.sum(model_datacube, axis=0), extent=extent)
            axs[2].invert_yaxis()
            axs[2].set_xlabel("RA offset (arcsecs)")
            # axs[2].set_ylabel("Dec offset (arcsecs)")
            fig.colorbar(col, ax=axs[2], label="absorbed flux" if wl_sign < 0 else "flux")
        
        if return_datacube:
            if linear_solve:
                return res, model_datacube, flx_params
            return res, model_datacube
        return res

    def generate_image_residuals(self, all_fitted_params, return_image=False, linear_solve=False):
        """
        Evaluate 2D white-light image model residuals (chi-squared loss).

        Parameters
        ----------
        all_fitted_params : array-like
            Parameters vector containing `[lens_params, (flux_params)]`.
        return_image : bool, default=False
            If True, return modeled 2D white light image.
        linear_solve : bool, default=False
            If True, solve for flux amplitudes analytically via linear NNLS.

        Returns
        -------
        float or tuple
            Chi-squared loss value `res` (or `(res, model_image)` or `(res, model_image, flx_params)`).
        """
        # The number of expected parameters is just the lens parameters + flux parameters
        expected_params = self.len_model_numparams
        if not linear_solve:
            expected_params += self.flx_numparams
        elif self.iful_profiles[-1].startswith("SHAPELETS"):
            expected_params += 1
            
        assert expected_params == len(all_fitted_params), "Mismatch in number of fitted parameters."

        lens_model_params = all_fitted_params[: self.len_model_numparams]
        
        # Parse flux parameters without v_los or v_disp
        if linear_solve and not self.iful_profiles[-1].startswith("SHAPELETS"):
            flx_params_base = []
            num_linparam = self.flx_numparams
        elif linear_solve and self.iful_profiles[-1].startswith("SHAPELETS"):
            flx_params_base = list(all_fitted_params[-1:])
            num_linparam = self.flx_numparams - 1
        else:
            flx_params_base = list(all_fitted_params[self.len_model_numparams :])
            num_linparam = 0
            flx_params = np.array(flx_params_base)

        kwargs_lenstronomy = self.init_fitting_seq.param_class.args2kwargs(lens_model_params)
        kwargs_lenstronomy.pop("kwargs_tracer_source", None)

        if np.any((np.array(self.init_lenstronomy_args) - np.array(lens_model_params)) ** 2 > 1e-8):
            immodel = copy.deepcopy(self.imModel_classcreator)
            immodel.image_linear_solve(inv_bool=True, **kwargs_lenstronomy)
            immodel = (immodel._imageModel_list if hasattr(immodel, "_imageModel_list") else immodel._image_model_list)[0]

            sm = immodel.source_mapping
            ra_grid, dec_grid = immodel.ImageNumerics.coordinates_evaluate
            x_source_vals, y_source_vals = sm._lens_model.ray_shooting(ra_grid, dec_grid, kwargs_lenstronomy["kwargs_lens"])

        else:
            immodel = (self.immodel_init._imageModel_list if hasattr(self.immodel_init, "_imageModel_list") else self.immodel_init._image_model_list)[0]
            x_source_vals, y_source_vals = (self.init_x_source_vals, self.init_y_source_vals,)
            sm = self.sm_init

        if self.num_bins > 0:
            binno = self.given_ra_dec_return_bin_no(x_source_vals, y_source_vals, kwargs_lenstronomy["kwargs_source"][0])
        else:
            binno = np.ones(x_source_vals.shape)
            
        aux_params = [kwargs_lenstronomy["kwargs_source"], sm, self.constant_val, self.d_s]

        obs_image = self.imset.datacube_whitelight
        unc_image = self.imset.brms_2d
        mask_bool = self.imset.mask.astype(bool)

        # ==========================================
        # LINEAR INVERSION BLOCK
        # ==========================================
        
        if linear_solve:
            valid_pixels = mask_bool 
            
            # Count pixels to pre-allocate exact matrix size
            num_valid_pixels = np.sum(valid_pixels)
            
            # Cast W and b_data down to 32-bit floats
            W = (1.0 / np.sqrt(unc_image)).astype(np.float32)
            b_data = (obs_image[valid_pixels] * W).astype(np.float32)

            # Pre-allocate A_matrix as a 32-bit float array
            A_matrix = np.empty((num_valid_pixels, num_linparam), dtype=np.float32)
            
            for k in range(num_linparam):
                test_flx = np.zeros(num_linparam)
                test_flx[k] = 1.0 
                test_flx = np.array(flx_params_base + list(test_flx))
                basis_flxs = self.flx_fnc(x_source_vals, y_source_vals, binno, aux_params, test_flx)
                basis_flxs = np.nan_to_num(basis_flxs, nan=0.0)
                
                # Directly resize and convolve the 2D basis model
                basis_image = immodel.ImageNumerics.re_size_convolve(
                    basis_flxs, unconvolved=False
                )
                
                # Assign directly to pre-allocated matrix and ensure it's a 32-bit float
                A_matrix[:, k] = (basis_image[valid_pixels] * W).astype(np.float32)
                
                # Aggressive memory cleanup
                del basis_flxs
                del basis_image
                if k % 10 == 0:
                    gc.collect()
            
            try:
                # Cholesky NNLS for extreme speedup on large matrices
                C = A_matrix.T @ A_matrix
                C.flat[::num_linparam + 1] += 1e-12
                v = A_matrix.T @ b_data
                R = sp.linalg.cholesky(C, lower=False)
                d = sp.linalg.solve_triangular(R, v, trans='T', lower=False)
                flx_params, _ = sp.optimize.nnls(R, d)
            except sp.linalg.LinAlgError:
                flx_params, _ = sp.optimize.nnls(A_matrix, b_data)
            flx_params = np.array(list(flx_params_base) + list(flx_params))
            
            # Clean up the large matrix right after solving
            del A_matrix
            del W
            gc.collect()

        # ==========================================
        # STANDARD MODEL GENERATION
        # ==========================================
        flxs = self.flx_fnc(x_source_vals, y_source_vals, binno, aux_params, flx_params)
        flxs = np.nan_to_num(flxs, nan=0.0)

        # Generate single 2D model image
        model_image = immodel.ImageNumerics.re_size_convolve(
            flxs, unconvolved=False
        )

        res = np.nansum(
            ((model_image - obs_image) ** 2 / unc_image) 
            * self.imset.mask
        )

        if return_image:
            if linear_solve:
                return res, model_image, flx_params
            return res, model_image
        return res

    def generate_source_plots(self, all_fitted_params, image_size=None, dpix=None):
        """
        Generate diagnostic plots of line-of-sight velocity, dispersion, and flux maps on the source plane.

        Parameters
        ----------
        all_fitted_params : array-like
            Full fitted parameters vector.
        image_size : int, optional
            Source plane pixel resolution. Defaults to `self.sourceplane_size`.
        dpix : float, optional
            Pixel scale of source plane image. Defaults to `self.dpix`.
        """
        assert self.get_num_free_params() == len(all_fitted_params)

        if image_size is None:
            image_size = self.sourceplane_size
        if dpix is None:
            dpix = self.dpix

        lens_model_params = all_fitted_params[: self.len_model_numparams]
        v_los_params = all_fitted_params[
            self.len_model_numparams : self.len_model_numparams + self.v_los_numparams
        ]
        i_vdisp = self.len_model_numparams + self.v_los_numparams
        v_disp_params = all_fitted_params[i_vdisp : i_vdisp + self.v_disp_numparams]
        flx_params = all_fitted_params[-1 * self.flx_numparams :]

        kwargs_lenstronomy = self.init_fitting_seq.param_class.args2kwargs(
            lens_model_params
        )
        kwargs_lenstronomy.pop("kwargs_tracer_source", None)

        if np.any((np.array(self.init_lenstronomy_args) - np.array(lens_model_params)) ** 2 > 1e-8):
            immodel = copy.deepcopy(self.imModel_classcreator)
            immodel.image_linear_solve(inv_bool=True, **kwargs_lenstronomy)
            immodel = (immodel._imageModel_list if hasattr(immodel, "_imageModel_list") else immodel._image_model_list)[0]
            sm = immodel.source_mapping
        else:
            immodel = (self.immodel_init._imageModel_list if hasattr(self.immodel_init, "_imageModel_list") else self.immodel_init._image_model_list)[0]
            sm = self.sm_init

        # c = 299792
        delta_coor = (np.arange(image_size) - image_size / 2) * dpix

        v_los_img = np.zeros((image_size, image_size))
        v_disp_img = np.zeros((image_size, image_size))
        flxs_img = np.zeros((image_size, image_size))
        aux_params = [kwargs_lenstronomy["kwargs_source"], sm, self.constant_val, self.d_s]
        for ix, x in enumerate(
            kwargs_lenstronomy["kwargs_source"][0]["center_x"] + delta_coor
        ):
            for iy, y in enumerate(
                kwargs_lenstronomy["kwargs_source"][0]["center_y"] + delta_coor
            ):
                if self.num_bins > 0:
                    binno = self.given_ra_dec_return_bin_no(
                        np.array([x]),
                        np.array([y]),
                        kwargs_lenstronomy["kwargs_source"][0],
                    )
                else:
                    binno = 1

                v_los = self.v_los_fnc(np.array([x]), np.array([y]), binno, aux_params, v_los_params)[0]
                v_disp = self.v_disp_fnc(np.array([x]), np.array([y]), binno, aux_params, v_disp_params)[0]
                flxs = self.flx_fnc(np.array([x]), np.array([y]), binno, aux_params, flx_params)[0]

                if np.sum(np.isnan([v_los, v_disp, flxs])) > 0 or np.isnan(binno):
                    v_los_img[ix, iy] = np.nan
                    v_disp_img[ix, iy] = np.nan
                    flxs_img[ix, iy] = np.nan
                elif v_disp > 500:
                    v_los_img[ix, iy] = v_los
                    v_disp_img[ix, iy] = np.nan
                    flxs_img[ix, iy] = flxs
                else:
                    v_los_img[ix, iy] = v_los
                    v_disp_img[ix, iy] = v_disp
                    flxs_img[ix, iy] = flxs
        v_los_img -= np.nanmedian(v_los_img)

        half_x = (image_size / 2.0) * dpix
        half_y = (image_size / 2.0) * dpix
        extent = [half_x, -half_x, -half_y, half_y]

        fig, axs = plt.subplots(1, 3, figsize=(18, 5))
        
        col = axs[0].imshow(v_los_img, cmap="bwr", extent=extent)
        axs[0].invert_yaxis()
        axs[0].set_xlabel("RA offset (arcsecs)")
        axs[0].set_ylabel("Dec offset (arcsecs)")
        fig.colorbar(col, ax=axs[0], label="LOS Velocity [km/s]")

        try:
            cmap = cm.get_cmap('viridis').copy()
        except:
            cmap = mpl.colormaps['viridis']
        cmap.set_bad(color='black')

        # flat_idx = np.argsort(v_disp_img, axis=None)[-1:]
        # row_idx, col_idx = np.unravel_index(flat_idx, v_disp_img.shape)
        # v_disp_img[row_idx, col_idx] = np.nan

        col = axs[1].imshow(v_disp_img, cmap=cmap, extent=extent)
        axs[1].invert_yaxis()
        axs[1].set_xlabel("RA offset (arcsecs)")
        # axs[1].set_ylabel("Dec offset (arcsecs)")
        fig.colorbar(col, ax=axs[1], label="Velocity dispersion [km/s]")

        col = axs[2].imshow(np.log10(flxs_img), cmap=cmap, extent=extent)
        axs[2].invert_yaxis()
        axs[2].set_xlabel("RA offset (arcsecs)")
        # axs[2].set_ylabel("Dec offset (arcsecs)")
        fig.colorbar(col, ax=axs[2], label="log10 flux")
        plt.show()

    def decide_profiles_fnc(self, profile_name, num_bins):
        """
        Select profile calculation function and return parameter count for named profile.

        Parameters
        ----------
        profile_name : str
            Name of the profile (e.g. 'ARCTAN', 'SERSIC', 'VORONOI', 'POWER_LAW_BH', etc.).
        num_bins : int
            Number of Voronoi bins.

        Returns
        -------
        tuple of (callable, int)
            Static profile function reference and number of required parameters.
        """
        if profile_name == "VORONOI":
            return self.get_voronoi_v_given_xy_bin, num_bins
        elif profile_name == "ARCTAN":
            return self.get_arctan_v_given_xy_bin, 4
        elif profile_name == "SERSIC":
            return self.get_sersic_v_given_xy_bin, 1
        elif profile_name == "GAUSSIAN":
            return self.get_gaussian_v_given_xy_bin, 2
        elif profile_name == "POWER_LAW":
            return self.get_power_law_v_given_xy_bin, 2
        elif profile_name == "EXPONENTIAL":
            return self.get_exponential_v_given_xy_bin, 3
        elif profile_name == "POWER_LAW_BH":
            return self.get_power_law_bh_v_given_xy_bin, 3
        elif profile_name == "CONSTANT_FIXED":
            return self.get_constant_v_given_xy_bin, 0
        elif profile_name == "CONSTANT_FITTED":
            return self.get_constant_v_given_xy_bin, 1
        elif profile_name == "CONSTANT_FITTED_BH":
            return self.get_constant_bh_v_given_xy_bin, 2
        elif profile_name == "TANH":
            return self.get_tanh_v_given_xy_bin, 4
        elif profile_name == "MULTIPARAM":
            return self.get_multiparam_v_given_xy_bin, 6
        elif profile_name.startswith("SHAPELETS"):
            try:
                n_max = int(profile_name.split("_")[1])
            except (IndexError, ValueError):
                n_max = 4  
            num_params = int((n_max + 1) * (n_max + 2) / 2)
            return self.get_shapelets_v_given_xy_bin, num_params + 1
            
        raise Exception("Profile not implemented")
        
    @staticmethod
    def get_voronoi_v_given_xy_bin(x, y, binno, aux_params, fitted_params):
        """
        Evaluate Voronoi binned profile value for given bin numbers.

        Parameters
        ----------
        x, y : array-like
            Position coordinates.
        binno : array-like
            Bin index array matching positions.
        aux_params : list
            Auxiliary parameters `[kwargs_source, sm, constant_val, d_s]`.
        fitted_params : array-like
            Values assigned per Voronoi bin.

        Returns
        -------
        numpy.ndarray
            Evaluated profile values per bin.
        """
        # aux_params: [kwargs_source, sm, constant_val, d_s]
        # fitted_params: list same len of num of bins

        binno = np.asarray(binno)
        fitted_params = np.asarray(fitted_params)
        res = np.full(binno.shape, np.nan)
        nan_mask = np.isnan(binno)
        res[~nan_mask] = fitted_params[binno[~nan_mask].astype(int)]
        return res

    @staticmethod
    def get_arctan_v_given_xy_bin(x, y, binno, aux_params, fitted_params):
        """
        Evaluate 2D arctan velocity profile.

        Parameters
        ----------
        x, y : array-like
            Position coordinates on source plane.
        binno : array-like
            Bin indices.
        aux_params : list
            Auxiliary parameters `[kwargs_source, sm, constant_val, d_s]`.
        fitted_params : list of float
            `[v_pa, v_a, v_b, v_c]`.

        Returns
        -------
        numpy.ndarray
            Evaluated 2D arctan velocities.
        """
        # aux_params: [kwargs_source, sm, constant_val, d_s]
        # fitted_params: [v_pa, v_a, v_b, v_c]

        x = np.asarray(x)
        y = np.asarray(y)

        kwargs_source = aux_params[0]
        v_pa, v_a, v_b, v_c = fitted_params
        c_x, c_y = kwargs_source[0]["center_x"], kwargs_source[0]["center_y"]

        return arctan_2d(v_pa, v_a, v_b, v_c, c_x, c_y, x, y)

    @staticmethod
    def get_tanh_v_given_xy_bin(x, y, binno, aux_params, fitted_params):
        """
        Evaluate 2D tanh velocity profile.

        Parameters
        ----------
        x, y : array-like
            Position coordinates.
        binno : array-like
            Bin indices.
        aux_params : list
            `[kwargs_source, sm, constant_val, d_s]`.
        fitted_params : list of float
            `[v_pa, v_a, v_b, v_c]`.

        Returns
        -------
        numpy.ndarray
            Evaluated 2D tanh velocities.
        """
        # aux_params: [kwargs_source, sm, constant_val, d_s]
        # fitted_params: [v_pa, v_a, v_b, v_c]

        x = np.asarray(x)
        y = np.asarray(y)

        kwargs_source = aux_params[0]
        v_pa, v_a, v_b, v_c = fitted_params
        c_x, c_y = kwargs_source[0]["center_x"], kwargs_source[0]["center_y"]

        return tanh_2d(v_pa, v_a, v_b, v_c, c_x, c_y, x, y)

    @staticmethod
    def get_multiparam_v_given_xy_bin(x, y, binno, aux_params, fitted_params):
        """
        Evaluate 2D multi-parameter velocity profile.

        Parameters
        ----------
        x, y : array-like
            Position coordinates.
        binno : array-like
            Bin indices.
        aux_params : list
            `[kwargs_source, sm, constant_val, d_s]`.
        fitted_params : list of float
            `[v_pa, v_a, v_b, v_beta, v_xi, v_c]`.

        Returns
        -------
        numpy.ndarray
            Evaluated velocities.
        """
        # aux_params: [kwargs_source, sm, constant_val, d_s]
        # fitted_params: [v_pa, v_a, v_b, v_beta, v_xi, v_c]

        x = np.asarray(x)
        y = np.asarray(y)

        kwargs_source = aux_params[0]
        v_pa, v_a, v_b, v_beta, v_xi, v_c = fitted_params
        c_x, c_y = kwargs_source[0]["center_x"], kwargs_source[0]["center_y"]

        return multiparam_2d(v_pa, v_a, v_b, v_beta, v_xi, v_c, c_x, c_y, x, y)

    @staticmethod
    def get_sersic_v_given_xy_bin(x, y, binno, aux_params, fitted_params):
        """
        Evaluate surface brightness scaled by factor for Sersic profile.

        Parameters
        ----------
        x, y : array-like
            Position coordinates.
        binno : array-like
            Bin indices.
        aux_params : list
            `[kwargs_source, sm, constant_val, d_s]`.
        fitted_params : list of float
            `[scale]`.

        Returns
        -------
        numpy.ndarray
            Evaluated scaled Sersic flux values.
        """
        # aux_params: [kwargs_source, sm, constant_val, d_s]
        # fitted_params: [scale]

        x = np.array([x]) if not isinstance(x, (list, np.ndarray)) else np.array(x)
        y = np.array([y]) if not isinstance(y, (list, np.ndarray)) else np.array(y)

        kwargs_source, sm = aux_params[0], aux_params[1]
        scale = fitted_params[0]
        
        return sm._light_model.surface_brightness(x, y, kwargs_source) * scale

    @staticmethod
    def get_gaussian_v_given_xy_bin(x, y, binno, aux_params, fitted_params):
        """
        Evaluate 2D Gaussian profile centered on source center.

        Parameters
        ----------
        x, y : array-like
            Position coordinates.
        binno : array-like
            Bin indices.
        aux_params : list
            `[kwargs_source, sm, constant_val, d_s]`.
        fitted_params : list of float
            `[amp, sigma_model]`.

        Returns
        -------
        numpy.ndarray
            Evaluated profile values.
        """
        # aux_params: [kwargs_source, sm, constant_val, d_s]
        # fitted_params: [amp, sigma_model]

        x = np.array([x]) if not isinstance(x, (list, np.ndarray)) else np.array(x)
        y = np.array([y]) if not isinstance(y, (list, np.ndarray)) else np.array(y)

        kwargs_source = aux_params[0]
        amp, sigma_model = fitted_params

        c_x, c_y = kwargs_source[0]["center_x"], kwargs_source[0]["center_y"]
        dist = ((x - c_x) ** 2 + (y - c_y) ** 2) ** 0.5

        return norm_dist(amp, 0, sigma_model, dist)
            
    @staticmethod
    def get_power_law_v_given_xy_bin(x, y, binno, aux_params, fitted_params):
        """
        Evaluate power law radial dispersion profile: scale * dist ** ((2 - gamma) / 2).

        Parameters
        ----------
        x, y : array-like
            Position coordinates.
        binno : array-like
            Bin indices.
        aux_params : list
            `[kwargs_source, sm, constant_val, d_s]`.
        fitted_params : list of float
            `[scale, gamma]`.

        Returns
        -------
        numpy.ndarray
            Evaluated power law dispersion values.
        """
        # aux_params: [kwargs_source, sm, constant_val, d_s]
        # fitted_params: [scale, gamma]

        x = np.array([x]) if not isinstance(x, (list, np.ndarray)) else np.array(x)
        y = np.array([y]) if not isinstance(y, (list, np.ndarray)) else np.array(y)

        kwargs_source = aux_params[0]
        scale, gamma = fitted_params

        x_, y_ = param_util.transform_e1e2_product_average(
            x - kwargs_source[0]["center_x"],
            y - kwargs_source[0]["center_y"],
            kwargs_source[0]["e1"],
            kwargs_source[0]["e2"],
            center_x=0,
            center_y=0,
        )
        dist = (x_**2 + y_**2) ** 0.5
        return scale * dist ** ((2 - gamma) / 2)

    @staticmethod
    def get_exponential_v_given_xy_bin(x, y, binno, aux_params, fitted_params):
        """
        Evaluate exponential radial dispersion profile: (flat_vd**2 + central_vd**2 * exp(-0.5 * dist**2 / scale_rad**2))**0.5.

        Parameters
        ----------
        x, y : array-like
            Position coordinates.
        binno : array-like
            Bin indices.
        aux_params : list
            `[kwargs_source, sm, constant_val, d_s]`.
        fitted_params : list of float
            `[central_vd, scale_rad, flat_vd]`.

        Returns
        -------
        numpy.ndarray
            Evaluated exponential velocity dispersion values.
        """
        # aux_params: [kwargs_source, sm, constant_val, d_s]
        # fitted_params: [central_vd, scale_rad, flat_vd]

        x = np.array([x]) if not isinstance(x, (list, np.ndarray)) else np.array(x)
        y = np.array([y]) if not isinstance(y, (list, np.ndarray)) else np.array(y)

        kwargs_source = aux_params[0]
        central_vd, scale_rad, flat_vd = fitted_params

        x_, y_ = param_util.transform_e1e2_product_average(
            x - kwargs_source[0]["center_x"],
            y - kwargs_source[0]["center_y"],
            kwargs_source[0]["e1"],
            kwargs_source[0]["e2"],
            center_x=0,
            center_y=0,
        )
        dist = (x_**2 + y_**2) ** 0.5
        return (flat_vd**2 + central_vd**2 * np.exp(-0.5 * dist**2 / scale_rad**2))**0.5

    @staticmethod
    def get_power_law_bh_v_given_xy_bin(x, y, binno, aux_params, fitted_params):
        """
        Evaluate power law dispersion combined with central black hole Keplerian potential.

        Parameters
        ----------
        x, y : array-like
            Position coordinates.
        binno : array-like
            Bin indices.
        aux_params : list
            `[kwargs_source, sm, constant_val, d_s]`.
        fitted_params : list of float
            `[scale, gamma, lg_bh_mass]`.

        Returns
        -------
        numpy.ndarray
            Combined velocity dispersion values.
        """
        # aux_params: [kwargs_source, sm, constant_val, d_s]
        # fitted_params: [scale, gamma, lg_bh_mass]

        x = np.array([x]) if not isinstance(x, (list, np.ndarray)) else np.array(x)
        y = np.array([y]) if not isinstance(y, (list, np.ndarray)) else np.array(y)

        kwargs_source = aux_params[0]
        scale, gamma, lg_bh_mass = fitted_params

        x_, y_ = param_util.transform_e1e2_product_average(
            x - kwargs_source[0]["center_x"],
            y - kwargs_source[0]["center_y"],
            kwargs_source[0]["e1"],
            kwargs_source[0]["e2"],
            center_x=0,
            center_y=0,
        )
        dist = (x_**2 + y_**2) ** 0.5
        vd_power = scale * dist ** ((2 - gamma) / 2)

        G = 4.30241e-6 # in units of (km/s)^2 kpc/M_sol
        d_s = aux_params[3]
        epsilon = 1e-5
        dist = (((x - kwargs_source[0]["center_x"])**2 + (y - kwargs_source[0]["center_y"])**2) + epsilon**2) ** 0.5
        vd_bh_srd = (G*(10**lg_bh_mass)/(dist/206265*d_s))

        return (vd_power**2 + vd_bh_srd)**0.5
    
    @staticmethod
    def get_constant_v_given_xy_bin(x, y, binno, aux_params, fitted_params=[]):
        """
        Evaluate constant velocity or dispersion profile.

        Parameters
        ----------
        x, y : array-like
            Position coordinates.
        binno : array-like
            Bin indices.
        aux_params : list
            `[kwargs_source, sm, constant_val, d_s]`.
        fitted_params : list of float, optional
            `[constant_val]` or empty.

        Returns
        -------
        numpy.ndarray
            Constant profile array.
        """
        # aux_params: [kwargs_source, sm, constant_val, d_s]
        # fitted_params: [constant_val] or []

        x = np.array([x]) if not isinstance(x, (list, np.ndarray)) else np.array(x)
        y = np.array([y]) if not isinstance(y, (list, np.ndarray)) else np.array(y)
        
        if len(fitted_params) == 0:
            const_val = aux_params[2]
        else:
            const_val = fitted_params[0]

        return np.ones(len(x)) * const_val

    @staticmethod
    def get_constant_bh_v_given_xy_bin(x, y, binno, aux_params, fitted_params=[]):
        """
        Evaluate constant baseline velocity dispersion combined with central black hole Keplerian term.

        Parameters
        ----------
        x, y : array-like
            Position coordinates.
        binno : array-like
            Bin indices.
        aux_params : list
            `[kwargs_source, sm, constant_val, d_s]`.
        fitted_params : list of float, optional
            `[lg_bh_mass]` or `[constant_val, lg_bh_mass]`.

        Returns
        -------
        numpy.ndarray
            Evaluated velocity dispersion.
        """
        # aux_params: [kwargs_source, sm, constant_val, d_s]
        # fitted_params: [constant_val] or []

        x = np.array([x]) if not isinstance(x, (list, np.ndarray)) else np.array(x)
        y = np.array([y]) if not isinstance(y, (list, np.ndarray)) else np.array(y)

        kwargs_source = aux_params[0]

        if len(fitted_params) == 1:
            lg_bh_mass = fitted_params[0]
            const_val = aux_params[2]
        else:
            const_val, lg_bh_mass = fitted_params

        G = 4.30241e-6 # in units of (km/s)^2 kpc/M_sol
        d_s = aux_params[3]
        epsilon = 1e-5
        dist = (((x - kwargs_source[0]["center_x"])**2 + (y - kwargs_source[0]["center_y"])**2) + epsilon**2) ** 0.5
        vd_bh_srd = (G*(10**lg_bh_mass)/(dist/206265*d_s))

        vd_const = np.ones(len(x)) * const_val

        return (vd_const**2 + vd_bh_srd)**0.5

    @staticmethod
    def get_shapelets_v_given_xy_bin(x, y, binno, aux_params, fitted_params):
        """
        Evaluate 2D Shapelet basis set profile.

        Parameters
        ----------
        x, y : array-like
            Position coordinates on source plane.
        binno : array-like
            Bin indices.
        aux_params : list
            `[kwargs_source, sm, constant_val, d_s]`.
        fitted_params : array-like
            Shapelet scale beta followed by 1D array of shapelet amplitudes.

        Returns
        -------
        numpy.ndarray
            Evaluated shapelet profile.
        """
        # aux_params: [kwargs_source, sm, constant_val, d_s]
        # fitted_params: beta + 1D array of shapelet amplitudes
        kwargs_source = aux_params[0]
        beta = fitted_params[0]
        amp_array = fitted_params[1:]
        
        x = np.array([x]) if not isinstance(x, (list, np.ndarray)) else np.array(x)
        y = np.array([y]) if not isinstance(y, (list, np.ndarray)) else np.array(y)
        
        x_ell, y_ell = param_util.transform_e1e2_product_average(
            x - kwargs_source[0].get("center_x", 0.0),
            y - kwargs_source[0].get("center_y", 0.0),
            kwargs_source[0].get("e1", 0.0),
            kwargs_source[0].get("e2", 0.0),
            center_x=0,
            center_y=0,
        )
        
        n_max = int((-3 + math.sqrt(1 + 8 * len(amp_array))) / 2)
        
        shapelets = ShapeletSet()
        
        res = shapelets.function(x_ell, y_ell, amp_array, n_max, beta, 0.0, 0.0)
        
        return res