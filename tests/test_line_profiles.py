import pytest
import numpy as np
import matplotlib
matplotlib.use("Agg")
from scipy.special import voigt_profile

from iful.util import (
    LINE_PROFILES,
    line_profiles_to_list,
    line_shape_param_layout,
    split_line_shape_params,
    line_shape,
    norm_dist,
)
from iful.image_set import ImageSet
from iful.simulation_api import SimulationMockImageSet, create_simulation_models, add_instrument_noise

C_KMS = 299792
ZS = 3.0
REST_WAVE = 1275.0  # lands at 5100 A, inside the mock bandpass
DX = np.linspace(-60, 60, 2401)

SHAPE_EXAMPLES = {
    "GAUSSIAN": [],
    "LORENTZIAN": [],
    "VOIGT": [4.0],
    "GAUSS_HERMITE": [0.1, 0.05],
    "SKEW_GAUSSIAN": [3.0],
}


# --- util: profile bookkeeping -------------------------------------------------------------

def test_line_profiles_to_list():
    assert line_profiles_to_list(None, 2) == ["GAUSSIAN", "GAUSSIAN"]
    assert line_profiles_to_list("voigt", 2) == ["VOIGT", "VOIGT"]
    assert line_profiles_to_list(["Voigt", "gaussian"], 2) == ["VOIGT", "GAUSSIAN"]
    with pytest.raises(ValueError):
        line_profiles_to_list(["VOIGT"], 2)
    with pytest.raises(ValueError):
        line_profiles_to_list("MOFFAT", 1)


def test_shape_param_layout_shared_per_profile():
    profiles = ["VOIGT", "GAUSSIAN", "GAUSS_HERMITE", "VOIGT", "LORENTZIAN"]
    layout = line_shape_param_layout(profiles)
    assert layout == [("VOIGT", ["gamma"]), ("GAUSS_HERMITE", ["h3", "h4"])]

    split = split_line_shape_params(profiles, [2.0, 0.1, -0.05])
    np.testing.assert_array_equal(split["VOIGT"], [2.0])
    np.testing.assert_array_equal(split["GAUSS_HERMITE"], [0.1, -0.05])
    assert len(split["GAUSSIAN"]) == 0 and len(split["LORENTZIAN"]) == 0
    with pytest.raises(ValueError):
        split_line_shape_params(profiles, [2.0])


# --- util: shapes --------------------------------------------------------------------------

@pytest.mark.parametrize("profile", list(LINE_PROFILES))
def test_all_shapes_peak_normalized(profile):
    assert set(SHAPE_EXAMPLES) == set(LINE_PROFILES)
    shape = line_shape(profile, DX, 5.0, SHAPE_EXAMPLES[profile])
    assert np.all(np.isfinite(shape))
    np.testing.assert_allclose(shape.max(), 1.0, atol=2e-3)


def test_gaussian_matches_norm_dist():
    np.testing.assert_allclose(line_shape("GAUSSIAN", DX, 5.0), norm_dist(1.0, 0.0, 5.0, DX), rtol=1e-12)


def test_lorentzian_same_fwhm_as_gaussian():
    sigma = 5.0
    fwhm = 2.0 * np.sqrt(2.0 * np.log(2.0)) * sigma
    np.testing.assert_allclose(line_shape("LORENTZIAN", fwhm / 2.0, sigma), 0.5)
    np.testing.assert_allclose(line_shape("GAUSSIAN", fwhm / 2.0, sigma), 0.5)


def test_voigt_limits():
    sigma = 5.0
    np.testing.assert_allclose(line_shape("VOIGT", DX, sigma, [1e-8]), line_shape("GAUSSIAN", DX, sigma), atol=1e-7)
    gamma = 3.0
    lorentz = gamma**2 / (DX**2 + gamma**2)
    np.testing.assert_allclose(line_shape("VOIGT", DX, 1e-6, [gamma]), lorentz, atol=1e-5)
    # Matches scipy's Voigt up to normalization, has broader wings than the Gaussian
    v = line_shape("VOIGT", DX, sigma, [gamma])
    np.testing.assert_allclose(v, voigt_profile(DX, sigma, gamma) / voigt_profile(0, sigma, gamma))
    assert v[0] > 100 * line_shape("GAUSSIAN", DX[0], sigma)
    # gamma enters as |gamma|
    np.testing.assert_allclose(line_shape("VOIGT", DX, sigma, [-gamma]), v)


def test_gauss_hermite_and_skew_reduce_to_gaussian():
    g = line_shape("GAUSSIAN", DX, 5.0)
    np.testing.assert_allclose(line_shape("GAUSS_HERMITE", DX, 5.0, [0.0, 0.0]), g, atol=1e-12)
    np.testing.assert_allclose(line_shape("SKEW_GAUSSIAN", DX, 5.0, [0.0]), g, atol=1e-12)


def test_asymmetric_shapes_skew_direction():
    for profile, params in [("GAUSS_HERMITE", [0.15, 0.0]), ("SKEW_GAUSSIAN", [4.0])]:
        shape = line_shape(profile, DX, 5.0, params)
        red, blue = shape[DX > 0].sum(), shape[DX < 0].sum()
        assert red > blue, profile
        flipped = line_shape(profile, DX, 5.0, [-p for p in params[:1]] + params[1:])
        np.testing.assert_allclose(flipped, shape[::-1], atol=1e-12)


# --- ImageSet ------------------------------------------------------------------------------

@pytest.fixture
def imset():
    rng = np.random.default_rng(0)
    waves = np.linspace(5000, 5500, 200)
    cube = 10.0 + rng.normal(0, 0.1, (10, 10, len(waves)))
    return ImageSet(cube, waves, ZS, 0.05, 1, 2)


def test_spec_fit_parts_layout(imset):
    imset.restwave_peaks = [1270.0, 1290.0, 1300.0]
    imset.line_profiles = ["VOIGT", "GAUSSIAN", "GAUSS_HERMITE"]
    assert imset.line_shape_param_names == ["VOIGT_gamma", "GAUSS_HERMITE_h3", "GAUSS_HERMITE_h4"]
    params = [ZS, 5.0, 10.0, 0.5, 0.7, 2.0, 0.1, -0.05, 0.01, 3.0]
    parts = imset.spec_fit_parts(params, slope=True)
    np.testing.assert_array_equal(parts["ratios"], [1.0, 0.5, 0.7])
    np.testing.assert_array_equal(parts["shape_params"], [2.0, 0.1, -0.05])
    assert (parts["m"], parts["b"]) == (0.01, 3.0)
    # Without slope, trailing entries are ignored
    parts = imset.spec_fit_parts(params)
    assert (parts["m"], parts["b"]) == (0.0, 0.0)
    with pytest.raises(ValueError):
        imset.spec_fit_parts(params[:6])


def test_gen_2d_spec_gaussian_unchanged(imset):
    """The default all-Gaussian template matches the original norm_dist implementation."""
    imset.restwave_peaks = [1270.0, 1290.0]
    imset.line_types = ["absorption", "emission"]
    params = [ZS, 7.0, 50.0, 0.6, 0.02, 1.5]
    ref = np.array([
        sum(norm_dist(50.0 * r * s, rp * (1 + ZS), 7.0, w) for rp, r, s in zip([1270.0, 1290.0], [1, 0.6], [-1, 1]))
        + (w - np.mean(imset.wavelength)) * 0.02 + 1.5
        for w in imset.wavelength
    ])
    np.testing.assert_allclose(imset.gen_2d_spec(params, slope=True), ref, rtol=1e-12, atol=1e-12)


def test_gen_2d_spec_fixratios_ignores_slope(imset):
    imset.restwave_peaks = [1270.0, 1290.0]
    imset.line_profiles = "VOIGT"
    imset.init_spec_fit = np.array([ZS, 7.0, 50.0, 0.6, 3.0, 0.02, 1.5])  # trailing (m, b)
    expected = imset.gen_2d_spec([ZS, 6.0, 20.0, 0.6, 3.0])
    np.testing.assert_allclose(imset.gen_2d_spec_fixratios([ZS, 6.0, 20.0]), expected)


@pytest.mark.parametrize("profile", ["VOIGT", "GAUSS_HERMITE", "SKEW_GAUSSIAN"])
def test_get_initial_spec_fit_recovers_shape(imset, profile):
    imset.restwave_peaks = [1300.0, 1320.0]
    imset.line_profiles = profile
    true_shape = {"VOIGT": [6.0], "GAUSS_HERMITE": [0.08, 0.06], "SKEW_GAUSSIAN": [2.5]}[profile]
    true_params = np.array([ZS + 0.001, 10.0, 80.0, 0.6] + true_shape)
    rng = np.random.default_rng(1)
    imset.aperature_spec = imset.gen_2d_spec(true_params) + rng.normal(0, 0.2, len(imset.wavelength))

    init = [ZS, 8.0, 60.0, 0.5] + [s * 0.6 for s in true_shape]
    imset.line_profiles = None  # set via get_initial_spec_fit below
    imset.get_initial_spec_fit([1300.0, 1320.0], init, rewrite_zs=False, line_profiles=profile)
    assert imset.line_profile_list == [profile, profile]
    np.testing.assert_allclose(imset.init_spec_fit[:4], true_params[:4], rtol=0.03)
    np.testing.assert_allclose(imset.init_spec_fit[4:], true_shape, rtol=0.1, atol=0.01)


def test_get_initial_spec_fit_param_count_validation(imset):
    imset.aperature_spec = np.zeros(len(imset.wavelength))
    with pytest.raises(ValueError, match="VOIGT_gamma"):
        imset.get_initial_spec_fit([1300.0], [ZS, 8.0, 60.0], line_profiles="VOIGT")


def test_old_pickled_imageset_defaults_to_gaussian(imset):
    import pickle

    del imset.line_profiles
    imset = pickle.loads(pickle.dumps(imset))
    imset.restwave_peaks = [1300.0]
    assert imset.line_profile_list == ["GAUSSIAN"]
    assert imset.n_line_shape_params == 0


# --- IFULModel -----------------------------------------------------------------------------

def _make_model(tmp_path, line_profiles, init_spec_fit, restwave_peaks=(REST_WAVE,), line_types=None,
                free=False, n_wave=60):
    psf = np.ones((3, 3)) / 9.0
    psf_file = tmp_path / "psf.npy"
    np.save(psf_file, psf)
    imset = SimulationMockImageSet(
        size=30,
        pixscale_arcsec=0.05,
        zs=ZS,
        wavelengths_full=np.linspace(5000, 5200, n_wave),
        psf_path=str(psf_file),
        line_types=line_types,
        line_profiles=line_profiles,
    )
    imset.restwave_peaks = list(restwave_peaks)
    imset.init_spec_fit = np.array(init_spec_fit, dtype=float)
    _, ifulmodel = create_simulation_models(
        imset, theta_E=0.5, source_x=0.02, source_y=0.02,
        iful_profiles=["ARCTAN", "CONSTANT_FITTED_BH", "SERSIC"],
        free_line_shape_params=free,
    )
    kin_params = [45.0, 100.0, 10.0, ZS * C_KMS, 60.0, 5.0]
    return ifulmodel, list(ifulmodel.init_lenstronomy_args) + kin_params


def test_unit_line_profile_gaussian_unchanged(tmp_path):
    """Default Gaussian 3D template reproduces the original exp(-0.5 x^2) implementation."""
    peaks = (1268.0, 1280.0)
    model, _ = _make_model(tmp_path, None, (ZS, 5.0, 1.0, 0.7), restwave_peaks=peaks,
                           line_types=["emission", "absorption"])
    rng = np.random.default_rng(3)
    z = ZS + rng.normal(0, 1e-4, 50)
    sigma = rng.uniform(1.0, 6.0, 50)
    z[0], sigma[1], sigma[2] = np.nan, np.nan, -1.0

    w = model.imset.wavelength
    ref = np.zeros((50, len(w)))
    for rp, wt in zip(peaks, [1.0, -0.7]):
        ref += wt * np.exp(-0.5 * ((w[None, :] - rp * (1 + z[:, None])) / sigma[:, None]) ** 2)
    ref[:3] = 0.0
    np.testing.assert_allclose(model.unit_line_profile(z, sigma), ref, rtol=1e-12, atol=1e-14)


def test_voigt_model_cube_has_broader_wings(tmp_path):
    gauss, params = _make_model(tmp_path, None, (ZS, 5.0, 1.0))
    voigt, _ = _make_model(tmp_path, "VOIGT", (ZS, 5.0, 1.0, 3.0))
    _, cube_g = gauss.generate_residuals(params + [1e3], return_datacube=True)
    _, cube_v = voigt.generate_residuals(params + [1e3], return_datacube=True)
    spec_g, spec_v = cube_g.sum(axis=(1, 2)), cube_v.sum(axis=(1, 2))
    assert spec_v[0] > 10 * spec_g[0] and spec_v[-1] > 10 * spec_g[-1]


def test_free_shape_params_count_and_effect(tmp_path):
    fixed, params = _make_model(tmp_path, "VOIGT", (ZS, 5.0, 1.0, 3.0))
    free, _ = _make_model(tmp_path, "VOIGT", (ZS, 5.0, 1.0, 3.0), free=True)
    assert free.get_num_free_params() == fixed.get_num_free_params() + 1
    assert free.get_num_free_params(linear_solve=True) == fixed.get_num_free_params(linear_solve=True) + 1
    assert free.line_shape_param_names == ["VOIGT_gamma"]
    np.testing.assert_array_equal(free.init_line_shape_params, [3.0])

    # Free param at the fixed value reproduces the fixed model; changing it changes the cube
    _, cube_fixed = fixed.generate_residuals(params + [1e3], return_datacube=True)
    _, cube_same = free.generate_residuals(params + [3.0, 1e3], return_datacube=True)
    _, cube_wide = free.generate_residuals(params + [8.0, 1e3], return_datacube=True)
    np.testing.assert_allclose(cube_same, cube_fixed)
    assert not np.allclose(cube_wide, cube_fixed)
    with pytest.raises(AssertionError):
        free.generate_residuals(params + [1e3])


def test_free_flag_with_gaussian_adds_no_params(tmp_path):
    fixed, _ = _make_model(tmp_path, None, (ZS, 5.0, 1.0))
    free, _ = _make_model(tmp_path, None, (ZS, 5.0, 1.0), free=True)
    assert free.get_num_free_params() == fixed.get_num_free_params()


def test_free_gauss_hermite_linear_solve_recovers_flux(tmp_path):
    """Mixed profiles with free shape params: the linear solve recovers the input flux scale."""
    peaks = (1268.0, 1280.0)
    model, params = _make_model(
        tmp_path, ["GAUSS_HERMITE", "VOIGT"], (ZS, 5.0, 1.0, 0.8, 0.0, 0.0, 1.0),
        restwave_peaks=peaks, line_types="absorption", free=True, n_wave=80,
    )
    shape = [0.1, 0.05, 2.5]  # h3, h4, gamma
    true_scale = 5e3
    _, cube = model.generate_residuals(params + shape + [true_scale], return_datacube=True)
    assert cube.max() <= 1e-12 * np.abs(cube).max()  # absorption (GH side lobes may dip slightly)

    model.obs_datacube, _ = add_instrument_noise(cube, bg_noise_std_frac=0.01, seed=0)
    res_true, _, flx = model.generate_residuals(params + shape, return_datacube=True, linear_solve=True)
    np.testing.assert_allclose(flx[0], true_scale, rtol=0.01)
    # Wrong shape params fit worse
    res_wrong = model.generate_residuals(params + [-0.1, 0.0, 0.5], linear_solve=True)
    assert res_wrong > res_true
