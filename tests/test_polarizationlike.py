import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from astromodels import Model, PointSource
from astromodels.core.polarization import LinearPolarization
from astromodels.functions import Powerlaw

from polpy.polarizationlike import PolarizationLike
from polpy.polresponse import PolResponse


class MockObservation:
    def __init__(self, n_bins=2):
        self.counts = np.array([100, 120])
        self.exposure = 10.0
        self.edges = [0.0, 180.0, 360.0]


class MockBackground:
    def __init__(self, n_bins=2):
        self.counts = np.array([20, 25])
        self.count_errors = np.array([4.4, 5.0])
        self.exposure = 10.0


def test_polarizationlike_init_and_nuisance(mock_prsp_file):
    """Test PolarizationLike setup and effective area correction toggles."""
    obs = MockObservation()
    bkg = MockBackground()
    rsp = PolResponse(mock_prsp_file, pa_offset=0.0)

    plugin = PolarizationLike("test_pol", obs, bkg, rsp)

    # Check effective area nuisance parameter defaults
    assert plugin.effective_area_correction.value == 1.0
    assert not plugin.effective_area_correction.free

    # Enable area correction
    plugin.use_effective_area_correction(lower=0.7, upper=1.3)
    assert plugin.effective_area_correction.free
    assert plugin.effective_area_correction.bounds == (0.7, 1.3)

    # Fix area correction
    plugin.fix_effective_area_correction(value=1.1)
    assert not plugin.effective_area_correction.free
    assert plugin.effective_area_correction.value == 1.1


def test_polarizationlike_shape_mismatch_raises(mock_prsp_file):
    """Observation counts length must match the response's scattering bins."""

    class BadObservation(MockObservation):
        def __init__(self):
            super().__init__()
            self.counts = np.array([100, 120, 130])  # 3 bins, response has 2

    obs = BadObservation()
    bkg = MockBackground()
    rsp = PolResponse(mock_prsp_file, pa_offset=0.0)

    with pytest.raises(ValueError):
        PolarizationLike("test_pol", obs, bkg, rsp)


def test_polarizationlike_model_setting_and_likelihood(mock_prsp_file):
    """Test Astromodels parameter binding and Poisson log-likelihood calculation."""
    obs = MockObservation()
    bkg = MockBackground()
    rsp = PolResponse(mock_prsp_file, pa_offset=0.0)
    plugin = PolarizationLike("test_pol", obs, bkg, rsp)

    # Construct Astromodels model with polarization
    po = Powerlaw()
    pol = LinearPolarization(degree=30.0, angle=45.0)
    src = PointSource("src", 0.0, 0.0, spectral_shape=po, polarization=pol)
    model = Model(src)

    plugin.set_model(model)

    # Ensure parameter extraction bound correctly
    assert plugin._pol_degree.value == 30.0
    assert plugin._pol_angle.value == 45.0

    # Compute log-likelihood
    log_like = plugin.get_log_like()
    assert isinstance(log_like, float)
    assert np.isfinite(log_like)


def test_polarizationlike_fixed_polarization_parameters(mock_prsp_file):
    """set_model() should bind fixed degree/angle parameters as well as free ones."""
    obs = MockObservation()
    bkg = MockBackground()
    rsp = PolResponse(mock_prsp_file, pa_offset=0.0)
    plugin = PolarizationLike("test_pol", obs, bkg, rsp)

    po = Powerlaw()
    pol = LinearPolarization(degree=30.0, angle=45.0)
    pol.degree.fix = True
    pol.angle.fix = True
    src = PointSource("src", 0.0, 0.0, spectral_shape=po, polarization=pol)

    plugin.set_model(Model(src))

    assert plugin._pol_degree is pol.degree
    assert plugin._pol_angle is pol.angle
    assert plugin._pol_degree.value == 30.0
    assert plugin._pol_angle.value == 45.0
    assert np.isfinite(plugin.get_log_like())

    # Mixed: one fixed, one free
    pol.angle.fix = False
    plugin.set_model(Model(src))
    assert plugin._pol_degree is pol.degree
    assert plugin._pol_angle is pol.angle
    assert np.isfinite(plugin.get_log_like())


def test_log_like_zero_observed_counts(mock_prsp_file):
    """get_log_like() stays finite with zero observed counts in a bin."""

    class ZeroObservation(MockObservation):
        def __init__(self):
            super().__init__()
            self.counts = np.array([0, 120])

    obs = ZeroObservation()
    bkg = MockBackground()
    rsp = PolResponse(mock_prsp_file, pa_offset=0.0)
    plugin = PolarizationLike("test_pol", obs, bkg, rsp)

    po = Powerlaw()
    pol = LinearPolarization(degree=10.0, angle=20.0)
    src = PointSource("src", 0.0, 0.0, spectral_shape=po, polarization=pol)
    plugin.set_model(Model(src))

    log_like = plugin.get_log_like()
    assert np.isfinite(log_like)


def test_log_like_nonpositive_or_nonfinite_model(mock_prsp_file):
    """get_log_like() returns -inf, never NaN, when model counts are 0, negative or non-finite."""

    class ZeroObservation(MockObservation):
        def __init__(self):
            super().__init__()
            self.counts = np.array([0, 0])

    class ZeroBackground(MockBackground):
        def __init__(self):
            super().__init__()
            self.counts = np.array([0, 0])
            self.count_errors = np.array([0.0, 0.0])

    obs = ZeroObservation()
    bkg = ZeroBackground()
    rsp = PolResponse(mock_prsp_file, pa_offset=0.0)
    plugin = PolarizationLike("test_pol", obs, bkg, rsp)

    po = Powerlaw()
    pol = LinearPolarization(degree=0.0, angle=0.0)
    src = PointSource("src", 0.0, 0.0, spectral_shape=po, polarization=pol)
    plugin.set_model(Model(src))
    plugin._exposure = 0.0

    # obs == 0 and model_counts == 0 -> finite (0.0), not NaN
    log_like = plugin.get_log_like()
    assert np.isfinite(log_like)
    assert log_like == pytest.approx(0.0)

    # obs > 0 and model_counts == 0 -> -inf, not NaN
    plugin._current_observed_counts = np.array([10, 0])
    assert plugin.get_log_like() == -np.inf

    # model_counts < 0 -> -inf, not NaN
    plugin._current_background_counts = np.array([-1.0, 0.0])
    assert plugin.get_log_like() == -np.inf

    # non-finite model_counts -> -inf, not NaN
    plugin._current_background_counts = np.array([np.nan, 0.0])
    assert plugin.get_log_like() == -np.inf


def test_polarizationlike_display(mock_prsp_file):
    """Verify that display() returns a valid Matplotlib Figure object."""
    obs = MockObservation()
    bkg = MockBackground()
    rsp = PolResponse(mock_prsp_file, pa_offset=0.0)
    plugin = PolarizationLike("test_pol", obs, bkg, rsp)

    po = Powerlaw()
    pol = LinearPolarization(degree=10.0, angle=20.0)
    src = PointSource("src", 0.0, 0.0, spectral_shape=po, polarization=pol)
    plugin.set_model(Model(src))

    fig = plugin.display()
    assert isinstance(fig, plt.Figure)

    # the model step must cover the full bin widths, not just the bin centres
    model_patch = [p for p in fig.axes[0].patches if p.get_label() == "Best-Fit Model"]
    assert len(model_patch) == 1
    model_edges = model_patch[0].get_data().edges
    np.testing.assert_allclose(model_edges, obs.edges)
    plt.close(fig)


def test_polarizationlike_display_zero_error_bin_residuals_finite(mock_prsp_file):
    """Residuals stay finite when a bin has zero source and background error."""
    obs = MockObservation()
    obs.counts = np.array([0, 120])
    bkg = MockBackground()
    bkg.counts = np.array([0, 25])
    bkg.count_errors = np.array([0.0, 5.0])
    rsp = PolResponse(mock_prsp_file, pa_offset=0.0)
    plugin = PolarizationLike("test_pol", obs, bkg, rsp)

    po = Powerlaw()
    pol = LinearPolarization(degree=10.0, angle=20.0)
    src = PointSource("src", 0.0, 0.0, spectral_shape=po, polarization=pol)
    plugin.set_model(Model(src))

    fig = plugin.display()
    residuals = fig.axes[1].lines[0].get_ydata()
    assert np.all(np.isfinite(residuals))
    plt.close(fig)


def test_polarizationlike_display_poisson_background(mock_prsp_file):
    """display() works with a Poisson (measured) background, where count_errors is None."""

    class MockPoissonBackground(MockBackground):
        def __init__(self):
            super().__init__()
            self.count_errors = None

    obs = MockObservation()
    bkg = MockPoissonBackground()
    rsp = PolResponse(mock_prsp_file, pa_offset=0.0)
    plugin = PolarizationLike("test_pol", obs, bkg, rsp)

    po = Powerlaw()
    pol = LinearPolarization(degree=10.0, angle=20.0)
    src = PointSource("src", 0.0, 0.0, spectral_shape=po, polarization=pol)
    plugin.set_model(Model(src))

    fig = plugin.display()
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


@pytest.mark.parametrize("index", [1.0, 2.0])
def test_polarizationlike_bin_integrated_powerlaw(mock_prsp_file, index):
    """Model counts integrate N(E) over each response energy bin.

    Simpson's rule is exact for polynomials up to cubic order, so a power law
    with integer index 1 or 2 must match the analytic per-bin integral.
    """
    obs = MockObservation()
    bkg = MockBackground()
    rsp = PolResponse(mock_prsp_file, pa_offset=0.0)
    plugin = PolarizationLike("test_pol", obs, bkg, rsp)

    po = Powerlaw()
    po.K.value = 1.0
    po.piv.value = 1.0
    po.index.value = index
    pol = LinearPolarization(degree=30.0, angle=45.0)
    plugin.set_model(
        Model(PointSource("src", 0.0, 0.0, spectral_shape=po, polarization=pol))
    )

    # analytic integral of (E/piv)^index over each bin, with piv = 1 and K = 1
    lo, hi = rsp.ene_lo, rsp.ene_hi
    fluence = (hi ** (index + 1) - lo ** (index + 1)) / (index + 1)
    interp_rsp = rsp.evaluate_grid_point(
        plugin._pol_angle.value, plugin._pol_degree.value
    )
    expected = (
        plugin._nuisance_parameter.value * plugin._exposure * (fluence @ interp_rsp)
    )

    np.testing.assert_allclose(plugin._get_model_counts(), expected, rtol=1e-10)
