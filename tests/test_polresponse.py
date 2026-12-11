import numpy as np
import pytest

from polpy.polresponse import PolResponse, trunc_second_Fourier


def mock_pa_model(pa_deg):
    """Ground-truth PA dependence written into the mock response (see conftest)."""
    pa_rad = np.deg2rad(2.0 * np.asarray(pa_deg, dtype=float))
    return 100.0 + 10.0 * np.cos(pa_rad) + 5.0 * np.sin(pa_rad)


def test_fourier_basis_is_180_periodic():
    """The basis [1, cos 2psi, sin 2psi] must give identical values at 0 and 180 deg."""
    basis = trunc_second_Fourier(np.array([0.0, 180.0]))
    assert np.allclose(basis[0], basis[1])


def test_pol_response_interpolation(mock_prsp_file):
    """Check the number of energies and SA bins, and that a grid evaluation is finite."""
    rsp = PolResponse(mock_prsp_file, pa_offset=15.0)

    assert rsp.n_scattering_bins == 2
    assert len(rsp.ene_center) == 2

    grid_eval = rsp.evaluate_grid_point(pol_ang_val=45.0, pol_deg_val=50.0)

    # Expected output shape: (N_Energies, N_Scattering_Bins) -> (2, 2)
    assert grid_eval.shape == (2, 2)
    assert np.all(np.isfinite(grid_eval))


def test_pol_response_angle_sorted(mock_prsp_file):
    """The stored PA grid must be sorted ascending, as it is reordered when the file is read."""
    rsp = PolResponse(mock_prsp_file, pa_offset=0.0)

    assert np.all(np.diff(rsp.pol_ang) >= 0)


def test_fourier_coefficients_shape(mock_prsp_file):
    """Coefficients are stored per (basis term, energy, scattering bin)."""
    rsp = PolResponse(mock_prsp_file, pa_offset=0.0)

    assert rsp.fourier_coeff.shape == (3, rsp.nE, rsp.nSA)


@pytest.mark.parametrize("pf", [0.0, 30.0, 50.0, 100.0])
def test_0_and_180_deg_are_identical(mock_prsp_file, pf):
    """Linear polarization response must satisfy R(0) == R(180) for any PF."""
    rsp = PolResponse(mock_prsp_file, pa_offset=0.0)

    r0 = rsp.evaluate_grid_point(pol_ang_val=0.0, pol_deg_val=pf)
    r180 = rsp.evaluate_grid_point(pol_ang_val=180.0, pol_deg_val=pf)
    assert np.allclose(r0, r180, rtol=1e-10, atol=1e-10)


def test_recovers_polarized_model_exactly(mock_prsp_file):
    """With data generated from the basis, the fit is exact at an off-grid angle.

    The mock matrix is stored as (scale, PA, offset); PolResponse transposes it so
    that result[a, b] = scale[b] * (model(psi) + 20 * a).
    """
    rsp = PolResponse(mock_prsp_file, pa_offset=0.0)

    result = rsp.evaluate_grid_point(pol_ang_val=45.0, pol_deg_val=100.0)
    model = mock_pa_model(45.0)
    scale = np.array([1.0, 0.95])
    expected = np.array(
        [[scale[b] * (model + 20.0 * a) for b in range(2)] for a in range(2)]
    )
    assert np.allclose(result, expected, rtol=1e-5)


def test_linear_in_polarization_fraction(mock_prsp_file):
    """R(psi; PF) = PF * R_pol(psi) + (1 - PF) * R_unpol must be linear in PF."""
    rsp = PolResponse(mock_prsp_file, pa_offset=0.0)

    r0 = rsp.evaluate_grid_point(pol_ang_val=60.0, pol_deg_val=0.0)
    r100 = rsp.evaluate_grid_point(pol_ang_val=60.0, pol_deg_val=100.0)
    r30 = rsp.evaluate_grid_point(pol_ang_val=60.0, pol_deg_val=30.0)
    assert np.allclose(r30, 0.3 * r100 + 0.7 * r0)


def test_pol_response_boundary_polarization(mock_prsp_file):
    """PF = 0% gives the unpolarized matrix."""
    rsp = PolResponse(mock_prsp_file, pa_offset=0.0)

    fully_unpolarized = rsp.evaluate_grid_point(pol_ang_val=45.0, pol_deg_val=0.0)
    assert np.allclose(fully_unpolarized, rsp.unpol_matrix)


def test_duplicate_pa_angles_are_dropped(mock_prsp_factory):
    """PA = 0 and PA = 180 map to the same angle; the duplicate is dropped, leaving 5 unique angles, and the fit is unchanged."""
    base = PolResponse(mock_prsp_factory(), pa_offset=0.0)
    dup = PolResponse(
        mock_prsp_factory(pa_in=(0.0, 36.0, 72.0, 108.0, 144.0, 180.0)), pa_offset=0.0
    )

    assert dup.nPA == base.nPA == 5
    assert np.allclose(dup.fourier_coeff, base.fourier_coeff)


def test_pol_response_negative_pa_offset_wraps(mock_prsp_file):
    """Ensure (180 + pol_ang - pa_offset) % 180 handles negative offsets/inputs
    correctly, i.e. all resulting angles stay within [0, 180)."""
    rsp = PolResponse(mock_prsp_file, pa_offset=-370.0)

    assert np.all(rsp.pol_ang >= 0.0)
    assert np.all(rsp.pol_ang < 180.0)
