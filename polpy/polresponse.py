import os

import numpy as np
from astropy.io import fits
from threeML.io.logging import setup_logger

logger = setup_logger(__name__)


def trunc_second_Fourier(PA):
    """Return the linear-polarization basis [1, cos 2psi, sin 2psi] for PA in degrees.

    The response is linear in the Stokes parameters, so it is 180-degree periodic.
    The returned array has shape (..., 3). The coefficients are found by least squares
    against the sampled templates; see PolResponse._interpolate_rsp.
    """
    PA = np.deg2rad(PA)
    return np.stack([np.ones_like(PA), np.cos(2 * PA), np.sin(2 * PA)], axis=-1)


class PolResponse(object):
    """Polarisation response R(psi, PF) for one instrument, linear in PF."""

    def __init__(self, response_file, pa_offset):
        """
        Construct the polarisation response from the mission specific polarisation response file.

        :param response_file: Polarisation response file in the defined format (.prsp)
        :param pa_offset: Offset in degrees subtracted from the input PA (ILTP) to convert
            templates to IAU. The PA grid is mapped to [0, 180) as (180 + PA - pa_offset) % 180.
        """
        self._rsp_file = response_file

        # read and extract necessary arrays from the response file
        rspHDU = fits.open(self._rsp_file)

        # load energy bouds
        # FITS columns are big-endian; convert to native float for numba-compiled models
        self.ene_lo = np.asarray(
            rspHDU["INEBOUNDS"].data.field("ENERG_LO"), dtype=float
        )
        self.ene_hi = np.asarray(
            rspHDU["INEBOUNDS"].data.field("ENERG_HI"), dtype=float
        )

        # energy centre
        self.ene_center = (self.ene_lo + self.ene_hi) / 2.0

        # read scattering angle bins
        samin = rspHDU["SABOUNDS"].data["SA_MIN"]
        samax = rspHDU["SABOUNDS"].data["SA_MAX"]
        self.sa_bin = (samin + samax) / 2.0
        self.n_scattering_bins = self.sa_bin.size

        # load input polarization angles
        self.pol_ang = rspHDU["INPAVALS"].data.field("PA_IN")
        self.pol_ang = (180 + self.pol_ang - pa_offset) % 180

        # sort the angles so that we can interpolate correctly
        sorted_indices = np.argsort(self.pol_ang)
        self.pol_ang = self.pol_ang[sorted_indices]

        # read the polmatrix and sort according to the pol angles
        self.pol_matrix = rspHDU["SPECRESP POLMATRIX"].data
        self.pol_matrix = self.pol_matrix[:, sorted_indices, :]
        self.pol_matrix = self.pol_matrix.transpose()  # shape: (N_E, N_PA, N_SA)

        # get the shape
        self.nE, self.nPA, self.nSA = self.pol_matrix.shape

        logger.info(
            "Loaded polarisation response %s (pa_offset=%g deg): nE=%d, nPA=%d, nSA=%d",
            os.path.abspath(response_file),
            pa_offset,
            self.nE,
            self.nPA,
            self.nSA,
        )

        # read the unpol matrix
        self.unpol_matrix = rspHDU["SPECRESP UNPOLMATRIX"].data
        self.unpol_matrix = self.unpol_matrix.transpose()  # Shape: (N_E, N_SA)

        # pre interpolate the response for fitting
        self._interpolate_rsp()

        # finally close the fits
        rspHDU.close()

    def _interpolate_rsp(self):
        """Fit the polarized templates in the basis [1, cos 2psi, sin 2psi].

        Duplicate PA angles (mod 180) are dropped first. The result is stored in
        ``self.fourier_coeff`` with shape (3, N_E, N_SA).
        """

        # remove duplicate PAs if they exist
        PA, good = np.unique(np.round(self.pol_ang, 6) % 180, return_index=True)

        if PA.size < self.pol_ang.size:
            self.pol_matrix = self.pol_matrix[:, good, :]

            # update the PA shape
            self.nPA = PA.size

        # solve a linear lst sq fit and get the coeffs.
        self.fourier_coeff, _, _, _ = np.linalg.lstsq(
            trunc_second_Fourier(PA),
            self.pol_matrix.transpose(1, 0, 2).reshape(PA.size, -1),
            rcond=None,
        )
        self.fourier_coeff = self.fourier_coeff.reshape(3, self.nE, self.nSA)

    def evaluate_grid_point(self, pol_ang_val, pol_deg_val):
        """Evaluate the response at a polarization angle and degree.

        :param pol_ang_val: PA in degrees, after the offset applied in __init__.
        :param pol_deg_val: Polarization fraction in percent.
        :return: Response of shape (N_E, N_SA):
            PF/100 * model(PA) + (1 - PF/100) * unpolarized matrix.
        """

        # return the interpolated value at given pol_ang
        pol_matrix = np.tensordot(
            trunc_second_Fourier(pol_ang_val), self.fourier_coeff, axes=1
        )

        # compute at the given pol degree
        interp_rsp = (
            pol_deg_val / 100 * pol_matrix + (1 - pol_deg_val / 100) * self.unpol_matrix
        )

        return interp_rsp
