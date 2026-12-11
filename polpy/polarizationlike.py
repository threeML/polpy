import collections

import matplotlib.pyplot as plt
import numpy as np
from scipy import special

from threeML import PluginPrototype
from threeML.io.logging import setup_logger

from astromodels import Parameter, Uniform_prior
from astromodels.core.model import Model

from polpy.polresponse import PolResponse

logger = setup_logger(__name__)


class PolarizationLike(PluginPrototype):
    """
    Preliminary PolPy polarization class
    """

    def __init__(self, name, observation, background, response, verbose=False):
        """

        The Polarization likelihood for PolPy. This plugin is heavily modeled off
        the 3ML dispersion based plugins. It interpolates the spectral photon model
        over the scattering angle bins to allow for spectral + polarization analysis.

        :param name: The name of the plugin
        :param observation: The observation file
        :param background: The background file
        :param response: The polarization response

        :param verbose:

        """

        # initialise required variables
        self._observation = observation
        self._background = background

        self._observed_counts = observation.counts.astype(np.int64)
        self._background_counts = background.counts
        self._background_count_errors = background.count_errors
        self._scale = observation.exposure / background.exposure
        self._exposure = observation.exposure
        self._background_exposure = background.exposure

        # for fitting (define vars, to be assigned later)
        self._likelihood_model = None
        self._pol_angle = None
        self._pol_degree = None

        # verbose check
        self._verbose = verbose

        # observed and background counts must have the same number of bins
        if len(self._observed_counts) != len(self._background_counts):
            raise ValueError(
                "observed counts and background counts must have the same length, "
                f"got {len(self._observed_counts)} and {len(self._background_counts)}"
            )

        self._n_synthetic_datasets = 0

        # set up the effective area correction
        self._nuisance_parameter = Parameter(
            "cons_%s" % name,
            1.0,
            min_value=0.8,
            max_value=1.2,
            delta=0.05,
            free=False,
            desc="Effective area correction for %s" % name,
        )

        nuisance_parameters = collections.OrderedDict()
        nuisance_parameters[self._nuisance_parameter.name] = self._nuisance_parameter

        # pass to the plugin proto
        super(PolarizationLike, self).__init__(name, nuisance_parameters)

        # The following vectors are the ones that will be really used for the computation. At the beginning they just
        # point to the original ones, but if a rebinner is used and/or a mask is created through set_active_measurements,
        # they will contain the rebinned and/or masked versions

        self._current_observed_counts = self._observed_counts
        self._current_background_counts = self._background_counts
        self._current_background_count_errors = self._background_count_errors

        # we can either attach or build a response
        if not isinstance(response, PolResponse):
            raise TypeError(
                f"response must be a PolResponse, got {type(response).__name__}"
            )

        self._response = response

        # we also make sure the lengths match up here
        if self._response.n_scattering_bins != len(self._observation.counts):
            raise ValueError(
                "observation counts shape does not agree with response shape: "
                f"{len(self._observation.counts)} observed bins vs "
                f"{self._response.n_scattering_bins} response scattering bins"
            )

    def use_effective_area_correction(self, lower=0.5, upper=1.5):
        """
        Use an area constant to correct for response issues

        :param lower:
        :param upper:
        :return:
        """

        self._nuisance_parameter.free = True
        self._nuisance_parameter.bounds = (lower, upper)
        self._nuisance_parameter.prior = Uniform_prior(
            lower_bound=lower, upper_bound=upper
        )
        if self._verbose:
            logger.info("Using effective area correction")

    def fix_effective_area_correction(self, value=1):
        """

        fix the effective area correction to a particular values

        :param value:
        :return:
        """

        # allow the value to be outside the bounds
        if self._nuisance_parameter.max_value < value:

            self._nuisance_parameter.max_value = value + 0.1

        elif self._nuisance_parameter.min_value > value:

            self._nuisance_parameter.min_value = value - 0.1

        self._nuisance_parameter.fix = True
        self._nuisance_parameter.value = value

        if self._verbose:
            logger.info("Fixing effective area correction")

    @property
    def effective_area_correction(self):

        return self._nuisance_parameter

    def set_model(self, likelihood_model_instance: Model):
        """
        Set the model to be used in the joint minimization. Must be a LikelihoodModel instance.
        :param likelihood_model_instance: instance of Model
        :type likelihood_model_instance: astromodels.Model
        """

        if likelihood_model_instance is None:
            return

        self._pol_degree = None
        self._pol_angle = None

        for k, v in likelihood_model_instance.free_parameters.items():

            if "polarization.degree" in k:
                self._pol_degree = v

            if "polarization.angle" in k:
                self._pol_angle = v

        # Fall back to all parameters (including fixed ones) if either was not free
        if self._pol_degree is None or self._pol_angle is None:
            for k, v in likelihood_model_instance.parameters.items():

                if self._pol_degree is None and "polarization.degree" in k:
                    self._pol_degree = v

                if self._pol_angle is None and "polarization.angle" in k:
                    self._pol_angle = v

        # assign  the model
        self._likelihood_model = likelihood_model_instance

    def _get_model_counts(self):

        # get the interpolated metrics for current pol_ang and pol_deg for each energy (this will be NE x NScat)
        interp_rsp = self._response.evaluate_grid_point(
            self._pol_angle.value, self._pol_degree.value
        )

        # get the fluxes at energy bin edges and center
        flux_lo = self._likelihood_model.get_point_source_fluxes(
            0, self._response.ene_lo, tag=self._tag
        )
        flux_mid = self._likelihood_model.get_point_source_fluxes(
            0, self._response.ene_center, tag=self._tag
        )
        flux_hi = self._likelihood_model.get_point_source_fluxes(
            0, self._response.ene_hi, tag=self._tag
        )

        # use simpsons 3 point rule to integrate N(E)dE from e_lo to e_i
        flux_en = (
            (self._response.ene_hi - self._response.ene_lo)
            / 6.0
            * (flux_lo + 4.0 * flux_mid + flux_hi)
        )

        # multiply by effective area and sum to get total rate
        model_rate = flux_en @ interp_rsp

        return self._nuisance_parameter.value * self._exposure * model_rate

    def get_log_like(self):

        model_counts = self._get_model_counts()

        model_counts += self._current_background_counts * self._scale

        if np.any(model_counts < 0) or not np.all(np.isfinite(model_counts)):
            return -np.inf

        loglike = -(
            model_counts
            - self._current_observed_counts
            + special.xlogy(
                self._current_observed_counts, self._current_observed_counts
            )
            - special.xlogy(self._current_observed_counts, model_counts)
        )

        return np.sum(loglike)

    def inner_fit(self):

        return self.get_log_like()

    def get_number_of_data_points(self) -> int:
        """This returns the number of data points that are used to evaluate the
        likelihood.
        """

        return self._current_observed_counts.size

    def display(self):
        """
        Display the data, the best-fit model and the residuals
        """

        # bin edges (SA bins are contiguous) and bin centres / half-widths
        edges = np.asarray(self._observation.edges, dtype=float)
        centres = 0.5 * (edges[:-1] + edges[1:])
        half_widths = 0.5 * np.diff(edges)

        # observed counts with Poisson error
        obs_cnt = self._observed_counts
        obs_cnt_err = np.sqrt(obs_cnt)

        # background scaled to source exposure; use its own error, not sqrt(B)
        scaled_bkg_cnt = self._background_counts * self._scale
        if self._background_count_errors is None:  # Poisson (measured) background
            scaled_bkg_cnt_err = np.sqrt(self._background_counts) * self._scale
        else:  # polynomial background
            scaled_bkg_cnt_err = self._background_count_errors * self._scale

        # background-subtracted source counts and error
        source_cnt = obs_cnt - scaled_bkg_cnt
        source_cnt_err = np.sqrt(obs_cnt_err**2 + scaled_bkg_cnt_err**2)

        # model counts per bin
        model_cnt = self._get_model_counts()

        # data/model panel above, residuals panel below
        fig, (ax, ax_res) = plt.subplots(
            2,
            1,
            figsize=(8, 8),
            sharex=True,
            gridspec_kw={"height_ratios": [3, 1]},
        )

        # data at bin centres, with the bin width as x error
        ax.errorbar(
            centres,
            source_cnt,
            xerr=half_widths,
            yerr=source_cnt_err,
            fmt="o",
            ms=4,
            lw=1.5,
            capsize=0,
            label="Data",
            c="C4",
        )

        # model drawn as a step over the full bin widths
        ax.stairs(
            model_cnt,
            edges,
            lw=1.4,
            color="k",
            zorder=5,
            label="Best-Fit Model",
        )
        ax.legend(fontsize=12, loc="best")
        ax.set_ylabel("Counts")

        # residuals in units of sigma
        residuals = np.divide(
            source_cnt - model_cnt,
            source_cnt_err,
            out=np.zeros_like(model_cnt, dtype=float),
            where=source_cnt_err > 0,
        )
        ax_res.errorbar(centres, residuals, xerr=half_widths, fmt="o", ms=4, c="C4")
        ax_res.axhline(0, color="C3", lw=1.0)
        ax_res.set_ylabel("Residual (σ)")
        ax_res.set_xlabel("Scattering Angle (degrees)")

        fig.tight_layout()

        return fig

    @property
    def scattering_boundaries(self):
        """
        Scattering boundaries of channels currently in use (rebinned, if a rebinner is active)

        :return: (sa_min, sa_max)
        """

        scattering_edges = np.array(self._observation.edges)
        sa_min, sa_max = scattering_edges[:-1], scattering_edges[1:]

        return sa_min, sa_max

    @property
    def bin_widths(self):

        sa_min, sa_max = self.scattering_boundaries

        return sa_max - sa_min

    @property
    def observation(self):
        return self._observation

    @property
    def background(self):
        return self._background
