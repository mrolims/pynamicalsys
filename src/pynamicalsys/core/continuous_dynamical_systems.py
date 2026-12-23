# continuous_dynamical_systems.py

# Copyright (C) 2025-2026 Matheus Rolim Sales
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

import warnings
from numbers import Integral, Real
from typing import Any, Callable, Dict, List, Sequence, Union

import numpy as np
from numpy.typing import NDArray

from pynamicalsys.common.types import int_t, numeric_t, numeric_like_t

from pynamicalsys.common.display import render_latex

from pynamicalsys.continuous_time.step import evolve_system

from pynamicalsys.continuous_time.step_methods import (
    estimate_initial_step,
    rk4_step_wrapped,
    rk45_step_wrapped,
)

from pynamicalsys.continuous_time.trajectory import (
    generate_trajectory,
    ensemble_trajectories,
)

from pynamicalsys.continuous_time.poincare import (
    generate_poincare_section,
    ensemble_poincare_section,
)

from pynamicalsys.continuous_time.stroboscopic import (
    generate_stroboscopic_map,
    ensemble_stroboscopic_map,
)

from pynamicalsys.continuous_time.maxima_map import (
    generate_maxima_map,
    ensemble_maxima_map,
)

from pynamicalsys.continuous_time.basins import basin_of_attraction
from pynamicalsys.continuous_time.bifurcation import (
    MAXIMA_MAP,
    POINCARE_SECTION,
    STROBOSCOPIC_MAP,
    bifurcation_diagram as continuous_bifurcation_diagram,
)
from pynamicalsys.discrete_time.validators import validate_and_convert_param_range

from pynamicalsys.continuous_time.lyapunov import (
    lyapunov_exponents,
    maximum_lyapunov_exponent,
)

from pynamicalsys.continuous_time.clv import clv_angles, compute_clvs

from pynamicalsys.continuous_time.sali import sali

from pynamicalsys.continuous_time.ldi import ldi_k

from pynamicalsys.continuous_time.gali import gali_k

from pynamicalsys.continuous_time.fli import fli
from pynamicalsys.continuous_time.megno import megno

from pynamicalsys.continuous_time.rte import (
    recurrence_time_entropy as recurrence_time_entropy_core,
)

from pynamicalsys.continuous_time.hurst import hurst_exponent_wrapped

from pynamicalsys.continuous_time.models import (
    henon_heiles,
    henon_heiles_jacobian,
    lorenz_jacobian,
    lorenz_system,
    rossler_system,
    rossler_system_4D,
    rossler_system_4D_jacobian,
    rossler_system_jacobian,
    duffing,
    duffing_jacobian,
)


from pynamicalsys.continuous_time.validators import (
    validate_sample_times,
    validate_times,
)

from pynamicalsys.common.validators import (
    validate_initial_conditions,
    validate_parameters,
    validate_positive,
    validate_non_negative,
    validate_clv_pairs,
    validate_clv_subspaces,
    validate_norm,
    initial_deviation_vector,
    initial_deviation_vectors,
)


def _warn_if_not_finite(*results) -> None:
    """
    Emit a RuntimeWarning if any result contains infinite or NaN values.

    Parameters
    ----------
    *results : NDArray[np.float64] | np.float64 | list[NDArray[np.float64]]
        Results returned by a public method. A list, as returned for an
        ensemble of initial conditions, is checked element by element.
    """
    for result in results:
        arrays = result if isinstance(result, list) else [result]
        for array in arrays:
            if not np.all(np.isfinite(array)):
                warnings.warn(
                    "The result contains non-finite values (inf or NaN). The "
                    "solution may have diverged; consider a smaller time step "
                    "or the adaptive integrator.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                return


class ContinuousDynamicalSystem:
    """
    Class for defining, integrating, and analyzing continuous-time dynamical systems.

    This class represents systems of ordinary differential equations of the form

        du/dt = f(t, u; parameters),

    where `u` is the state vector and `f` is the vector field. A system can be
    created either from one of the built-in models or from user-supplied
    equations of motion, with an optional Jacobian for tangent-space and
    stability computations.

    The class provides fixed-step and adaptive-step integration together with
    tools for trajectory generation and nonlinear-dynamics analysis, including
    Poincaré sections, stroboscopic maps, maxima maps, Lyapunov exponents,
    covariant Lyapunov vectors (CLVs), SALI, LDI, GALI, FLI, MEGNO, recurrence time
    entropy, Hurst exponent estimation, and basin-of-attraction analysis.

    Parameters
    ----------
    model : str or None, optional
        Name of a built-in continuous-time model.
    equations_of_motion : callable or None, optional
        User-defined vector field with signature
        `f(time, u, parameters) -> NDArray[np.float64]`.
    jacobian : callable or None, optional
        Jacobian of the vector field with signature
        `J(time, u, parameters) -> NDArray[np.float64]`.
    system_dimension : int or None, optional
        Dimension of the state space for a custom system.
    parameters : array_like or None, optional
        Parameter vector for the system.
    number_of_parameters : int or None, optional
        Number of parameters expected by the custom system.

    Notes
    -----
    - A system can be created either from a built-in model or from custom
      equations of motion, but not both at the same time.
    - The Jacobian is optional for trajectory-level analysis, but it is required
      for Lyapunov exponents, CLVs, SALI, LDI, GALI, FLI, and MEGNO.
    - Built-in models and supported integrators can be queried with the
      corresponding class methods.

    See Also
    --------
    HamiltonianSystem : Class for separable Hamiltonian systems.
    DiscreteDynamicalSystem : Class for discrete-time maps.
    """

    __AVAILABLE_MODELS: Dict[str, Dict[str, Any]] = {
        "lorenz system": {
            "description": "3D Lorenz system",
            "equation": r"""
        \dot{x} = \sigma (y - x), \quad\\
        \dot{y} = x (\rho - z) - y, \quad\\
        \dot{z} = xy - \beta z
        """,
            "equation_readable": "x' = σ(y − x), y' = x(ρ − z) − y, z' = xy − βz",
            "notes": "Classic Lorenz 1963 model of atmospheric convection. Exhibits chaotic dynamics for some parameter values.",
            "has_jacobian": True,
            "has_variational_equations": True,
            "equations_of_motion": lorenz_system,
            "jacobian": lorenz_jacobian,
            "dimension": 3,
            "number_of_parameters": 3,
            "parameters": ["sigma", "rho", "beta"],
        },
        "henon heiles": {
            "description": "Two d.o.f. Hénon–Heiles system",
            "equation": r"""
        H = \frac{1}{2}(p_x^2 + p_y^2) + 
            \frac{1}{2}(x^2 + y^2) + 
            x^2 y - \frac{1}{3}y^3
        """,
            "equation_readable": "H = ½(pₓ² + pᵧ²) + ½(x² + y²) + x²y − y³/3",
            "notes": "Hamiltonian system modeling stellar motion near a galactic center; classic example of a mixed chaotic/regular system.",
            "has_jacobian": True,
            "has_variational_equations": True,
            "equations_of_motion": henon_heiles,
            "jacobian": henon_heiles_jacobian,
            "dimension": 4,
            "number_of_parameters": 0,
            "parameters": [],
        },
        "rossler system": {
            "description": "3D Rössler system",
            "equation": r"""
        \dot{x} = -y - z, \quad
        \dot{y} = x + a y, \quad
        \dot{z} = b + z(x - c)
        """,
            "equation_readable": "x' = −y − z, y' = x + a y, z' = b + z(x − c)",
            "notes": "Continuous-time chaotic system proposed by Otto Rössler (1976).",
            "has_jacobian": True,
            "has_variational_equations": True,
            "equations_of_motion": rossler_system,
            "jacobian": rossler_system_jacobian,
            "dimension": 3,
            "number_of_parameters": 3,
            "parameters": ["a", "b", "c"],
        },
        "4d rossler system": {
            "description": "4D Rössler system",
            "equation": r"""
        \dot{x} = -y - z, \quad
        \dot{y} = x + a y + w, \quad
        \dot{z} = b + z(x - c), \quad
        \dot{w} = -d y
        """,
            "equation_readable": "x' = −y − z, y' = x + a y + w, z' = b + z(x − c), w' = −d y",
            "notes": "A 4D generalization of the Rössler attractor with an added variable w.",
            "has_jacobian": True,
            "has_variational_equations": True,
            "equations_of_motion": rossler_system_4D,
            "jacobian": rossler_system_4D_jacobian,
            "dimension": 4,
            "number_of_parameters": 4,
            "parameters": ["a", "b", "c", "d"],
        },
        "duffing": {
            "description": "Duffing oscillator (nonlinear forced damped oscillator)",
            "equation": r"\ddot{x} + \delta \dot{x} - \alpha x + \beta x^3 = \gamma \cos(\omega t)",
            "equation_readable": "x'' + δ x' − α x + β x³ = γ cos(ω t)",
            "notes": "A nonlinear oscillator with a double-well potential, forced and damped; exhibits chaos under some parameters.",
            "has_jacobian": True,
            "has_variational_equations": True,
            "equations_of_motion": duffing,
            "jacobian": duffing_jacobian,
            "dimension": 2,
            "number_of_parameters": 5,
            "parameters": ["delta", "alpha", "beta", "gamma", "omega"],
        },
    }

    __AVAILABLE_INTEGRATORS: Dict[str, Dict[str, Any]] = {
        "rk4": {
            "description": "4th order Runge-Kutta method with fixed step size",
            "integrator": rk4_step_wrapped,
            "estimate_initial_step": False,
            "adaptive": False,
        },
        "rk45": {
            "description": "Adaptive 5th order Dormand-Prince Runge-Kutta method (RK45) with embedded 4th order error estimation",
            "integrator": rk45_step_wrapped,
            "estimate_initial_step": True,
            "adaptive": True,
        },
    }

    def __init__(
        self,
        model: str | None = None,
        equations_of_motion: Callable | None = None,
        jacobian: Callable | None = None,
        system_dimension: int | None = None,
        parameters: numeric_like_t | None = None,
        number_of_parameters: int | None = None,
    ) -> None:
        self.__equations_of_motion: Callable
        self.__jacobian: Callable | None
        self.__system_dimension: int
        self.__parameters: NDArray[np.float64] | None
        self.__number_of_parameters: int
        self.__model: str
        self.__atol: np.float64
        self.__rtol: np.float64
        self.__time_step: np.float64

        if model is not None and equations_of_motion is not None:
            raise ValueError("Cannot specify both model and custom system")

        if model is not None:
            model = model.lower()
            if model not in self.__AVAILABLE_MODELS:
                available = "\n".join(
                    f"- {name}: {info['description']}"
                    for name, info in self.__AVAILABLE_MODELS.items()
                )
                raise ValueError(
                    f"Model '{model}' not implemented. Available models:\n{available}"
                )

            model_info = self.__AVAILABLE_MODELS[model]

            self.__model = model
            self.__equations_of_motion = model_info["equations_of_motion"]
            self.__jacobian = model_info["jacobian"]
            self.__system_dimension = int(model_info["dimension"])
            self.__parameters = None
            self.__number_of_parameters = int(model_info["number_of_parameters"])

            if jacobian is not None:
                if not callable(jacobian):
                    raise TypeError("Custom Jacobian must be callable or None")
                self.__jacobian = jacobian

        elif equations_of_motion is not None and system_dimension is not None:
            if not callable(equations_of_motion):
                raise TypeError("Custom equations_of_motion must be callable")

            if jacobian is not None and not callable(jacobian):
                raise TypeError("Custom Jacobian must be callable or None")

            validate_positive(system_dimension, "system_dimension", Integral)

            if number_of_parameters is not None:
                validate_non_negative(
                    number_of_parameters, "number_of_parameters", Integral
                )

            validated_parameters: NDArray[np.float64] | None
            validated_number_of_parameters: int

            if parameters is not None:
                parameters_input: numeric_like_t = parameters

                if isinstance(parameters_input, (int, float, np.integer, np.floating)):
                    validated_number_of_parameters = 1
                else:
                    parameters_arr = np.asarray(parameters_input, dtype=np.float64)
                    if parameters_arr.ndim != 1:
                        raise ValueError(
                            f"`parameters` must be a 1D array or scalar. Got shape {parameters_arr.shape}."
                        )
                    validated_number_of_parameters = int(parameters_arr.size)

                if (
                    number_of_parameters is not None
                    and validated_number_of_parameters != number_of_parameters
                ):
                    raise ValueError(
                        f"Expected {number_of_parameters} parameter(s), but got {validated_number_of_parameters}."
                    )

                validated_parameters = validate_parameters(
                    parameters_input, validated_number_of_parameters
                )
            else:
                if number_of_parameters is None:
                    raise ValueError(
                        "For a custom system, you must provide either parameters or number_of_parameters."
                    )

                validated_number_of_parameters = int(number_of_parameters)
                validated_parameters = None
            self.__model = "custom"
            self.__equations_of_motion = equations_of_motion
            self.__jacobian = jacobian
            self.__system_dimension = int(system_dimension)
            self.__parameters = validated_parameters
            self.__number_of_parameters = validated_number_of_parameters

        else:
            raise ValueError(
                "Must specify either a model name or a custom system with equations_of_motion, system_dimension, and parameters or number_of_parameters."
            )

        self.__integrator = "rk4"
        self.__integrator_func = rk4_step_wrapped
        self.__time_step = np.float64(1e-2)
        self.__atol = np.float64(1e-6)
        self.__rtol = np.float64(1e-3)

    @classmethod
    def available_models(cls) -> List[str]:
        """Return a list of available models."""
        return list(cls.__AVAILABLE_MODELS.keys())

    @classmethod
    def available_integrators(cls) -> List[str]:
        """Return a list of available integrators."""
        return list(cls.__AVAILABLE_INTEGRATORS.keys())

    @property
    def info(self) -> Dict[str, Any]:
        """
        Return a dictionary with information about the current model.

        Returns
        -------
        dict
            Metadata for the selected model. The `"equation"` entry renders as
            typeset mathematics when IPython is installed (optional extra
            `pynamicalsys[notebook]`) and is returned as the raw LaTeX source
            otherwise. A plain-text form is always available under
            `"equation_readable"`.

        Raises
        ------
        ValueError
            If the system was not created from a built-in model.
        """

        if self.__model is None:
            raise ValueError(
                "The 'info' property is only available when a model is provided."
            )

        model = self.__model.lower()

        info = dict(self.__AVAILABLE_MODELS[model])
        info["equation"] = render_latex(info["equation"])

        return info

    @property
    def integrator_info(self) -> Dict[str, Any]:
        """
        Return a dictionary with information about the current integrator.

        Returns
        -------
        dict
            A copy of the integrator metadata: its description, its step
            function, whether the initial step size is estimated, and whether
            the step size is adaptive. Modifying the returned dictionary does
            not affect the integrator.
        """
        integrator = self.__integrator.lower()

        return dict(self.__AVAILABLE_INTEGRATORS[integrator])

    def integrator(
        self,
        integrator: str,
        time_step: np.float64 = np.float64(1e-2),
        atol: np.float64 = np.float64(1e-6),
        rtol: np.float64 = np.float64(1e-3),
    ):
        """Define the integrator.

        Parameters
        ----------
        integrator : str
            The integrator name, case-insensitive. Available options are
            'rk4' and 'rk45'
        time_step : np.float64, optional
            The integration time step when `integrator='rk4'`, by default 1e-2
        atol : np.float64, optional
            The absolute tolerance used when `integrator='rk45'`, by default 1e-6
        rtol : np.float64, optional
            The relative tolerance used when `integrator='rk45'`, by default 1e-3

        Raises
        ------
        ValueError
            If `time_step` or `atol` is not positive, or `rtol` is negative.
            If `integrator` is not available.
        TypeError
            - If `integrator` is not a string.
            - If `time_step`, `atol`, or `rtol` are not valid numbers

        Notes
        -----
        Every call sets `time_step`, `atol`, and `rtol`. An argument that is not
        passed is set to its default value instead of keeping the value from a
        previous call. For example, `ds.integrator("rk45", atol=1e-10)` sets
        `rtol` back to `1e-3`.

        Examples
        --------
        >>> from pynamicalsys import ContinuousDynamicalSystem as cds
        >>> cds.available_integrators()
        ['rk4', 'rk45']
        >>> ds = cds(model="lorenz system")
        >>> ds.integrator("rk4", time_step=0.001) #  To use the RK4 integrator
        >>> ds.integrator("rk45", atol=1e-10, rtol=1e-8) #  To use the RK45 integrator
        """

        if not isinstance(integrator, str):
            raise TypeError("integrator must be a string.")
        validate_positive(time_step, "time_step", type_=Real)
        validate_positive(atol, "atol", type_=Real)
        validate_non_negative(rtol, "rtol", type_=Real)

        integrator = integrator.lower()
        if integrator not in self.__AVAILABLE_INTEGRATORS:
            available = "\n".join(
                f"- {name}: {info['description']}"
                for name, info in self.__AVAILABLE_INTEGRATORS.items()
            )
            raise ValueError(
                f"Integrator '{integrator}' not implemented. Available integrators:\n{available}"
            )

        self.__integrator = integrator
        self.__integrator_func = self.__AVAILABLE_INTEGRATORS[integrator]["integrator"]
        self.__time_step = time_step
        self.__atol = atol
        self.__rtol = rtol

    def set_parameters(
        self, parameters: Union[NDArray[np.float64], Sequence[float], float]
    ) -> None:
        """
        Set the parameter vector of the dynamical system.

        This method validates and stores the model parameters. The input can
        be a scalar, a sequence of floats, or a NumPy array. It is internally
        converted into a ``float64`` NumPy array of the appropriate size.

        Parameters
        ----------
        parameters : float or sequence of float or ndarray of shape (P,)
            The parameter set to be used by the system.

        Returns
        -------
        None
        """
        parameters = validate_parameters(parameters, self.__number_of_parameters)
        self.__parameters = parameters

    def get_parameters(self) -> NDArray[np.float64] | None:
        """
        Return the current parameter vector of the dynamical system.

        Returns
        -------
        ndarray of float64, shape (P,)
            The parameter vector currently stored in the system.
        """
        return self.__parameters

    def __get_initial_time_step(
        self, u: NDArray[np.float64], parameters: NDArray[np.float64]
    ) -> np.float64:
        if self.integrator_info["estimate_initial_step"]:
            # For an ensemble, estimate from the first initial condition. The
            # adaptive integrator corrects the step size of every trajectory
            # from its first step onwards.
            if u.ndim > 1:
                u = u[0]
            time_step = estimate_initial_step(
                np.float64(0.0),
                u,
                parameters,
                self.__equations_of_motion,
                atol=self.__atol,
                rtol=self.__rtol,
            )
        else:
            time_step = self.__time_step

        return np.float64(time_step)

    def __validate_sample_times(
        self,
        sample_times,
        transient_time: np.float64 | None,
        total_time: np.float64,
    ) -> NDArray[np.float64]:
        """
        Validate the sample times and, for a fixed-step integrator, round them.

        With an adaptive integrator, the sample times are returned sorted and
        without duplicates, and the integration lands exactly on each of them.
        With a fixed-step integrator, each sample time is rounded to the
        nearest time `transient_time + n * time_step`, with `n >= 1`, so that
        the step size stays constant. A rounded time beyond `total_time` is
        replaced by `total_time`, where the last step ends. Duplicates created
        by the rounding are removed.
        """
        start = np.float64(0.0) if transient_time is None else transient_time
        sample_times_arr = validate_sample_times(sample_times, start, total_time)

        if self.integrator_info["adaptive"]:
            return sample_times_arr

        steps = np.rint((sample_times_arr - start) / self.__time_step)
        rounded = start + np.maximum(steps, 1.0) * self.__time_step
        # Times beyond `total_time`, or within round-off of it, end there.
        near_end = rounded >= total_time - 1e-6 * self.__time_step
        rounded[near_end] = total_time
        return np.unique(rounded)

    def evolve_system(
        self,
        u: numeric_like_t,
        total_time: numeric_t,
        parameters: numeric_like_t | None = None,
    ) -> NDArray[np.float64]:
        """
        Evolve the dynamical system from the given initial condition over a specified time interval.

        Parameters
        ----------
        u : numeric_like_t
            Initial condition of the system. It must define a 1D state vector whose
            length matches the system dimension.
        total_time : numeric_t
            Total integration time.
        parameters : numeric_like_t | None, optional
            Parameters of the system. If `None`, the parameters stored in the
            instance are used.

        Returns
        -------
        NDArray[np.float64]
            State of the system at `time = total_time`.

        Raises
        ------
        ValueError
            - If `u` does not match the system dimension.
            - If the number of parameters does not match the expected number.
            - If `total_time` is negative.
        TypeError
            - If `total_time` is not a valid real number.

        Warns
        -----
        RuntimeWarning
            If the result contains infinite or NaN values, which usually means
            that the solution diverged.

        Examples
        --------
        >>> from pynamicalsys import ContinuousDynamicalSystem as cds
        >>> ds = cds(model="lorenz system")
        >>> ds.integrator("rk4", time_step=0.01)
        >>> parameters = [10.0, 28.0, 8.0 / 3.0]
        >>> u0 = [1.0, 1.0, 1.0]
        >>> ds.evolve_system(u0, 10.0, parameters=parameters)

        >>> ds.integrator("rk45", atol=1e-8, rtol=1e-6)
        >>> ds.evolve_system(u0, 10.0, parameters=parameters)
        """
        u = validate_initial_conditions(
            u, self.__system_dimension, allow_ensemble=False
        )

        if parameters is None:
            parameters = self.__parameters
        parameters = validate_parameters(parameters, self.__number_of_parameters)

        _, total_time = validate_times(None, total_time)

        time_step = self.__get_initial_time_step(u, parameters)

        result = evolve_system(
            u=u,
            parameters=parameters,
            total_time=total_time,
            equations_of_motion=self.__equations_of_motion,
            time_step=time_step,
            atol=self.__atol,
            rtol=self.__rtol,
            integrator=self.__integrator_func,
        )
        _warn_if_not_finite(result)
        return result

    def trajectory(
        self,
        u: numeric_like_t,
        total_time: numeric_t,
        parameters: numeric_like_t | None = None,
        transient_time: numeric_t | None = None,
        sample_times: Sequence[numeric_t] | NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64] | list[NDArray[np.float64]]:
        """
        Compute the trajectory of the dynamical system over a specified time interval.

        Parameters
        ----------
        u : numeric_like_t
            Initial condition or ensemble of initial conditions. It must define either
            a 1D state vector of length equal to the system dimension or a 2D array
            whose rows are valid initial conditions.
        total_time : numeric_t
            Final integration time, measured from the initial condition, so it
            includes `transient_time`.
        parameters : numeric_like_t | None, optional
            Parameters of the system. If `None`, the parameters stored in the
            instance are used.
        transient_time : numeric_t | None, optional
            Initial integration time discarded before storing the trajectory.
        sample_times : array-like | None, optional
            Times at which the state is stored, measured from the initial
            condition like `total_time`. They must lie in
            `(transient_time, total_time]`, and they are sorted with duplicates
            removed. Only these times are stored, and the integration stops at
            the last of them. With an adaptive integrator, the integration
            lands exactly on each time. With a fixed-step integrator, each time
            is rounded to the nearest time `transient_time + n * time_step`,
            with `n >= 1`, so that the step size stays constant. A time rounded
            beyond `total_time` becomes `total_time`, and duplicates created by
            the rounding are removed. If `None`, the state is stored after every
            accepted integration step.

        Returns
        -------
        NDArray[np.float64] | list[NDArray[np.float64]]
            The stored states. Each row contains the time followed by the state
            coordinates. The initial state, at time zero or at the end of the
            transient, is not stored.

            - If `u` is one initial condition, returns an array of shape
              `(num_samples, neq + 1)`. Without `sample_times`, `num_samples`
              is the number of accepted steps after the transient. With
              `sample_times`, it is the number of times that remain after
              sorting, removing duplicates and, with a fixed-step integrator,
              rounding, and the first column contains these times.
            - If `u` is an ensemble of initial conditions, returns a list with
              one such array per initial condition. With an adaptive integrator
              and no `sample_times`, the arrays can have different numbers of
              rows. Otherwise, all of them have the same number of rows, and
              `np.stack(result)` gives an array of shape
              `(num_ic, num_samples, neq + 1)`.

        Raises
        ------
        ValueError
            - If `u` does not match the system dimension.
            - If the number of parameters does not match the expected number.
            - If `total_time` is negative.
            - If `transient_time` is negative or not smaller than `total_time`.
            - If `sample_times` contains values outside
              `(transient_time, total_time]`.
        TypeError
            - If `total_time` or `transient_time` is not a valid real number.
            - If `sample_times` cannot be converted to a 1D array of real numbers.

        Warns
        -----
        RuntimeWarning
            If the result contains infinite or NaN values, which usually means
            that the solution diverged.

        Examples
        --------
        >>> from pynamicalsys import ContinuousDynamicalSystem as cds
        >>> ds = cds(model="lorenz system")
        >>> u0 = [0.1, 0.1, 0.1]
        >>> parameters = [10.0, 28.0, 8.0 / 3.0]
        >>> traj = ds.trajectory(u0, 700.0, parameters=parameters, transient_time=500.0)

        >>> u0s = [
        ...     [0.1, 0.1, 0.1],
        ...     [0.2, 0.2, 0.2],
        ...     [0.3, 0.3, 0.3],
        ... ]
        >>> trajs = ds.trajectory(u0s, 700.0, parameters=parameters, transient_time=500.0)
        """
        u = validate_initial_conditions(u, self.__system_dimension)

        if parameters is None and self.__parameters is not None:
            parameters = self.__parameters
        else:
            parameters = validate_parameters(parameters, self.__number_of_parameters)

        transient_time, total_time = validate_times(transient_time, total_time)

        sample_times_arr = None
        if sample_times is not None:
            sample_times_arr = self.__validate_sample_times(
                sample_times, transient_time, total_time
            )

        time_step = self.__get_initial_time_step(u, parameters)

        if u.ndim == 1:
            result = generate_trajectory(
                u=u,
                parameters=parameters,
                total_time=total_time,
                equations_of_motion=self.__equations_of_motion,
                transient_time=transient_time,
                time_step=time_step,
                atol=self.__atol,
                rtol=self.__rtol,
                integrator=self.__integrator_func,
                sample_times=sample_times_arr,
            )
            _warn_if_not_finite(result)
            return result

        result = ensemble_trajectories(
            u=u,
            parameters=parameters,
            total_time=total_time,
            equations_of_motion=self.__equations_of_motion,
            transient_time=transient_time,
            time_step=time_step,
            atol=self.__atol,
            rtol=self.__rtol,
            integrator=self.__integrator_func,
            sample_times=sample_times_arr,
        )
        _warn_if_not_finite(result)
        return result

    def poincare_section(
        self,
        u: numeric_like_t,
        num_intersections: int_t,
        section_index: int_t,
        section_value: numeric_t,
        parameters: numeric_like_t | None = None,
        transient_time: numeric_t | None = None,
        crossing: int_t = 1,
    ) -> NDArray[np.float64]:
        """
        Compute the Poincaré section of the dynamical system for given initial conditions.

        A Poincaré section records the points where a trajectory intersects a chosen
        hypersurface in phase space. This reduces a continuous flow to a lower-dimensional
        map, making it easier to identify periodic, quasi-periodic, or chaotic motion.

        Parameters
        ----------
        u : numeric_like_t
            Initial condition or ensemble of initial conditions. It must define either
            a 1D state vector of length equal to the system dimension or a 2D array
            whose rows are valid initial conditions.
        num_intersections : int_t
            Number of intersections to record.
        section_index : int_t
            Index of the coordinate defining the Poincaré section.
        section_value : numeric_t
            Value of the coordinate at which the section is defined.
        parameters : numeric_like_t | None, optional
            Parameters of the system. If `None`, the parameters stored in the
            instance are used.
        transient_time : numeric_t | None, optional
            Initial integration time discarded before recording the section.
        crossing : int_t, optional
            Type of crossing to consider:
            - `1`  : positive crossings
            - `-1` : negative crossings
            - `0`  : all crossings

        Returns
        -------
        NDArray[np.float64]
            Poincaré section points.

            - If `u` is one initial condition, returns an array of shape
              `(num_intersections, neq + 1)`, where the first column is the crossing
              time and the remaining columns are the state coordinates.
            - If `u` is an ensemble of initial conditions, returns an array of shape
              `(num_ic, num_intersections, neq + 1)`.

        Raises
        ------
        ValueError
            - If `u` does not match the system dimension.
            - If the number of parameters does not match the expected number.
            - If `num_intersections` is negative.
            - If `section_index` is outside the valid coordinate range.
            - If `transient_time` is negative or not smaller than the total integration time
              when such a comparison is required elsewhere.
            - If `crossing` is not one of `-1`, `0`, or `1`.
        TypeError
            - If `section_value` is not a valid real number.
            - If `num_intersections`, `section_index`, or `crossing` are not integers.
            - If `transient_time` is not a valid real number.

        Warns
        -----
        RuntimeWarning
            If the result contains infinite or NaN values, which usually means
            that the solution diverged.

        Examples
        --------
        >>> from pynamicalsys import ContinuousDynamicalSystem as cds
        >>> ds = cds(model="lorenz system")
        >>> u0 = [0.1, 0.1, 0.1]
        >>> parameters = [10.0, 28.0, 8.0 / 3.0]
        >>> ps = ds.poincare_section(
        ...     u0,
        ...     num_intersections=500,
        ...     section_index=2,
        ...     section_value=25.0,
        ...     parameters=parameters,
        ... )

        >>> u0s = [[0.1, 0.1, 0.1], [0.2, 0.2, 0.2]]
        >>> ps_ensemble = ds.poincare_section(
        ...     u0s,
        ...     num_intersections=500,
        ...     section_index=2,
        ...     section_value=25.0,
        ...     parameters=parameters,
        ... )
        """
        u = validate_initial_conditions(u, self.__system_dimension)

        if parameters is None and self.__parameters is not None:
            parameters = self.__parameters
        else:
            parameters = validate_parameters(parameters, self.__number_of_parameters)

        validate_non_negative(num_intersections, "num_intersections", Integral)
        validate_non_negative(section_index, "section_index", Integral)

        if section_index >= self.__system_dimension:
            raise ValueError("section_index must be smaller than system_dimension")

        if isinstance(section_value, bool) or not isinstance(section_value, Real):
            raise TypeError("section_value must be a valid real number")
        section_value = np.float64(section_value)

        transient_time, _ = validate_times(transient_time, 1.0e300)

        if isinstance(crossing, bool) or not isinstance(crossing, Integral):
            raise TypeError("crossing must be an integer")
        if crossing not in (-1, 0, 1):
            raise ValueError(
                "crossing must be -1 (downward), 0 (all crossings), or 1 (upward)"
            )

        time_step = self.__get_initial_time_step(u, parameters)

        if u.ndim == 1:
            result = generate_poincare_section(
                u=u,
                parameters=parameters,
                num_intersections=int(num_intersections),
                equations_of_motion=self.__equations_of_motion,
                transient_time=transient_time,
                time_step=time_step,
                atol=self.__atol,
                rtol=self.__rtol,
                integrator=self.__integrator_func,
                section_index=int(section_index),
                section_value=section_value,
                crossing=int(crossing),
            )
            _warn_if_not_finite(result)
            return result

        result = ensemble_poincare_section(
            u=u,
            parameters=parameters,
            num_intersections=int(num_intersections),
            equations_of_motion=self.__equations_of_motion,
            transient_time=transient_time,
            time_step=time_step,
            atol=self.__atol,
            rtol=self.__rtol,
            integrator=self.__integrator_func,
            section_index=int(section_index),
            section_value=section_value,
            crossing=int(crossing),
        )
        _warn_if_not_finite(result)
        return result

    def stroboscopic_map(
        self,
        u: numeric_like_t,
        num_samples: int_t,
        sampling_time: numeric_t,
        parameters: numeric_like_t | None = None,
        transient_time: numeric_t | None = None,
    ) -> NDArray[np.float64]:
        """
        Compute the stroboscopic map of the dynamical system for given initial conditions.

        A stroboscopic map samples the state of a continuous-time system at fixed time
        intervals. This converts the flow into a discrete sequence that can reveal
        periodicity, phase locking, and bifurcations.

        Parameters
        ----------
        u : numeric_like_t
            Initial condition or ensemble of initial conditions. It must define either
            a 1D state vector of length equal to the system dimension or a 2D array
            whose rows are valid initial conditions.
        num_samples : int_t
            Number of samples to record.
        sampling_time : numeric_t
            Time interval between consecutive samples.
        parameters : numeric_like_t | None, optional
            Parameters of the system. If `None`, the parameters stored in the
            instance are used.
        transient_time : numeric_t | None, optional
            Initial integration time discarded before recording the map.

        Returns
        -------
        NDArray[np.float64]
            Stroboscopic map points.

            - If `u` is one initial condition, returns an array of shape
              `(num_samples, neq + 1)`, where the first column is time and the
              remaining columns are the sampled state coordinates.
            - If `u` is an ensemble of initial conditions, returns an array of shape
              `(num_ic, num_samples, neq + 1)`.

        Raises
        ------
        ValueError
            - If `u` does not match the system dimension.
            - If the number of parameters does not match the expected number.
            - If `num_samples` is negative.
            - If `sampling_time` is not positive.
            - If `transient_time` is negative.
        TypeError
            - If `num_samples` is not an integer.
            - If `sampling_time` or `transient_time` is not a valid real number.

        Warns
        -----
        RuntimeWarning
            If the result contains infinite or NaN values, which usually means
            that the solution diverged.

        Examples
        --------
        >>> from pynamicalsys import ContinuousDynamicalSystem as cds
        >>> ds = cds(model="lorenz system")
        >>> u0 = [0.1, 0.1, 0.1]
        >>> parameters = [10.0, 28.0, 8.0 / 3.0]
        >>> smap = ds.stroboscopic_map(
        ...     u0,
        ...     num_samples=500,
        ...     sampling_time=0.1,
        ...     parameters=parameters,
        ... )

        >>> u0s = [[0.1, 0.1, 0.1], [0.2, 0.2, 0.2]]
        >>> smap_ensemble = ds.stroboscopic_map(
        ...     u0s,
        ...     num_samples=500,
        ...     sampling_time=0.1,
        ...     parameters=parameters,
        ... )
        """
        u = validate_initial_conditions(u, self.__system_dimension)

        if parameters is None and self.__parameters is not None:
            parameters = self.__parameters
        else:
            parameters = validate_parameters(parameters, self.__number_of_parameters)

        validate_non_negative(num_samples, "num_samples", Integral)
        num_samples = int(num_samples)
        validate_positive(sampling_time, "sampling_time", Real)
        sampling_time = np.float64(sampling_time)

        transient_time, _ = validate_times(transient_time, 1.0e300)

        time_step = self.__get_initial_time_step(u, parameters)

        if u.ndim == 1:
            result = generate_stroboscopic_map(
                u=u,
                parameters=parameters,
                num_intersections=num_samples,
                sampling_time=sampling_time,
                equations_of_motion=self.__equations_of_motion,
                transient_time=transient_time,
                time_step=time_step,
                atol=self.__atol,
                rtol=self.__rtol,
                integrator=self.__integrator_func,
            )
            _warn_if_not_finite(result)
            return result

        result = ensemble_stroboscopic_map(
            u=u,
            parameters=parameters,
            num_intersections=num_samples,
            sampling_time=sampling_time,
            equations_of_motion=self.__equations_of_motion,
            transient_time=transient_time,
            time_step=time_step,
            atol=self.__atol,
            rtol=self.__rtol,
            integrator=self.__integrator_func,
        )
        _warn_if_not_finite(result)
        return result

    def maxima_map(
        self,
        u: numeric_like_t,
        num_points: int_t,
        maxima_index: int_t,
        parameters: numeric_like_t | None = None,
        transient_time: numeric_t | None = None,
    ) -> NDArray[np.float64]:
        """
        Compute the maxima map of the dynamical system for given initial conditions.

        A maxima map records the local maxima of a chosen system variable along the
        trajectory. By plotting successive maxima, one obtains a discrete return map
        that can reveal oscillation amplitudes, period-doubling cascades, and other
        nonlinear behavior.

        Parameters
        ----------
        u : numeric_like_t
            Initial condition or ensemble of initial conditions. It must define either
            a 1D state vector of length equal to the system dimension or a 2D array
            whose rows are valid initial conditions.
        num_points : int_t
            Number of maxima points to record.
        maxima_index : int_t
            Index of the state variable whose maxima are recorded.
        parameters : numeric_like_t | None, optional
            Parameters of the system. If `None`, the parameters stored in the
            instance are used.
        transient_time : numeric_t | None, optional
            Initial integration time discarded before recording the maxima map.

        Returns
        -------
        NDArray[np.float64]
            Maxima map points.

            - If `u` is one initial condition, returns an array of shape
              `(num_points, neq + 1)`, where the first column is time and the
              remaining columns are the state coordinates at each detected maximum.
            - If `u` is an ensemble of initial conditions, returns an array of shape
              `(num_ic, num_points, neq + 1)`.

        Raises
        ------
        ValueError
            - If `u` does not match the system dimension.
            - If the number of parameters does not match the expected number.
            - If `num_points` is negative.
            - If `maxima_index` is outside the valid coordinate range.
            - If `transient_time` is negative.
        TypeError
            - If `num_points` or `maxima_index` is not an integer.
            - If `transient_time` is not a valid real number.

        Warns
        -----
        RuntimeWarning
            If the result contains infinite or NaN values, which usually means
            that the solution diverged.

        Examples
        --------
        >>> from pynamicalsys import ContinuousDynamicalSystem as cds
        >>> ds = cds(model="lorenz system")
        >>> u0 = [0.1, 0.1, 0.1]
        >>> parameters = [10.0, 28.0, 8.0 / 3.0]
        >>> mmap = ds.maxima_map(u0, 500, 0, parameters=parameters)
        >>> mmap.shape
        (500, 4)

        >>> u0s = [[0.1, 0.1, 0.1], [0.2, 0.2, 0.2]]
        >>> mmap_ensemble = ds.maxima_map(u0s, 500, 0, parameters=parameters)
        >>> mmap_ensemble.shape
        (2, 500, 4)
        """
        u = validate_initial_conditions(u, self.__system_dimension)

        if parameters is None and self.__parameters is not None:
            parameters = self.__parameters
        else:
            parameters = validate_parameters(parameters, self.__number_of_parameters)

        validate_non_negative(num_points, "num_points", Integral)
        validate_non_negative(maxima_index, "maxima_index", Integral)

        if maxima_index >= self.__system_dimension:
            raise ValueError("maxima_index must be smaller than system_dimension")

        transient_time, _ = validate_times(transient_time, 1.0e300)

        time_step = self.__get_initial_time_step(u, parameters)

        if u.ndim == 1:
            result = generate_maxima_map(
                u=u,
                parameters=parameters,
                num_peaks=int(num_points),
                maxima_index=int(maxima_index),
                equations_of_motion=self.__equations_of_motion,
                transient_time=transient_time,
                time_step=time_step,
                atol=self.__atol,
                rtol=self.__rtol,
                integrator=self.__integrator_func,
            )
            _warn_if_not_finite(result)
            return result

        result = ensemble_maxima_map(
            u=u,
            parameters=parameters,
            num_peaks=int(num_points),
            maxima_index=int(maxima_index),
            equations_of_motion=self.__equations_of_motion,
            transient_time=transient_time,
            time_step=time_step,
            atol=self.__atol,
            rtol=self.__rtol,
            integrator=self.__integrator_func,
        )
        _warn_if_not_finite(result)
        return result

    def bifurcation_diagram(
        self,
        u: numeric_like_t,
        param_index: int_t,
        param_range: NDArray[np.float64] | tuple[float, float, int],
        num_intersections: int_t,
        map_type: str,
        parameters: numeric_like_t | None = None,
        transient_time: numeric_t | None = None,
        section_index: int_t | None = None,
        section_value: numeric_t | None = None,
        crossing: int_t | None = None,
        sampling_time: numeric_t | None = None,
        maxima_index: int_t | None = None,
        observable_index: int_t | None = None,
        continuation: bool = False,
        return_last_state: bool = False,
    ) -> (
        tuple[NDArray[np.float64], NDArray[np.float64]]
        | tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
    ):
        """
        Compute a bifurcation diagram by varying one parameter and recording one
        coordinate of a reduced map at each value.

        For each parameter value, the system is integrated from the initial
        condition, the transient is discarded, and `num_intersections` points of
        the selected map are computed, as `poincare_section`,
        `stroboscopic_map`, or `maxima_map` would. The coordinate
        `observable_index` of these points is recorded.

        Parameters
        ----------
        u : numeric_like_t
            Initial condition of shape `(system_dimension,)`.
        param_index : int_t
            Index of the parameter to be varied.
        param_range : NDArray[np.float64] | tuple[float, float, int]
            Parameter values used in the sweep. It can be either:

            - a 1D array of parameter values, or
            - a tuple `(start, stop, num_points)` passed to `numpy.linspace`.
        num_intersections : int_t
            Number of map points recorded at each parameter value.
        map_type : str
            Reduced map, case-insensitive:

            - `"PS"`: Poincaré section, defined by `section_index`,
              `section_value`, and `crossing`.
            - `"SM"`: stroboscopic map, sampled every `sampling_time`.
            - `"MM"`: maxima map of the coordinate `maxima_index`.
        parameters : numeric_like_t | None, optional
            The parameters other than the one at `param_index`, in order, so
            it has `number_of_parameters - 1` entries. If None, the stored
            system parameters are used, with the entry at `param_index`
            overwritten during the sweep. It can be omitted for systems with a
            single parameter.
        transient_time : numeric_t | None, optional
            Integration time discarded at each parameter value. If None, no
            transient is discarded.
        section_index : int_t | None, optional
            Index of the coordinate that defines the section, for `"PS"`.
        section_value : numeric_t | None, optional
            Value of that coordinate on the section, for `"PS"`.
        crossing : int_t | None, optional
            Direction of the crossings recorded, for `"PS"`: `1` upward, `-1`
            downward, or `0` both.
        sampling_time : numeric_t | None, optional
            Time between consecutive samples, for `"SM"`.
        maxima_index : int_t | None, optional
            Index of the coordinate whose maxima are recorded, for `"MM"`.
        observable_index : int_t | None, optional
            Index of the state coordinate recorded at each map point. If None,
            `maxima_index` for `"MM"`, the first coordinate other than
            `section_index` for `"PS"`, since `section_index` is constant on the
            section, and `0` for `"SM"`.
        continuation : bool, optional
            If True, each parameter value starts from the state at the last map
            point of the previous one, and the values are computed in order.
            Otherwise every value starts from `u`, and the values are computed
            in parallel. Default is False.
        return_last_state : bool, optional
            If True, also return the state at the last map point of the last
            parameter value. Default is False.

        Returns
        -------
        tuple
            `(param_values, results)`, or
            `(param_values, results, last_state)` if `return_last_state` is
            True, where:

            - `param_values` has shape `(num_points,)`
            - `results` has shape `(num_points, num_intersections)`, and row
              `i` holds the coordinate `observable_index` of the map points at
              `param_values[i]`
            - `last_state` has shape `(system_dimension,)`

        Raises
        ------
        ValueError
            - If `u` is not compatible with the system dimension.
            - If `parameters` does not have `number_of_parameters - 1` entries.
            - If `parameters` is None, no parameters are stored, and the system
              has more than one parameter.
            - If `param_index`, `observable_index`, `section_index`, or
              `maxima_index` is out of bounds.
            - If `num_intersections` is not positive.
            - If `map_type` is not `"PS"`, `"SM"`, or `"MM"`, or the arguments of
              the selected map are missing.
            - If `crossing` is not one of `-1`, `0`, or `1`.
            - If `sampling_time` is not positive.
            - If `transient_time` is negative.
        TypeError
            - If `map_type` is not a string.
            - If `param_index`, `num_intersections`, `observable_index`,
              `section_index`, `crossing`, or `maxima_index` is not an integer.
            - If `section_value`, `sampling_time`, or `transient_time` is not a
              valid real number.
            - If `continuation` or `return_last_state` is not a boolean.

        Warns
        -----
        RuntimeWarning
            If the results contain infinite or NaN values, which usually means
            that the solution diverged.

        Notes
        -----
        With `continuation=True`, the integration time restarts at zero for each
        parameter value. For a periodically forced system with `"SM"`, choose a
        `transient_time` that is a multiple of `sampling_time`, so that each
        value starts at the same phase of the forcing.

        Examples
        --------
        >>> from pynamicalsys import ContinuousDynamicalSystem as cds
        >>> system = cds(model="rossler system")
        >>> system.set_parameters([0.2, 0.2, 4.0])
        >>> param_values, z_maxima = system.bifurcation_diagram(
        ...     [1.0, 1.0, 0.0],
        ...     param_index=2,
        ...     param_range=(2.0, 6.0, 200),
        ...     num_intersections=100,
        ...     map_type="MM",
        ...     maxima_index=2,
        ...     transient_time=500.0,
        ... )
        >>> z_maxima.shape
        (200, 100)
        """
        u_arr = validate_initial_conditions(
            u, self.__system_dimension, allow_ensemble=False
        )

        validate_non_negative(param_index, "param_index", Integral)
        if param_index >= self.__number_of_parameters:
            raise ValueError(
                f"param_index {param_index} out of bounds for system with "
                f"{self.__number_of_parameters} parameters"
            )

        param_values = validate_and_convert_param_range(param_range)
        validate_positive(num_intersections, "num_intersections", Integral)
        transient_time, _ = validate_times(transient_time, np.float64(1.0e300))

        if not isinstance(map_type, str):
            raise TypeError("map_type must be a string")
        map_type = map_type.upper()

        if map_type == "PS":
            if section_index is None or section_value is None or crossing is None:
                raise ValueError(
                    "When map_type='PS', section_index, section_value, and crossing must be provided"
                )
            validate_non_negative(section_index, "section_index", Integral)
            if section_index >= self.__system_dimension:
                raise ValueError("section_index must be in [0, system_dimension)")
            if isinstance(section_value, bool) or not isinstance(section_value, Real):
                raise TypeError("section_value must be a valid real number")
            if isinstance(crossing, bool) or not isinstance(crossing, Integral):
                raise TypeError("crossing must be an integer")
            if crossing not in (-1, 0, 1):
                raise ValueError("crossing must be -1, 0, or 1")
            map_code = POINCARE_SECTION
            default_observable = 1 if section_index == 0 else 0
        elif map_type == "SM":
            if sampling_time is None:
                raise ValueError("When map_type='SM', sampling_time must be provided")
            validate_positive(sampling_time, "sampling_time", Real)
            map_code = STROBOSCOPIC_MAP
            default_observable = 0
        elif map_type == "MM":
            if maxima_index is None:
                raise ValueError("When map_type='MM', maxima_index must be provided")
            validate_non_negative(maxima_index, "maxima_index", Integral)
            if maxima_index >= self.__system_dimension:
                raise ValueError("maxima_index must be in [0, system_dimension)")
            map_code = MAXIMA_MAP
            default_observable = maxima_index
        else:
            raise ValueError("map_type must be 'PS', 'SM', or 'MM'")

        if observable_index is None:
            observable_index = default_observable
        validate_non_negative(observable_index, "observable_index", Integral)
        if observable_index >= self.__system_dimension:
            raise ValueError(
                f"observable_index {observable_index} out of bounds for system dimension "
                f"{self.__system_dimension}"
            )

        if not isinstance(continuation, bool):
            raise TypeError("continuation must be a boolean")

        if not isinstance(return_last_state, bool):
            raise TypeError("return_last_state must be a boolean")

        # The entry at param_index is overwritten during the sweep, so explicit
        # parameters hold only the other ones and a placeholder is inserted.
        if parameters is not None:
            parameters = validate_parameters(
                parameters, self.__number_of_parameters - 1
            )
            if self.__number_of_parameters == 1:
                # validate_parameters returns a placeholder when none are expected.
                parameters = np.zeros(1, dtype=np.float64)
            else:
                parameters = np.insert(parameters, param_index, 0.0)
        elif self.__parameters is not None:
            parameters = self.__parameters
        elif self.__number_of_parameters == 1:
            parameters = np.zeros(1, dtype=np.float64)
        else:
            raise ValueError(
                f"bifurcation_diagram needs the {self.__number_of_parameters - 1} "
                "parameters other than the one at param_index. Pass them as "
                "parameters, or set all of them with set_parameters()."
            )

        results, last_state = continuous_bifurcation_diagram(
            u=u_arr,
            parameters=parameters,
            param_index=int(param_index),
            param_values=param_values,
            num_points=int(num_intersections),
            map_code=map_code,
            observable_index=int(observable_index),
            equations_of_motion=self.__equations_of_motion,
            transient_time=transient_time,
            time_step=self.__time_step,
            estimate_step=bool(self.integrator_info["estimate_initial_step"]),
            atol=self.__atol,
            rtol=self.__rtol,
            integrator=self.__integrator_func,
            continuation=continuation,
            section_index=0 if section_index is None else int(section_index),
            section_value=0.0 if section_value is None else np.float64(section_value),
            crossing=0 if crossing is None else int(crossing),
            sampling_time=1.0 if sampling_time is None else np.float64(sampling_time),
            maxima_index=0 if maxima_index is None else int(maxima_index),
        )
        _warn_if_not_finite(results)

        if return_last_state:
            return param_values, results, last_state
        return param_values, results

    def basin_of_attraction(
        self,
        u: numeric_like_t,
        num_intersections: int_t,
        parameters: numeric_like_t | None = None,
        transient_time: numeric_t | None = None,
        map_type: str = "SM",
        section_index: int_t | None = None,
        section_value: numeric_t | None = None,
        crossing: int_t | None = None,
        sampling_time: numeric_t | None = None,
        eps: numeric_t = 0.05,
        min_samples: int_t = 1,
    ) -> NDArray[np.int32]:
        """
        Compute the basin of attraction for a set of initial conditions.

        Parameters
        ----------
        u : numeric_like_t
            Ensemble of initial conditions for the dynamical system. It must define
            either a valid 2D array whose rows are initial conditions, or a single
            initial condition if single-trajectory analysis is intended.
        num_intersections : int_t
            Number of intersections or samples used to construct the reduced map.
        parameters : numeric_like_t | None, optional
            System parameters. If `None`, the parameters stored in the instance are used.
        transient_time : numeric_t | None, optional
            Initial integration time discarded before analyzing the trajectories.
        map_type : str, optional
            Type of reduced map to construct:
            - `"SM"` for stroboscopic map
            - `"PS"` for Poincaré section
        section_index : int_t | None, optional
            Index of the section coordinate when `map_type="PS"`.
        section_value : numeric_t | None, optional
            Value of the Poincaré section when `map_type="PS"`.
        crossing : int_t | None, optional
            Crossing orientation when `map_type="PS"`:
            - `-1` for downward crossings
            - `0` for all crossings
            - `1` for upward crossings
        sampling_time : numeric_t | None, optional
            Sampling time when `map_type="SM"`.
        eps : numeric_t, optional
            Maximum neighborhood radius used by DBSCAN.
        min_samples : int_t, optional
            Minimum number of points required to form a DBSCAN cluster.

        Returns
        -------
        NDArray[np.int32]
            Integer labels indicating which attractor each initial condition belongs to.
            The label `-1` indicates noise.

        Raises
        ------
        ValueError
            - If `u` does not match the system dimension.
            - If the number of parameters does not match the expected number.
            - If `num_intersections`, `eps`, or `min_samples` is negative.
            - If `map_type` is not `"SM"` or `"PS"`.
            - If `section_index` is outside the valid coordinate range.
            - If `crossing` is not one of `-1`, `0`, or `1`.
            - If `sampling_time` is not positive.
        TypeError
            - If `map_type` is not a string.
            - If `section_value`, `sampling_time`, or `transient_time` is not a valid real number.
            - If `num_intersections`, `section_index`, `crossing`, or `min_samples` is not an integer.

        Notes
        -----
        The basin of attraction is estimated by first constructing either a
        stroboscopic map or a Poincaré section, then clustering trajectory centroids
        with DBSCAN. Trajectories whose centroids belong to the same cluster are
        assigned to the same attractor basin.
        """
        u = validate_initial_conditions(u, self.__system_dimension)

        validate_non_negative(num_intersections, "num_intersections", Integral)

        if parameters is None and self.__parameters is not None:
            parameters = self.__parameters
        else:
            parameters = validate_parameters(parameters, self.__number_of_parameters)

        transient_time, _ = validate_times(transient_time, 1.0e300)

        if not isinstance(map_type, str):
            raise TypeError("map_type must be a string")
        if map_type not in ("SM", "PS"):
            raise ValueError("map_type must be either 'SM' or 'PS'")

        if section_index is not None:
            validate_non_negative(section_index, "section_index", Integral)
            if section_index >= self.__system_dimension:
                raise ValueError("section_index must be smaller than system_dimension")

        if section_value is not None:
            if isinstance(section_value, bool) or not isinstance(section_value, Real):
                raise TypeError("section_value must be a valid real number")

        if crossing is not None:
            if isinstance(crossing, bool) or not isinstance(crossing, Integral):
                raise TypeError("crossing must be an integer")
            if crossing not in (-1, 0, 1):
                raise ValueError(
                    "crossing must be -1 (downward), 0 (all crossings), or 1 (upward)"
                )

        if sampling_time is not None:
            validate_positive(sampling_time, "sampling_time", Real)

        validate_non_negative(eps, "eps", Real)
        validate_non_negative(min_samples, "min_samples", Integral)

        if map_type == "PS":
            if section_index is None or section_value is None or crossing is None:
                raise ValueError(
                    "section_index, section_value, and crossing must be provided when map_type='PS'"
                )
        else:
            if sampling_time is None:
                raise ValueError("sampling_time must be provided when map_type='SM'")

        time_step = self.__get_initial_time_step(u, parameters)

        return basin_of_attraction(
            u=u,
            parameters=parameters,
            num_intersections=int(num_intersections),
            equations_of_motion=self.__equations_of_motion,
            transient_time=transient_time,
            time_step=time_step,
            atol=self.__atol,
            rtol=self.__rtol,
            integrator=self.__integrator_func,
            select_map=map_type,
            section_index=None if section_index is None else int(section_index),
            section_value=None if section_value is None else np.float64(section_value),
            crossing=None if crossing is None else int(crossing),
            sampling_time=None if sampling_time is None else np.float64(sampling_time),
            eps=np.float64(eps),
            min_samples=int(min_samples),
        )

    def lyapunov(
        self,
        u: numeric_like_t,
        total_time: numeric_t,
        parameters: numeric_like_t | None = None,
        transient_time: numeric_t | None = None,
        num_exponents: int_t | None = None,
        return_history: bool = False,
        seed: int_t = 13121989,
        log_base: numeric_t = np.e,
        method: str = "QR",
        endpoint: bool | None = None,
        return_last_state: bool = False,
        qr_interval: int_t = 1,
        sample_times: Sequence[numeric_t] | NDArray[np.float64] | None = None,
        deviation_vectors: numeric_like_t | None = None,
    ) -> (
        np.float64
        | NDArray[np.float64]
        | tuple[np.float64 | NDArray[np.float64], NDArray[np.float64]]
    ):
        """
        Calculate the Lyapunov exponents of the dynamical system.

        The Lyapunov exponents measure the average exponential rates of divergence
        or convergence of nearby trajectories.

        Parameters
        ----------
        u : numeric_like_t
            Initial condition of the system. It must define a 1D state vector whose
            length matches the system dimension.
        total_time : numeric_t
            Final integration time, measured from the initial condition, so it
            includes `transient_time`.
        parameters : numeric_like_t | None, optional
            Parameters of the system. If `None`, the parameters stored in the
            instance are used.
        transient_time : numeric_t | None, optional
            Initial integration time discarded before computing the exponents.
        num_exponents : int_t | None, optional
            Number of Lyapunov exponents to compute. If `None`, the full spectrum
            is computed.
        return_history : bool, optional
            If `True`, return the time evolution of the exponents.
        seed : int_t, optional
            Seed used to initialize the deviation vectors.
            Every call with the same seed uses the same initial deviation
            vectors, so by default all the points of a grid of initial
            conditions do. This can create patterns that do not belong to the
            dynamics.
        log_base : numeric_t, optional
            Base of the logarithm used to rescale the exponents.
        method : str, optional
            QR decomposition method:
            - `"QR"`: custom modified Gram-Schmidt QR
            - `"QR_HH"`: `numpy.linalg.qr` based on Householder reflections
        endpoint : bool | None, optional
            Deprecated and ignored. The integration always ends at
            `total_time`.
        return_last_state : bool, optional
            If `True`, also return the state of the system at the time the
            integration stopped.
        qr_interval : int_t, optional
            Number of accepted integration steps between successive
            reorthonormalizations of the deviation vectors. A
            reorthonormalization is also performed at `total_time`. With
            `return_history=True`, one row is stored at each
            reorthonormalization. Values greater than 1 require a fixed-step
            integrator.

        sample_times : array-like | None, optional
            Times at which the history is stored, measured from the initial
            condition like `total_time`. Used only with `return_history=True`.
            They must lie in `(transient_time, total_time]`, and they are
            sorted with duplicates removed. With an adaptive integrator, the
            integration lands exactly on each time. With a fixed-step
            integrator, each time is rounded to the nearest time
            `transient_time + n * time_step`, with `n >= 1`, so that the step
            size stays constant. A time rounded beyond `total_time` becomes
            `total_time`, and duplicates created by the rounding are removed.
            If `None`, the history is stored at every
            reorthonormalization.
        deviation_vectors : numeric_like_t | None, optional
            Initial deviation vectors, one per row, with shape `(num_exponents,
            d)`, where `d` is the system dimension. They must be linearly
            independent. They are orthonormalized, and the direction of the
            first one does not change. If `num_exponents` is 1, a single vector
            can also be passed. If given, `seed` has no effect. If None, the
            vectors are random.

        Returns
        -------
        np.float64 | NDArray[np.float64]
            - If `return_history=True`, returns a 2D array of shape
              `(num_samples, num_exponents + 1)` whose first column contains
              the time and whose remaining columns contain the Lyapunov
              exponents at that time. Without `sample_times`, there is one row
              per reorthonormalization after the transient. With
              `sample_times`, there is one row per sample time, and the first
              column contains the times actually stored.
            - If `return_history=False` and `num_exponents == 1`, returns the
              largest Lyapunov exponent as a scalar.
            - If `return_history=False` and `num_exponents > 1`, returns a 1D
              array containing the final Lyapunov exponents.

            - If `return_last_state=True`, returns a tuple `(result, last_state)`,
              where `result` is as described above and `last_state` is the state
              of the system at the time the integration stopped.
        Raises
        ------
        ValueError
            - If `sample_times` contains values outside
              `(transient_time, total_time]`.
            - If the Jacobian is not available.
            - If `u` does not match the system dimension.
            - If the number of parameters does not match the expected number.
            - If `num_exponents` exceeds the system dimension.
            - If `method` is not `"QR"` or `"QR_HH"`.
            - If `log_base` is not positive or `log_base == 1`.
            - If `qr_interval` is not positive.
            - If `qr_interval > 1` and the integrator is adaptive.
            - If `deviation_vectors` has the wrong shape or infinite or NaN
              components, or if its vectors are linearly dependent.
        TypeError
            - If `sample_times` cannot be converted to a 1D array of real numbers.
            - If `method` is not a string.
            - If `total_time`, `transient_time`, or `log_base` is not a valid real number.
            - If `num_exponents`, `seed`, or `qr_interval` is not an integer.
            - If `deviation_vectors` is not numeric.

        Warns
        -----
        DeprecationWarning
            If `endpoint` is passed. It is ignored, and the integration
            always ends at `total_time`.
        RuntimeWarning
            If the result contains infinite or NaN values, which usually means
            that the solution diverged.
        UserWarning
            If `sample_times` is passed without `return_history=True`. It is
            ignored.

        Notes
        -----
        By default, the computation uses the custom QR routine based on modified
        Gram-Schmidt. If `method="QR_HH"`, `numpy.linalg.qr` is used instead.
        """
        if self.__jacobian is None:
            raise ValueError(
                "Jacobian function is required to compute Lyapunov exponents"
            )

        u = validate_initial_conditions(
            u, self.__system_dimension, allow_ensemble=False
        )

        if parameters is None and self.__parameters is not None:
            parameters = self.__parameters
        else:
            parameters = validate_parameters(parameters, self.__number_of_parameters)

        transient_time, total_time = validate_times(transient_time, total_time)

        sample_times_arr = None
        if sample_times is not None:
            if not return_history:
                warnings.warn(
                    "sample_times has no effect without return_history=True "
                    "and is ignored.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                sample_times_arr = self.__validate_sample_times(
                    sample_times, transient_time, total_time
                )

        time_step = self.__get_initial_time_step(u, parameters)

        if num_exponents is None:
            num_exponents = self.__system_dimension
        else:
            validate_positive(num_exponents, "num_exponents", Integral)
            if num_exponents > self.__system_dimension:
                raise ValueError("num_exponents must be <= system_dimension")

        if endpoint is not None:
            warnings.warn(
                "endpoint is deprecated and ignored, and passing it will stop "
                "working in a future version. The integration always ends at "
                "total_time.",
                DeprecationWarning,
                stacklevel=2,
            )

        if not isinstance(method, str):
            raise TypeError("method must be a string")

        method = method.upper()
        if method not in ["QR", "QR_HH"]:
            raise ValueError("method must be 'QR' or 'QR_HH'")

        validate_positive(log_base, "log_base", Real)
        if log_base == 1:
            raise ValueError("The logarithm function is not defined with base 1")

        validate_non_negative(seed, "seed", Integral)
        deviation_vectors = initial_deviation_vectors(
            deviation_vectors, num_exponents, self.__system_dimension
        )
        validate_positive(qr_interval, "qr_interval", Integral)
        if qr_interval > 1 and self.integrator_info["adaptive"]:
            raise ValueError(
                "qr_interval > 1 requires a fixed-step integrator. With an "
                "adaptive integrator, the step-size control loses accuracy on "
                "deviation vectors that are not reorthonormalized at every step."
            )

        if num_exponents == 1:
            result, last_state = maximum_lyapunov_exponent(
                u=u,
                parameters=parameters,
                total_time=total_time,
                equations_of_motion=self.__equations_of_motion,
                jacobian=self.__jacobian,
                transient_time=transient_time,
                time_step=time_step,
                atol=self.__atol,
                rtol=self.__rtol,
                integrator=self.__integrator_func,
                return_history=return_history,
                sample_times=sample_times_arr,
                seed=int(seed),
                deviation_vectors=deviation_vectors,
                qr_interval=int(qr_interval),
            )
        else:
            result, last_state = lyapunov_exponents(
                u=u,
                parameters=parameters,
                total_time=total_time,
                equations_of_motion=self.__equations_of_motion,
                jacobian=self.__jacobian,
                num_exponents=int(num_exponents),
                transient_time=transient_time,
                time_step=time_step,
                atol=self.__atol,
                rtol=self.__rtol,
                integrator=self.__integrator_func,
                return_history=return_history,
                sample_times=sample_times_arr,
                seed=int(seed),
                deviation_vectors=deviation_vectors,
                method=method,
                qr_interval=int(qr_interval),
            )

        if return_history:
            result[:, 1:] /= np.log(log_base)
            value = result
        elif num_exponents == 1:
            value = np.float64(result[0, 0] / np.log(log_base))
        else:
            value = result[0] / np.log(log_base)

        _warn_if_not_finite(value, last_state)

        if return_last_state:
            return value, last_state

        return value

    def CLV(
        self,
        u: numeric_like_t,
        total_time: numeric_t,
        parameters: numeric_like_t | None = None,
        num_clvs: int_t | None = None,
        transient_time: numeric_t | None = None,
        warmup_time: numeric_t = 0.0,
        tail_time: numeric_t = 0.0,
        qr_time_step: numeric_t | None = None,
        seed: int_t = 13121989,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Compute covariant Lyapunov vectors (CLVs) along a trajectory of this
        continuous-time dynamical system.

        The CLVs form a covariant time-dependent basis of the tangent space. The
        i-th CLV is associated with the i-th Lyapunov exponent and gives the local
        expanding or contracting direction.

        Parameters
        ----------
        u : numeric_like_t
            Initial condition. It must define a 1D state vector whose length matches
            the system dimension.
        total_time : numeric_t
            End time of the computation, measured from the initial condition.
            The CLVs are returned from `transient_time + warmup_time` to
            `total_time`.
        parameters : numeric_like_t | None, optional
            System parameters. If `None`, the parameters stored in the instance are used.
        num_clvs : int_t | None, optional
            Number of CLVs to compute. If `None`, the full set of
            `system_dimension` CLVs is computed.
        transient_time : numeric_t, optional
            Initial integration time discarded before starting the CLV computation.
        warmup_time : numeric_t, optional
            Forward warmup time used to drive the tangent basis toward the backward
            Lyapunov vectors. It follows the transient and is part of
            `total_time`, so the stored samples start after it.
        tail_time : numeric_t, optional
            Additional forward integration time after the main storage window, used
            to initialize the backward recursion.
        qr_time_step : numeric_t | None, optional
            Time between successive QR factorizations. If `None`, the initial
            integration step size is used.
        seed : int_t, optional
            Seed used to initialize the backward recursion.

        Returns
        -------
        tuple[NDArray[np.float64], NDArray[np.float64]]
            - `clvs`: array of shape `(N + 1, system_dimension, num_clvs)`
            - `traj`: array of shape `(N + 1, system_dimension + 1)` with time in
              the first column and state variables in the remaining columns

        Raises
        ------
        ValueError
            - If the Jacobian is not available.
            - If `u` does not match the system dimension.
            - If the number of parameters does not match the expected number.
            - If `total_time`, `transient_time`, `warmup_time`, or `tail_time` is negative.
            - If `transient_time + warmup_time` is not smaller than `total_time`.
            - If `num_clvs` is not in `[1, system_dimension]`.
            - If `qr_time_step` is not positive when provided.
        TypeError
            - If `seed` is not an integer.
            - If any time-like argument is not a valid real number.
        """
        if self.__jacobian is None:
            raise ValueError("Jacobian function is required to compute CLVs")

        u = validate_initial_conditions(
            u, self.__system_dimension, allow_ensemble=False
        )

        if parameters is None and self.__parameters is not None:
            parameters = self.__parameters
        else:
            parameters = validate_parameters(parameters, self.__number_of_parameters)

        transient_time, total_time = validate_times(transient_time, total_time, Real)
        validate_non_negative(warmup_time, "warmup_time", Real)
        validate_non_negative(tail_time, "tail_time", Real)
        validate_non_negative(seed, "seed", Integral)

        warmup_time = np.float64(warmup_time)
        tail_time = np.float64(tail_time)
        if transient_time + warmup_time >= total_time:
            raise ValueError(
                "transient_time + warmup_time must be less than total_time"
            )

        time_step = self.__get_initial_time_step(u, parameters)

        if num_clvs is None:
            num_clvs = self.__system_dimension
        else:
            validate_positive(num_clvs, "num_clvs", Integral)
            if num_clvs > self.__system_dimension:
                raise ValueError("num_clvs must be <= system_dimension")

        if qr_time_step is None:
            qr_time_step = time_step
        else:
            validate_positive(qr_time_step, "qr_time_step", Real)
            qr_time_step = np.float64(qr_time_step)

        return compute_clvs(
            u=u,
            parameters=parameters,
            total_time=total_time,
            equations_of_motion=self.__equations_of_motion,
            jacobian=self.__jacobian,
            num_clvs=int(num_clvs),
            transient_time=transient_time,
            warmup_time=warmup_time,
            tail_time=tail_time,
            time_step=time_step,
            qr_time_step=qr_time_step,
            atol=self.__atol,
            rtol=self.__rtol,
            integrator=self.__integrator_func,
            seed=int(seed),
        )

    def CLV_angles(
        self,
        u: numeric_like_t,
        total_time: numeric_t,
        parameters: numeric_like_t | None = None,
        subspaces: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] | None = None,
        pairs: tuple[tuple[int, int], ...] | None = None,
        transient_time: numeric_t | None = None,
        warmup_time: numeric_t = 0,
        tail_time: numeric_t = 0,
        qr_time_step: numeric_t | None = None,
        seed: int_t = 13121989,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Compute CLV-based angle diagnostics for this continuous-time dynamical system.

        This method computes CLVs along a trajectory and returns time series of
        angles between user-specified CLV subspaces and/or CLV direction pairs.

        Parameters
        ----------
        u : numeric_like_t
            Initial condition. It must define a 1D state vector whose length matches
            the system dimension.
        total_time : numeric_t
            End time of the computation, measured from the initial condition.
            The angles are returned from `transient_time + warmup_time` to
            `total_time`.
        parameters : numeric_like_t | None, optional
            System parameters. If `None`, the parameters stored in the instance are used.
        subspaces : tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] | None, optional
            Requested subspace-angle diagnostics. Each entry is a pair `(A, B)`, where
            `A` and `B` are tuples of CLV indices defining two subspaces.
        pairs : tuple[tuple[int, int], ...] | None, optional
            Requested pairwise CLV angles. Each entry `(i, j)` returns the angle
            between CLV `i` and CLV `j` at each sampled time.
        transient_time : numeric_t, optional
            Initial integration time discarded before starting the diagnostic.
        warmup_time : numeric_t, optional
            Forward QR warm-up duration passed to the CLV computation. It
            follows the transient and is part of `total_time`, so the stored
            samples start after it.
        tail_time : numeric_t, optional
            Backward-recursion convergence duration passed to the CLV computation.
        qr_time_step : numeric_t | None, optional
            Time spacing between successive QR re-orthonormalizations and CLV samples.
            If `None`, the initial integration step size is used.
        seed : int_t, optional
            Seed forwarded to the CLV computation.

        Returns
        -------
        tuple[NDArray[np.float64], NDArray[np.float64]]
            - `angles`: array of shape `(N + 1, M)` containing the requested angle time series
            - `traj`: sampled trajectory array with time in the first column

        Raises
        ------
        ValueError
            - If the Jacobian is not available.
            - If `total_time` is negative.
            - If `transient_time` is negative or not smaller than `total_time`.
            - If `warmup_time` or `tail_time` is negative.
            - If `transient_time + warmup_time` is not smaller than `total_time`.
            - If both `subspaces` and `pairs` are missing or empty.
            - If any CLV subspace or pair specification is invalid.
            - If `qr_time_step` is not positive when provided.
        TypeError
            - If `u` cannot be interpreted as a valid initial condition.
            - If `parameters` cannot be interpreted as valid system parameters.
            - If `seed` is not an integer.
        """
        if self.__jacobian is None:
            raise ValueError("Jacobian function is required to compute CLV angles")

        u = validate_initial_conditions(
            u, self.__system_dimension, allow_ensemble=False
        )

        if parameters is None and self.__parameters is not None:
            parameters = self.__parameters
        else:
            parameters = validate_parameters(parameters, self.__number_of_parameters)

        transient_time, total_time = validate_times(transient_time, total_time, Real)
        transient_time = np.float64(transient_time)

        validate_non_negative(warmup_time, "warmup_time", Real)
        validate_non_negative(tail_time, "tail_time", Real)
        validate_non_negative(seed, "seed", Integral)

        warmup_time = np.float64(warmup_time)
        tail_time = np.float64(tail_time)
        if transient_time + warmup_time >= total_time:
            raise ValueError(
                "transient_time + warmup_time must be less than total_time"
            )

        time_step = self.__get_initial_time_step(u, parameters)

        if qr_time_step is None:
            qr_time_step = time_step
        else:
            validate_positive(qr_time_step, "qr_time_step", Real)
            qr_time_step = np.float64(qr_time_step)

        pairs = validate_clv_pairs(pairs, self.__system_dimension)
        subspaces = validate_clv_subspaces(subspaces, self.__system_dimension)

        return clv_angles(
            u=u,
            parameters=parameters,
            total_time=total_time,
            equations_of_motion=self.__equations_of_motion,
            jacobian=self.__jacobian,
            transient_time=transient_time,
            warmup_time=warmup_time,
            tail_time=tail_time,
            time_step=time_step,
            qr_time_step=qr_time_step,
            atol=self.__atol,
            rtol=self.__rtol,
            integrator=self.__integrator_func,
            seed=int(seed),
            subspaces=subspaces,
            pairs=pairs,
        )

    def SALI(
        self,
        u: numeric_like_t,
        total_time: numeric_t,
        parameters: numeric_like_t | None = None,
        transient_time: numeric_t | None = None,
        return_history: bool = False,
        seed: int_t = 13121989,
        threshold: numeric_t = 1e-16,
        endpoint: bool | None = None,
        return_last_state: bool = False,
        sample_times: Sequence[numeric_t] | NDArray[np.float64] | None = None,
        deviation_vectors: numeric_like_t | None = None,
    ) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Calculate the Smaller Alignment Index (SALI) for a continuous-time dynamical system.

        Parameters
        ----------
        u : numeric_like_t
            Initial condition of the system. It must define a 1D state vector whose
            length matches the system dimension.
        total_time : numeric_t
            Final integration time, measured from the initial condition, so it
            includes `transient_time`.
        parameters : numeric_like_t | None, optional
            Parameters of the system. If `None`, the parameters stored in the
            instance are used.
        transient_time : numeric_t | None, optional
            Initial integration time discarded before computing SALI.
        return_history : bool, optional
            If `True`, return the time evolution of SALI.
        seed : int_t, optional
            Seed used to initialize the deviation vectors.
            Every call with the same seed uses the same initial deviation
            vectors, so by default all the points of a grid of initial
            conditions do. This can create patterns that do not belong to the
            dynamics.
        threshold : numeric_t, optional
            Early stopping threshold. If SALI becomes smaller than `threshold`,
            the computation is terminated.
        endpoint : bool | None, optional
            Deprecated and ignored. The integration always ends at
            `total_time`.
        return_last_state : bool, optional
            If `True`, also return the state of the system at the time the
            integration stopped.

        sample_times : array-like | None, optional
            Times at which the history is stored, measured from the initial
            condition like `total_time`. Used only with `return_history=True`.
            They must lie in `(transient_time, total_time]`, and they are
            sorted with duplicates removed. With an adaptive integrator, the
            integration lands exactly on each time. With a fixed-step
            integrator, each time is rounded to the nearest time
            `transient_time + n * time_step`, with `n >= 1`, so that the step
            size stays constant. A time rounded beyond `total_time` becomes
            `total_time`, and duplicates created by the rounding are removed.
            If `None`, the history is stored at every
            accepted integration step.
        deviation_vectors : numeric_like_t | None, optional
            Initial deviation vectors, one per row, with shape `(2, d)`, where
            `d` is the system dimension. They must be linearly independent.
            They are normalized, but not orthogonalized. If given, `seed` has
            no effect. If None, the vectors are random.

        Returns
        -------
        NDArray[np.float64]
            - If `return_history=False`, returns an array containing the final time
              and the final SALI value.
            - If `return_history=True`, returns a 2D array of shape
              `(num_samples, 2)` whose columns contain the time and SALI at
              that time. Without `sample_times`, there is one row per accepted
              integration step after the transient. With `sample_times`, there
              is one row per sample time, and the first column contains the
              times actually stored. If SALI falls below `threshold`, the
              integration stops, and the history contains only the rows stored
              until then.

            - If `return_last_state=True`, returns a tuple `(result, last_state)`,
              where `result` is as described above and `last_state` is the state
              of the system at the time the integration stopped.
        Raises
        ------
        ValueError
            - If `sample_times` contains values outside
              `(transient_time, total_time]`.
            - If the Jacobian is not available.
            - If `u` does not match the system dimension.
            - If the number of parameters does not match the expected number.
            - If `total_time`, `transient_time`, or `threshold` is negative.
            - If `deviation_vectors` has the wrong shape or infinite or NaN
              components, or if its vectors are linearly dependent.
        TypeError
            - If `sample_times` cannot be converted to a 1D array of real numbers.
            - If `total_time`, `transient_time`, or `threshold` is not a valid real number.
            - If `seed` is not an integer.
            - If `deviation_vectors` is not numeric.

        Warns
        -----
        DeprecationWarning
            If `endpoint` is passed. It is ignored, and the integration
            always ends at `total_time`.
        RuntimeWarning
            If the result contains infinite or NaN values, which usually means
            that the solution diverged.
        UserWarning
            If `sample_times` is passed without `return_history=True`. It is
            ignored.

        Examples
        --------
        >>> from pynamicalsys import ContinuousDynamicalSystem as cds
        >>> ds = cds(model="lorenz system")
        >>> u0 = [0.1, 0.1, 0.1]
        >>> parameters = [16.0, 45.92, 4.0]
        >>> ds.SALI(u0, 1000.0, parameters=parameters, transient_time=500.0)

        >>> sali_hist = ds.SALI(
        ...     u0,
        ...     1000.0,
        ...     parameters=parameters,
        ...     transient_time=500.0,
        ...     return_history=True,
        ... )
        """
        if self.__jacobian is None:
            raise ValueError("Jacobian function is required to compute SALI")

        u = validate_initial_conditions(
            u, self.__system_dimension, allow_ensemble=False
        )

        if parameters is None and self.__parameters is not None:
            parameters = self.__parameters
        else:
            parameters = validate_parameters(parameters, self.__number_of_parameters)

        transient_time, total_time = validate_times(transient_time, total_time)

        sample_times_arr = None
        if sample_times is not None:
            if not return_history:
                warnings.warn(
                    "sample_times has no effect without return_history=True "
                    "and is ignored.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                sample_times_arr = self.__validate_sample_times(
                    sample_times, transient_time, total_time
                )

        validate_non_negative(threshold, "threshold", Real)
        validate_non_negative(seed, "seed", Integral)
        deviation_vectors = initial_deviation_vectors(
            deviation_vectors, 2, self.__system_dimension
        )

        threshold = np.float64(threshold)

        time_step = self.__get_initial_time_step(u, parameters)

        if endpoint is not None:
            warnings.warn(
                "endpoint is deprecated and ignored, and passing it will stop "
                "working in a future version. The integration always ends at "
                "total_time.",
                DeprecationWarning,
                stacklevel=2,
            )

        result, last_state = sali(
            u=u,
            parameters=parameters,
            total_time=total_time,
            equations_of_motion=self.__equations_of_motion,
            jacobian=self.__jacobian,
            transient_time=transient_time,
            time_step=time_step,
            atol=self.__atol,
            rtol=self.__rtol,
            integrator=self.__integrator_func,
            return_history=return_history,
            sample_times=sample_times_arr,
            seed=int(seed),
            deviation_vectors=deviation_vectors,
            threshold=threshold,
        )

        if not return_history:
            result = result[0]

        _warn_if_not_finite(result, last_state)

        if return_last_state:
            return result, last_state

        return result

    def LDI(
        self,
        u: numeric_like_t,
        total_time: numeric_t,
        k: int_t,
        parameters: numeric_like_t | None = None,
        transient_time: numeric_t | None = None,
        return_history: bool = False,
        seed: int_t = 13121989,
        threshold: numeric_t = 1e-16,
        endpoint: bool | None = None,
        return_last_state: bool = False,
        sample_times: Sequence[numeric_t] | NDArray[np.float64] | None = None,
        deviation_vectors: numeric_like_t | None = None,
    ) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Calculate the Linear Dependence Index (LDI_k) for a continuous-time dynamical system.

        Parameters
        ----------
        u : numeric_like_t
            Initial condition of the system. It must define a 1D state vector whose
            length matches the system dimension.
        total_time : numeric_t
            Final integration time, measured from the initial condition, so it
            includes `transient_time`.
        k : int_t
            Number of deviation vectors used in the computation.
        parameters : numeric_like_t | None, optional
            Parameters of the system. If `None`, the parameters stored in the
            instance are used.
        transient_time : numeric_t | None, optional
            Initial integration time discarded before computing LDI.
        return_history : bool, optional
            If `True`, return the time evolution of LDI.
        seed : int_t, optional
            Seed used to initialize the deviation vectors.
            Every call with the same seed uses the same initial deviation
            vectors, so by default all the points of a grid of initial
            conditions do. This can create patterns that do not belong to the
            dynamics.
        threshold : numeric_t, optional
            Early stopping threshold. If LDI becomes smaller than `threshold`,
            the computation is terminated.
        endpoint : bool | None, optional
            Deprecated and ignored. The integration always ends at
            `total_time`.
        return_last_state : bool, optional
            If `True`, also return the state of the system at the time the
            integration stopped.

        sample_times : array-like | None, optional
            Times at which the history is stored, measured from the initial
            condition like `total_time`. Used only with `return_history=True`.
            They must lie in `(transient_time, total_time]`, and they are
            sorted with duplicates removed. With an adaptive integrator, the
            integration lands exactly on each time. With a fixed-step
            integrator, each time is rounded to the nearest time
            `transient_time + n * time_step`, with `n >= 1`, so that the step
            size stays constant. A time rounded beyond `total_time` becomes
            `total_time`, and duplicates created by the rounding are removed.
            If `None`, the history is stored at every
            accepted integration step.
        deviation_vectors : numeric_like_t | None, optional
            Initial deviation vectors, one per row, with shape `(k, d)`, where
            `d` is the system dimension. They must be linearly independent.
            They are normalized, but not orthogonalized. If given, `seed` has
            no effect. If None, the vectors are random.

        Returns
        -------
        NDArray[np.float64]
            - If `return_history=False`, returns an array containing the final time
              and the final LDI value.
            - If `return_history=True`, returns a 2D array of shape
              `(num_samples, 2)` whose columns contain the time and LDI at
              that time. Without `sample_times`, there is one row per accepted
              integration step after the transient. With `sample_times`, there
              is one row per sample time, and the first column contains the
              times actually stored. If LDI falls below `threshold`, the
              integration stops, and the history contains only the rows stored
              until then.

            - If `return_last_state=True`, returns a tuple `(result, last_state)`,
              where `result` is as described above and `last_state` is the state
              of the system at the time the integration stopped.
        Raises
        ------
        ValueError
            - If `sample_times` contains values outside
              `(transient_time, total_time]`.
            - If the Jacobian is not available.
            - If `u` does not match the system dimension.
            - If the number of parameters does not match the expected number.
            - If `total_time`, `transient_time`, or `threshold` is negative.
            - If `k < 2`.
            - If `k > system_dimension`.
            - If `deviation_vectors` has the wrong shape or infinite or NaN
              components, or if its vectors are linearly dependent.
        TypeError
            - If `sample_times` cannot be converted to a 1D array of real numbers.
            - If `total_time`, `transient_time`, or `threshold` is not a valid real number.
            - If `k` or `seed` is not an integer.
            - If `deviation_vectors` is not numeric.

        Warns
        -----
        DeprecationWarning
            If `endpoint` is passed. It is ignored, and the integration
            always ends at `total_time`.
        RuntimeWarning
            If the result contains infinite or NaN values, which usually means
            that the solution diverged.
        UserWarning
            If `sample_times` is passed without `return_history=True`. It is
            ignored.
        """
        if self.__jacobian is None:
            raise ValueError("Jacobian function is required to compute LDI")

        u = validate_initial_conditions(
            u, self.__system_dimension, allow_ensemble=False
        )

        if parameters is None and self.__parameters is not None:
            parameters = self.__parameters
        else:
            parameters = validate_parameters(parameters, self.__number_of_parameters)

        transient_time, total_time = validate_times(transient_time, total_time)

        sample_times_arr = None
        if sample_times is not None:
            if not return_history:
                warnings.warn(
                    "sample_times has no effect without return_history=True "
                    "and is ignored.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                sample_times_arr = self.__validate_sample_times(
                    sample_times, transient_time, total_time
                )

        validate_positive(k, "k", Integral)
        if k < 2:
            raise ValueError("k must be >= 2")
        if k > self.__system_dimension:
            raise ValueError("k must be <= system_dimension")

        validate_non_negative(threshold, "threshold", Real)
        validate_non_negative(seed, "seed", Integral)
        deviation_vectors = initial_deviation_vectors(
            deviation_vectors, k, self.__system_dimension
        )

        threshold = np.float64(threshold)

        time_step = self.__get_initial_time_step(u, parameters)

        if endpoint is not None:
            warnings.warn(
                "endpoint is deprecated and ignored, and passing it will stop "
                "working in a future version. The integration always ends at "
                "total_time.",
                DeprecationWarning,
                stacklevel=2,
            )

        result, last_state = ldi_k(
            u=u,
            parameters=parameters,
            total_time=total_time,
            equations_of_motion=self.__equations_of_motion,
            jacobian=self.__jacobian,
            number_deviation_vectors=int(k),
            transient_time=transient_time,
            time_step=time_step,
            atol=self.__atol,
            rtol=self.__rtol,
            integrator=self.__integrator_func,
            return_history=return_history,
            sample_times=sample_times_arr,
            seed=int(seed),
            deviation_vectors=deviation_vectors,
            threshold=threshold,
        )

        if not return_history:
            result = result[0]

        _warn_if_not_finite(result, last_state)

        if return_last_state:
            return result, last_state

        return result

    def GALI(
        self,
        u: numeric_like_t,
        total_time: numeric_t,
        k: int_t,
        parameters: numeric_like_t | None = None,
        transient_time: numeric_t | None = None,
        return_history: bool = False,
        method: str = "QR",
        seed: int_t = 13121989,
        threshold: numeric_t = 1e-16,
        endpoint: bool | None = None,
        return_last_state: bool = False,
        sample_times: Sequence[numeric_t] | NDArray[np.float64] | None = None,
        deviation_vectors: numeric_like_t | None = None,
    ) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Calculate the Generalized Alignment Index (GALI_k) for a continuous-time
        dynamical system.

        Parameters
        ----------
        u : numeric_like_t
            Initial condition of the system. It must define a 1D state vector whose
            length matches the system dimension.
        total_time : numeric_t
            Final integration time, measured from the initial condition, so it
            includes `transient_time`.
        k : int_t
            Number of deviation vectors used in the computation.
        parameters : numeric_like_t | None, optional
            Parameters of the system. If `None`, the parameters stored in the
            instance are used.
        transient_time : numeric_t | None, optional
            Initial integration time discarded before computing GALI.
        return_history : bool, optional
            If `True`, return the time evolution of GALI.
        method : str, optional
            Method used to compute GALI. Supported options are:
            - `"DET"`   : determinant of the Gram matrix
            - `"QR"`    : custom QR routine
            - `"QR_HH"` : `numpy.linalg.qr`
        seed : int_t, optional
            Seed used to initialize the deviation vectors.
            Every call with the same seed uses the same initial deviation
            vectors, so by default all the points of a grid of initial
            conditions do. This can create patterns that do not belong to the
            dynamics.
        threshold : numeric_t, optional
            Early stopping threshold. If GALI becomes smaller than `threshold`,
            the computation is terminated.
        endpoint : bool | None, optional
            Deprecated and ignored. The integration always ends at
            `total_time`.
        return_last_state : bool, optional
            If `True`, also return the state of the system at the time the
            integration stopped.

        sample_times : array-like | None, optional
            Times at which the history is stored, measured from the initial
            condition like `total_time`. Used only with `return_history=True`.
            They must lie in `(transient_time, total_time]`, and they are
            sorted with duplicates removed. With an adaptive integrator, the
            integration lands exactly on each time. With a fixed-step
            integrator, each time is rounded to the nearest time
            `transient_time + n * time_step`, with `n >= 1`, so that the step
            size stays constant. A time rounded beyond `total_time` becomes
            `total_time`, and duplicates created by the rounding are removed.
            If `None`, the history is stored at every
            accepted integration step.
        deviation_vectors : numeric_like_t | None, optional
            Initial deviation vectors, one per row, with shape `(k, d)`, where
            `d` is the system dimension. They must be linearly independent.
            They are normalized, but not orthogonalized. If given, `seed` has
            no effect. If None, the vectors are random.

        Returns
        -------
        NDArray[np.float64]
            - If `return_history=False`, returns an array containing the final time
              and the final GALI value.
            - If `return_history=True`, returns a 2D array of shape
              `(num_samples, 2)` whose columns contain the time and GALI at
              that time. Without `sample_times`, there is one row per accepted
              integration step after the transient. With `sample_times`, there
              is one row per sample time, and the first column contains the
              times actually stored. If GALI falls below `threshold`, the
              integration stops, and the history contains only the rows stored
              until then.

            - If `return_last_state=True`, returns a tuple `(result, last_state)`,
              where `result` is as described above and `last_state` is the state
              of the system at the time the integration stopped.
        Raises
        ------
        ValueError
            - If `sample_times` contains values outside
              `(transient_time, total_time]`.
            - If the Jacobian is not available.
            - If `u` does not match the system dimension.
            - If the number of parameters does not match the expected number.
            - If `total_time`, `transient_time`, or `threshold` is negative.
            - If `k < 2`.
            - If `k > system_dimension`.
            - If `method` is not one of `"DET"`, `"QR"`, or `"QR_HH"`.
            - If `deviation_vectors` has the wrong shape or infinite or NaN
              components, or if its vectors are linearly dependent.
        TypeError
            - If `sample_times` cannot be converted to a 1D array of real numbers.
            - If `total_time`, `transient_time`, or `threshold` is not a valid real number.
            - If `k` or `seed` is not an integer.
            - If `method` is not a string.
            - If `deviation_vectors` is not numeric.

        Warns
        -----
        DeprecationWarning
            If `endpoint` is passed. It is ignored, and the integration
            always ends at `total_time`.
        RuntimeWarning
            If the result contains infinite or NaN values, which usually means
            that the solution diverged.
        UserWarning
            If `sample_times` is passed without `return_history=True`. It is
            ignored.
        """
        if self.__jacobian is None:
            raise ValueError("Jacobian function is required to compute GALI")

        u = validate_initial_conditions(
            u, self.__system_dimension, allow_ensemble=False
        )

        if parameters is None and self.__parameters is not None:
            parameters = self.__parameters
        else:
            parameters = validate_parameters(parameters, self.__number_of_parameters)

        transient_time, total_time = validate_times(transient_time, total_time)

        sample_times_arr = None
        if sample_times is not None:
            if not return_history:
                warnings.warn(
                    "sample_times has no effect without return_history=True "
                    "and is ignored.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                sample_times_arr = self.__validate_sample_times(
                    sample_times, transient_time, total_time
                )

        validate_positive(k, "k", Integral)
        if k < 2:
            raise ValueError("k must be >= 2")
        if k > self.__system_dimension:
            raise ValueError("k must be <= system_dimension")

        validate_non_negative(threshold, "threshold", Real)
        validate_non_negative(seed, "seed", Integral)
        deviation_vectors = initial_deviation_vectors(
            deviation_vectors, k, self.__system_dimension
        )

        if not isinstance(method, str):
            raise TypeError("method must be a string")

        method = method.upper()
        if method not in ("DET", "QR", "QR_HH"):
            raise ValueError("method must be 'DET', 'QR', or 'QR_HH'")

        threshold = np.float64(threshold)

        time_step = self.__get_initial_time_step(u, parameters)

        if endpoint is not None:
            warnings.warn(
                "endpoint is deprecated and ignored, and passing it will stop "
                "working in a future version. The integration always ends at "
                "total_time.",
                DeprecationWarning,
                stacklevel=2,
            )

        result, last_state = gali_k(
            u=u,
            parameters=parameters,
            total_time=total_time,
            equations_of_motion=self.__equations_of_motion,
            jacobian=self.__jacobian,
            number_deviation_vectors=int(k),
            transient_time=transient_time,
            time_step=time_step,
            atol=self.__atol,
            rtol=self.__rtol,
            integrator=self.__integrator_func,
            return_history=return_history,
            sample_times=sample_times_arr,
            method=method,
            seed=int(seed),
            deviation_vectors=deviation_vectors,
            threshold=threshold,
        )

        if not return_history:
            result = result[0]

        _warn_if_not_finite(result, last_state)

        if return_last_state:
            return result, last_state

        return result

    def FLI(
        self,
        u: numeric_like_t,
        total_time: numeric_t,
        parameters: numeric_like_t | None = None,
        transient_time: numeric_t | None = None,
        return_history: bool = False,
        sample_times: Sequence[numeric_t] | NDArray[np.float64] | None = None,
        norm: str = "euclidean",
        deviation_vector: numeric_like_t | None = None,
        log_base: numeric_t = np.e,
        seed: int_t = 13121989,
        return_last_state: bool = False,
    ) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Calculate the Fast Lyapunov Indicator (FLI) for a continuous-time dynamical system.

        The FLI is the logarithm of the growth of one deviation vector,
        `log(||v(t)|| / ||v(0)||)`. It grows linearly with time for chaotic
        trajectories and logarithmically for quasiperiodic ones.

        Parameters
        ----------
        u : numeric_like_t
            Initial condition of the system. It must define a 1D state vector whose
            length matches the system dimension.
        total_time : numeric_t
            Final integration time, measured from the initial condition, so it
            includes `transient_time`.
        parameters : numeric_like_t | None, optional
            Parameters of the system. If `None`, the parameters stored in the
            instance are used.
        transient_time : numeric_t | None, optional
            Initial integration time discarded before evolving the deviation
            vector.
        return_history : bool, optional
            If `True`, return the time evolution of the FLI.
        sample_times : array-like | None, optional
            Times at which the history is stored, measured from the initial
            condition like `total_time`. Used only with `return_history=True`.
            They must lie in `(transient_time, total_time]`, and they are
            sorted with duplicates removed. With an adaptive integrator, the
            integration lands exactly on each time. With a fixed-step
            integrator, each time is rounded to the nearest time
            `transient_time + n * time_step`, with `n >= 1`, so that the step
            size stays constant. A time rounded beyond `total_time` becomes
            `total_time`, and duplicates created by the rounding are removed.
            If `None`, the history is stored at every accepted integration step.
        norm : {"euclidean", "manhattan", "supremum"}, optional
            Norm of the deviation vector. `"supremum"` is the largest absolute
            component of the vector, not the largest value over time. Default
            is `"euclidean"`.
        deviation_vector : numeric_like_t | None, optional
            Initial deviation vector, with the length of the state vector. It
            must not be zero, and only its direction matters. If `None`, a
            random direction is drawn with `seed`.
        log_base : numeric_t, optional
            Base of the logarithm. Default is `np.e`.
        seed : int_t, optional
            Seed used to draw the deviation vector. It has no effect if
            `deviation_vector` is given.
        return_last_state : bool, optional
            If `True`, also return the state of the system at `total_time`.

        Returns
        -------
        NDArray[np.float64]
            - If `return_history=False`, returns an array containing the final time
              and the final FLI value.
            - If `return_history=True`, returns a 2D array of shape
              `(num_samples, 2)` whose columns contain the time and the FLI at
              that time. Without `sample_times`, there is one row per accepted
              integration step after the transient. With `sample_times`, there
              is one row per sample time, and the first column contains the
              times actually stored.
            - If `return_last_state=True`, returns a tuple `(result, last_state)`,
              where `result` is as described above.

        Raises
        ------
        ValueError
            - If the Jacobian is not available.
            - If `u` does not match the system dimension.
            - If the number of parameters does not match the expected number.
            - If `total_time` or `transient_time` is negative.
            - If `sample_times` contains values outside
              `(transient_time, total_time]`.
            - If `norm` is not one of the available norms.
            - If `deviation_vector` has the wrong shape, is zero, or has
              infinite or NaN components.
            - If `log_base` is not positive or is 1.
            - If `seed` is negative.
        TypeError
            - If `total_time`, `transient_time`, or `log_base` is not a valid real
              number.
            - If `sample_times` cannot be converted to a 1D array of real numbers.
            - If `norm` is not a string.
            - If `deviation_vector` is not numeric.
            - If `seed` is not an integer.

        Warns
        -----
        RuntimeWarning
            If the result contains infinite or NaN values, which usually means
            that the solution diverged.
        UserWarning
            If `sample_times` is passed without `return_history=True`. It is
            ignored.

        Notes
        -----
        - The FLI depends on the direction of the initial deviation vector.
          With the default `seed`, every initial condition uses the same one.
          On a grid of initial conditions, a single vector can create patterns
          that do not belong to the dynamics. The largest FLI over the vectors
          of an orthonormal basis reduces this dependence (Lega, Guzzo, and
          Froeschlé, 2016).
        - On a stable periodic orbit of a dissipative system, the deviation
          vector stays bounded, and so does the FLI. Near a stable fixed point
          it decreases linearly with time.
        - The FLI is also defined with the supremum over time, which reduces its
          oscillations. Apply `np.maximum.accumulate` to the FLI column of the
          full history to obtain it.

        References
        ----------
        [1] C. Froeschlé, E. Lega, and R. Gonczi, "Fast Lyapunov indicators.
            Application to asteroidal motion", Celest. Mech. Dyn. Astron. 67,
            41-62 (1997).
        [2] C. Froeschlé and E. Lega, "On the structure of symplectic mappings.
            The fast Lyapunov indicator: a very sensitive tool", Celest. Mech.
            Dyn. Astron. 78, 167-195 (2000).
        [3] E. Lega, M. Guzzo, and C. Froeschlé, "Theory and applications of the
            fast Lyapunov indicator (FLI) method", Lect. Notes Phys. 915, 35-54
            (2016).

        Examples
        --------
        >>> from pynamicalsys import ContinuousDynamicalSystem as cds
        >>> ds = cds(model="lorenz system")
        >>> u0 = [0.1, 0.1, 0.1]
        >>> parameters = [10.0, 28.0, 8.0 / 3.0]
        >>> time, fli = ds.FLI(u0, 200.0, parameters=parameters, transient_time=100.0)
        """
        if self.__jacobian is None:
            raise ValueError("Jacobian function is required to compute FLI")

        u = validate_initial_conditions(
            u, self.__system_dimension, allow_ensemble=False
        )

        if parameters is None and self.__parameters is not None:
            parameters = self.__parameters
        else:
            parameters = validate_parameters(parameters, self.__number_of_parameters)

        transient_time, total_time = validate_times(transient_time, total_time)

        sample_times_arr = None
        if sample_times is not None:
            if not return_history:
                warnings.warn(
                    "sample_times has no effect without return_history=True "
                    "and is ignored.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                sample_times_arr = self.__validate_sample_times(
                    sample_times, transient_time, total_time
                )

        norm_id = validate_norm(norm)
        v = initial_deviation_vector(deviation_vector, seed, self.__system_dimension)

        validate_positive(log_base, "log_base", Real)
        if log_base == 1:
            raise ValueError("The logarithm function is not defined with base 1.")

        time_step = self.__get_initial_time_step(u, parameters)

        result, last_state = fli(
            u=u,
            parameters=parameters,
            total_time=total_time,
            equations_of_motion=self.__equations_of_motion,
            jacobian=self.__jacobian,
            v=v,
            norm_id=norm_id,
            transient_time=transient_time,
            time_step=time_step,
            atol=self.__atol,
            rtol=self.__rtol,
            integrator=self.__integrator_func,
            return_history=return_history,
            sample_times=sample_times_arr,
            log_base=np.float64(log_base),
        )

        if not return_history:
            result = result[0]

        _warn_if_not_finite(result, last_state)

        if return_last_state:
            return result, last_state

        return result

    def MEGNO(
        self,
        u: numeric_like_t,
        total_time: numeric_t,
        parameters: numeric_like_t | None = None,
        transient_time: numeric_t | None = None,
        return_history: bool = False,
        sample_times: Sequence[numeric_t] | NDArray[np.float64] | None = None,
        norm: str = "euclidean",
        deviation_vector: numeric_like_t | None = None,
        seed: int_t = 13121989,
        return_last_state: bool = False,
    ) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Calculate the Mean Exponential Growth factor of Nearby Orbits (MEGNO)
        for a continuous-time dynamical system.

        MEGNO is an average of the growth rate of one deviation vector that
        gives more weight to later times. Its time average tends to 2 for
        quasiperiodic trajectories and grows linearly with time for chaotic
        ones.

        Parameters
        ----------
        u : numeric_like_t
            Initial condition of the system. It must define a 1D state vector whose
            length matches the system dimension.
        total_time : numeric_t
            Final integration time, measured from the initial condition, so it
            includes `transient_time`.
        parameters : numeric_like_t | None, optional
            Parameters of the system. If `None`, the parameters stored in the
            instance are used.
        transient_time : numeric_t | None, optional
            Initial integration time discarded before evolving the deviation
            vector.
        return_history : bool, optional
            If `True`, return the time evolution of MEGNO.
        sample_times : array-like | None, optional
            Times at which the history is stored, measured from the initial
            condition like `total_time`. Used only with `return_history=True`.
            They must lie in `(transient_time, total_time]`, and they are
            sorted with duplicates removed. With an adaptive integrator, the
            integration lands exactly on each time. With a fixed-step
            integrator, each time is rounded to the nearest time
            `transient_time + n * time_step`, with `n >= 1`, so that the step
            size stays constant. A time rounded beyond `total_time` becomes
            `total_time`, and duplicates created by the rounding are removed.
            If `None`, the history is stored at every accepted integration step.
        norm : {"euclidean", "manhattan", "supremum"}, optional
            Norm of the deviation vector. `"supremum"` is the largest absolute
            component of the vector, not the largest value over time. Default
            is `"euclidean"`.
        deviation_vector : numeric_like_t | None, optional
            Initial deviation vector, with the length of the state vector. It
            must not be zero, and only its direction matters. If `None`, a
            random direction is drawn with `seed`.
        seed : int_t, optional
            Seed used to draw the deviation vector. It has no effect if
            `deviation_vector` is given.
        return_last_state : bool, optional
            If `True`, also return the state of the system at `total_time`.

        Returns
        -------
        NDArray[np.float64]
            - If `return_history=False`, returns the array `[time, Y, mean_Y]` with
              the final time, MEGNO, and its time average.
            - If `return_history=True`, returns a 2D array of shape
              `(num_samples, 3)` whose columns are the time, `Y`, and
              `mean_Y`. Without `sample_times`, there is one row per accepted
              integration step after the transient. With `sample_times`, there
              is one row per sample time, and the first column contains the
              times actually stored.
            - If `return_last_state=True`, returns a tuple `(result, last_state)`,
              where `result` is as described above.

        Raises
        ------
        ValueError
            - If the Jacobian is not available.
            - If `u` does not match the system dimension.
            - If the number of parameters does not match the expected number.
            - If `total_time` or `transient_time` is negative.
            - If `sample_times` contains values outside
              `(transient_time, total_time]`.
            - If `norm` is not one of the available norms.
            - If `deviation_vector` has the wrong shape, is zero, or has
              infinite or NaN components.
            - If `seed` is negative.
        TypeError
            - If `total_time` or `transient_time` is not a valid real number.
            - If `sample_times` cannot be converted to a 1D array of real numbers.
            - If `norm` is not a string.
            - If `deviation_vector` is not numeric.
            - If `seed` is not an integer.

        Warns
        -----
        RuntimeWarning
            If the result contains infinite or NaN values, which usually means
            that the solution diverged.
        UserWarning
            If `sample_times` is passed without `return_history=True`. It is
            ignored.

        Notes
        -----
        - With `v` the deviation vector and the time counted from the end of
          the transient,

              Y(t) = (2 / t) * int_0^t s * d(log ||v(s)||),
              mean_Y(t) = (1 / t) * int_0^t Y(s) ds.

          Both integrals use the trapezoidal rule on the integration steps.
        - For quasiperiodic trajectories, `Y` oscillates around 2 and `mean_Y`
          tends to 2. For chaotic trajectories with largest Lyapunov exponent
          `l`, `Y` grows as `l * t` and `mean_Y` as `l * t / 2`.
        - On a stable periodic orbit of a dissipative system, the deviation
          vector tends to a periodic function of time, and `mean_Y` tends to 0.
          Near a stable fixed point both values decrease linearly.

        References
        ----------
        [1] P. M. Cincotta and C. Simó, "Simple tools to study global dynamics
            in non-axisymmetric galactic potentials - I", Astron. Astrophys.
            Suppl. Ser. 147, 205-228 (2000).
        [2] P. M. Cincotta, C. M. Giordano, and C. Simó, "Phase space structure
            of multi-dimensional systems by means of the mean exponential
            growth factor of nearby orbits", Physica D 182, 151-178 (2003).

        Examples
        --------
        >>> from pynamicalsys import ContinuousDynamicalSystem as cds
        >>> ds = cds(model="lorenz system")
        >>> u0 = [0.1, 0.1, 0.1]
        >>> parameters = [10.0, 28.0, 8.0 / 3.0]
        >>> time, megno, mean_megno = ds.MEGNO(
        ...     u0, 200.0, parameters=parameters, transient_time=100.0
        ... )
        """
        if self.__jacobian is None:
            raise ValueError("Jacobian function is required to compute MEGNO")

        u = validate_initial_conditions(
            u, self.__system_dimension, allow_ensemble=False
        )

        if parameters is None and self.__parameters is not None:
            parameters = self.__parameters
        else:
            parameters = validate_parameters(parameters, self.__number_of_parameters)

        transient_time, total_time = validate_times(transient_time, total_time)

        sample_times_arr = None
        if sample_times is not None:
            if not return_history:
                warnings.warn(
                    "sample_times has no effect without return_history=True "
                    "and is ignored.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                sample_times_arr = self.__validate_sample_times(
                    sample_times, transient_time, total_time
                )

        norm_id = validate_norm(norm)
        v = initial_deviation_vector(deviation_vector, seed, self.__system_dimension)

        time_step = self.__get_initial_time_step(u, parameters)

        result, last_state = megno(
            u=u,
            parameters=parameters,
            total_time=total_time,
            equations_of_motion=self.__equations_of_motion,
            jacobian=self.__jacobian,
            v=v,
            norm_id=norm_id,
            transient_time=transient_time,
            time_step=time_step,
            atol=self.__atol,
            rtol=self.__rtol,
            integrator=self.__integrator_func,
            return_history=return_history,
            sample_times=sample_times_arr,
        )

        if not return_history:
            result = result[0]

        _warn_if_not_finite(result, last_state)

        if return_last_state:
            return result, last_state

        return result

    def recurrence_time_entropy(
        self,
        u: numeric_like_t,
        num_intersections: int_t,
        parameters: numeric_like_t | None = None,
        transient_time: numeric_t | None = None,
        map_type: str = "SM",
        section_index: int_t | None = None,
        section_value: numeric_t | None = None,
        crossing: int_t | None = None,
        sampling_time: numeric_t | None = None,
        maxima_index: int_t | None = None,
        **kwargs: Any,
    ) -> (
        float
        | tuple[float, NDArray[np.float64]]
        | tuple[float, NDArray[np.uint8]]
        | tuple[float, NDArray[np.float64], NDArray[np.uint8]]
        | tuple[float, NDArray[np.float64], NDArray[np.float64]]
        | tuple[float, NDArray[np.uint8], NDArray[np.float64]]
        | tuple[float, NDArray[np.float64], NDArray[np.uint8], NDArray[np.float64]]
    ):
        """
        Compute the recurrence time entropy (RTE) for a continuous-time dynamical system.

        Parameters
        ----------
        u : numeric_like_t
            Initial condition. It must define a 1D state vector whose length matches
            the system dimension.
        num_intersections : int_t
            Number of reduced-map points used in the recurrence analysis.
        parameters : numeric_like_t | None, optional
            Parameters of the system. If `None`, the parameters stored in the
            instance are used.
        transient_time : numeric_t | None, optional
            Initial integration time discarded before generating the reduced map.
        map_type : str, optional
            Reduced map used to generate the data:
            - `"PS"` for Poincaré section
            - `"SM"` for stroboscopic map
            - `"MM"` for maxima map
        section_index : int_t | None, optional
            Coordinate index defining the Poincaré section when `map_type="PS"`.
        section_value : numeric_t | None, optional
            Section value for the Poincaré section when `map_type="PS"`.
        crossing : int_t | None, optional
            Crossing orientation for the Poincaré section when `map_type="PS"`.
        sampling_time : numeric_t | None, optional
            Sampling interval for the stroboscopic map when `map_type="SM"`.
        maxima_index : int_t | None, optional
            Index of the state variable whose maxima are used when `map_type="MM"`.
        **kwargs : Any
            Additional keyword arguments passed to `RTEConfig`, including:
            - `metric`
            - `std_metric`
            - `threshold`
            - `threshold_mode`
            - `threshold_std`
            - `lmin`
            - `return_final_state`
            - `return_recmat`
            - `return_p`

        Returns
        -------
        float or tuple
            The RTE value, optionally followed by:
            - the final reduced-map point
            - the recurrence matrix
            - the white-vertical-line distribution

        Raises
        ------
        ValueError
            - If the initial condition does not match the system dimension.
            - If the number of parameters does not match the expected number.
            - If `num_intersections` is negative.
            - If `map_type` is not one of `"PS"`, `"SM"`, or `"MM"`.
            - If required arguments for the selected map type are missing.
            - If `section_index` or `maxima_index` is outside the valid coordinate range.
            - If `crossing` is not one of `-1`, `0`, or `1`.
            - If `sampling_time` is not positive.
        TypeError
            - If `map_type` is not a string.
            - If `section_value`, `sampling_time`, or `transient_time` is not a valid real number.
            - If `section_index`, `crossing`, `maxima_index`, or `num_intersections` is not an integer.
        """
        u = validate_initial_conditions(
            u, self.__system_dimension, allow_ensemble=False
        )

        if parameters is None and self.__parameters is not None:
            parameters = self.__parameters
        else:
            parameters = validate_parameters(parameters, self.__number_of_parameters)

        validate_non_negative(num_intersections, "num_intersections", Integral)
        transient_time, _ = validate_times(transient_time, np.float64(1.0e300))

        if not isinstance(map_type, str):
            raise TypeError("map_type must be a string")

        map_type = map_type.upper()

        if map_type == "PS":
            if section_index is None or section_value is None or crossing is None:
                raise ValueError(
                    "When map_type='PS', section_index, section_value, and crossing must be provided"
                )

            validate_non_negative(section_index, "section_index", Integral)
            if section_index >= self.__system_dimension:
                raise ValueError("section_index must be in [0, system_dimension)")

            if isinstance(section_value, bool) or not isinstance(section_value, Real):
                raise TypeError("section_value must be a valid real number")

            if isinstance(crossing, bool) or not isinstance(crossing, Integral):
                raise TypeError("crossing must be an integer")
            if crossing not in (-1, 0, 1):
                raise ValueError("crossing must be -1, 0, or 1")

        elif map_type == "SM":
            if sampling_time is None:
                raise ValueError("When map_type='SM', sampling_time must be provided")
            validate_positive(sampling_time, "sampling_time", Real)

        elif map_type == "MM":
            if maxima_index is None:
                raise ValueError("When map_type='MM', maxima_index must be provided")
            validate_non_negative(maxima_index, "maxima_index", Integral)
            if maxima_index >= self.__system_dimension:
                raise ValueError("maxima_index must be in [0, system_dimension)")

        else:
            raise ValueError("map_type must be 'PS', 'SM', or 'MM'")

        time_step = self.__get_initial_time_step(u, parameters)

        return recurrence_time_entropy_core(
            u=u,
            parameters=parameters,
            num_points=int(num_intersections),
            transient_time=transient_time,
            equations_of_motion=self.__equations_of_motion,
            time_step=time_step,
            atol=self.__atol,
            rtol=self.__rtol,
            integrator=self.__integrator_func,
            map_type=map_type,
            section_index=None if section_index is None else int(section_index),
            section_value=None if section_value is None else np.float64(section_value),
            crossing=None if crossing is None else int(crossing),
            sampling_time=None if sampling_time is None else np.float64(sampling_time),
            maxima_index=None if maxima_index is None else int(maxima_index),
            **kwargs,
        )

    def hurst_exponent(
        self,
        u: numeric_like_t,
        num_intersections: int_t,
        parameters: numeric_like_t | None = None,
        transient_time: numeric_t | None = None,
        wmin: int_t = 2,
        map_type: str = "SM",
        section_index: int_t | None = None,
        section_value: numeric_t | None = None,
        crossing: int_t | None = None,
        sampling_time: numeric_t | None = None,
        maxima_index: int_t | None = None,
    ) -> NDArray[np.float64]:
        """
        Estimate the Hurst exponent from a reduced map generated by the continuous-time system.

        Parameters
        ----------
        u : numeric_like_t
            Initial condition. It must define a 1D state vector whose length matches
            the system dimension.
        num_intersections : int_t
            Number of reduced-map points used in the Hurst analysis.
        parameters : numeric_like_t | None, optional
            Parameters of the system. If `None`, the parameters stored in the
            instance are used.
        transient_time : numeric_t | None, optional
            Initial integration time discarded before generating the reduced map.
        wmin : int_t, optional
            Minimum window size used in the rescaled-range calculation.
        map_type : str, optional
            Reduced map used to generate the data:
            - `"PS"` for Poincaré section
            - `"SM"` for stroboscopic map
            - `"MM"` for maxima map
        section_index : int_t | None, optional
            Coordinate index defining the Poincaré section when `map_type="PS"`.
        section_value : numeric_t | None, optional
            Section value for the Poincaré section when `map_type="PS"`.
        crossing : int_t | None, optional
            Crossing orientation for the Poincaré section when `map_type="PS"`.
        sampling_time : numeric_t | None, optional
            Sampling interval for the stroboscopic map when `map_type="SM"`.
        maxima_index : int_t | None, optional
            Index of the state variable whose maxima are used when `map_type="MM"`.

        Returns
        -------
        NDArray[np.float64]
            Estimated Hurst exponent values for the reduced-map coordinates.

        Raises
        ------
        ValueError
            - If the initial condition does not match the system dimension.
            - If the number of parameters does not match the expected number.
            - If `num_intersections` is negative.
            - If `map_type` is not one of `"PS"`, `"SM"`, or `"MM"`.
            - If required arguments for the selected map type are missing.
            - If `section_index` or `maxima_index` is outside the valid coordinate range.
            - If `crossing` is not one of `-1`, `0`, or `1`.
            - If `sampling_time` is not positive.
            - If `wmin < 2` or `wmin >= num_intersections // 2`.
        TypeError
            - If `map_type` is not a string.
            - If `section_value`, `sampling_time`, or `transient_time` is not a valid real number.
            - If `section_index`, `crossing`, `maxima_index`, `wmin`, or `num_intersections`
              is not an integer.
        """
        u = validate_initial_conditions(
            u, self.__system_dimension, allow_ensemble=False
        )

        if parameters is None and self.__parameters is not None:
            parameters = self.__parameters
        else:
            parameters = validate_parameters(parameters, self.__number_of_parameters)

        validate_non_negative(num_intersections, "num_intersections", Integral)
        validate_positive(wmin, "wmin", Integral)
        transient_time, _ = validate_times(transient_time, np.float64(1.0e300))

        if not isinstance(map_type, str):
            raise TypeError("map_type must be a string")

        map_type = map_type.upper()

        if map_type == "PS":
            if section_index is None or section_value is None or crossing is None:
                raise ValueError(
                    "When map_type='PS', section_index, section_value, and crossing must be provided"
                )

            validate_non_negative(section_index, "section_index", Integral)
            if section_index >= self.__system_dimension:
                raise ValueError("section_index must be in [0, system_dimension)")

            if isinstance(section_value, bool) or not isinstance(section_value, Real):
                raise TypeError("section_value must be a valid real number")

            if isinstance(crossing, bool) or not isinstance(crossing, Integral):
                raise TypeError("crossing must be an integer")
            if crossing not in (-1, 0, 1):
                raise ValueError("crossing must be -1, 0, or 1")

        elif map_type == "SM":
            if sampling_time is None:
                raise ValueError("When map_type='SM', sampling_time must be provided")
            validate_positive(sampling_time, "sampling_time", Real)

        elif map_type == "MM":
            if maxima_index is None:
                raise ValueError("When map_type='MM', maxima_index must be provided")
            validate_non_negative(maxima_index, "maxima_index", Integral)
            if maxima_index >= self.__system_dimension:
                raise ValueError("maxima_index must be in [0, system_dimension)")

        else:
            raise ValueError("map_type must be 'PS', 'SM', or 'MM'")

        if wmin < 2 or wmin >= num_intersections // 2:
            raise ValueError(
                f"`wmin` must be an integer >= 2 and < num_intersections // 2. Got {wmin}."
            )

        time_step = self.__get_initial_time_step(u, parameters)

        return hurst_exponent_wrapped(
            u=u,
            parameters=parameters,
            num_points=int(num_intersections),
            equations_of_motion=self.__equations_of_motion,
            time_step=time_step,
            atol=self.__atol,
            rtol=self.__rtol,
            integrator=self.__integrator_func,
            map_type=map_type,
            section_index=None if section_index is None else int(section_index),
            section_value=None if section_value is None else np.float64(section_value),
            crossing=None if crossing is None else int(crossing),
            sampling_time=None if sampling_time is None else np.float64(sampling_time),
            maxima_index=None if maxima_index is None else int(maxima_index),
            wmin=int(wmin),
            transient_time=transient_time,
        )
