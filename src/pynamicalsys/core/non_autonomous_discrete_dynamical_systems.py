# non_autonomous_discrete_dynamical_systems.py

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

from numbers import Integral
from typing import Any, Callable, Optional, Sequence, Tuple

import numpy as np
from numba import njit
from numba.core.registry import CPUDispatcher
from numpy.typing import NDArray

from pynamicalsys.common.differentiation import finite_difference_jacobian
from pynamicalsys.common.types import int_t, numeric_like_t
from pynamicalsys.common.validators import (
    validate_initial_conditions,
    validate_non_negative,
)
from pynamicalsys.core.discrete_dynamical_systems import DiscreteDynamicalSystem


def _extended_maps(
    mapping: Callable, jacobian: Optional[Callable], dimension: int
) -> Tuple[Callable, Callable]:
    """
    Build the autonomous map on the extended state `v = (u, n)`.

    The map is `G(v, parameters) = (F(n, u, parameters), n + 1)`. Its Jacobian
    is `[[J(n, u, parameters), 0], [0, 0]]`: the zero time block removes the
    time component of every deviation vector, so the tangent dynamics are the
    ones of `F` alone.
    """

    @njit
    def extended_mapping(
        v: NDArray[np.float64], parameters: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        n = int(np.rint(v[dimension]))
        v_next = np.empty(dimension + 1, dtype=np.float64)
        v_next[:dimension] = mapping(n, v[:dimension], parameters)
        v_next[dimension] = n + 1.0
        return v_next

    if jacobian is None:

        @njit
        def extended_jacobian(
            v: NDArray[np.float64], parameters: NDArray[np.float64], *args: Any
        ) -> NDArray[np.float64]:
            J = finite_difference_jacobian(v, parameters, extended_mapping)
            J[dimension, :] = 0.0
            J[:, dimension] = 0.0
            return J

    else:

        @njit
        def extended_jacobian(
            v: NDArray[np.float64], parameters: NDArray[np.float64], *args: Any
        ) -> NDArray[np.float64]:
            n = int(np.rint(v[dimension]))
            J = np.zeros((dimension + 1, dimension + 1), dtype=np.float64)
            J[:dimension, :dimension] = jacobian(n, v[:dimension], parameters)
            return J

    return extended_mapping, extended_jacobian


def _not_available(name: str, reason: str) -> Callable:
    """Return a method that raises NotImplementedError."""

    def method(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(
            f"{name} is not available for non-autonomous maps: {reason}"
        )

    method.__name__ = name
    method.__doc__ = f"Not available for non-autonomous maps: {reason}"
    return method


_NO_FIXED_POINTS = "the map changes at every iteration, so it has no fixed orbits"
_NOT_YET = "it is not supported yet"


class NonAutonomousDiscreteDynamicalSystem(DiscreteDynamicalSystem):
    """
    Discrete-time dynamical system whose map depends on the iteration number.

    This class represents maps of the form

        u_{n+1} = F(n, u_n; parameters),

    where `n` is the iteration number. Kicked, forced, or modulated maps are
    examples. It inherits from `DiscreteDynamicalSystem`, and its methods take
    the same arguments.

    Parameters
    ----------
    mapping : callable
        Mapping with signature `F(n, u, parameters) -> NDArray[np.float64]`,
        where `n` is an integer. It is compiled with Numba if it is not
        compiled already.
    system_dimension : int
        Dimension of the state space. Must be positive.
    jacobian : callable or None, optional
        Jacobian of the mapping with respect to `u`, with signature
        `J(n, u, parameters) -> NDArray[np.float64]` of shape
        `(system_dimension, system_dimension)`. If None, it is computed by
        finite differences.
    parameters : array_like or None, optional
        Parameter vector of the system.
    number_of_parameters : int or None, optional
        Number of parameters, used only when `parameters` is not given.
    initial_time : int, optional
        Iteration number `n` of the initial condition. Default is 0.

    Notes
    -----
    - Every orbit starts at iteration `initial_time`. Use
      :py:meth:`set_initial_time` to start at another iteration.
    - :py:meth:`step` applies the map at iteration `initial_time`.
    - Methods that rely on fixed or periodic orbits, on invariant manifolds,
      or on a frequency map raise `NotImplementedError`, as do the built-in
      model methods `available_models` and `info`.

    Examples
    --------
    A logistic map whose parameter is modulated with period 10:

    >>> import numpy as np
    >>> from numba import njit
    >>> from pynamicalsys import NonAutonomousDiscreteDynamicalSystem
    >>> @njit
    ... def mapping(n, u, parameters):
    ...     r, eps = parameters
    ...     r_n = r * (1 + eps * np.cos(2 * np.pi * n / 10))
    ...     return np.array([r_n * u[0] * (1 - u[0])])
    >>> system = NonAutonomousDiscreteDynamicalSystem(
    ...     mapping, system_dimension=1, parameters=[3.6, 0.05]
    ... )
    >>> system.trajectory(0.2, 1000).shape
    (1000,)
    """

    def __init__(
        self,
        mapping: Callable,
        system_dimension: int_t,
        jacobian: Optional[Callable] = None,
        parameters: Optional[Sequence] = None,
        number_of_parameters: Optional[int_t] = None,
        initial_time: int_t = 0,
    ) -> None:
        if not callable(mapping):
            raise TypeError("Custom mapping must be callable")
        if jacobian is not None and not callable(jacobian):
            raise TypeError("Custom Jacobian must be callable or None")
        if isinstance(system_dimension, bool) or not isinstance(
            system_dimension, Integral
        ):
            raise TypeError("system_dimension must be an integer")
        if system_dimension <= 0:
            raise ValueError("system_dimension must be positive")

        if not isinstance(mapping, CPUDispatcher):
            mapping = njit(mapping)
        if jacobian is not None and not isinstance(jacobian, CPUDispatcher):
            jacobian = njit(jacobian)

        self.__dimension = int(system_dimension)
        self.__initial_time = 0
        self.set_initial_time(initial_time)

        extended_mapping, extended_jacobian = _extended_maps(
            mapping, jacobian, self.__dimension
        )
        super().__init__(
            mapping=extended_mapping,
            jacobian=extended_jacobian,
            system_dimension=self.__dimension + 1,
            parameters=parameters,
            number_of_parameters=number_of_parameters,
        )

    def set_initial_time(self, initial_time: int_t) -> None:
        """
        Set the iteration number of the initial condition.

        Parameters
        ----------
        initial_time : int
            Iteration number `n` at which every orbit starts.

        Raises
        ------
        TypeError
            If `initial_time` is not an integer.
        """
        if isinstance(initial_time, bool) or not isinstance(initial_time, Integral):
            raise TypeError("initial_time must be an integer")
        self.__initial_time = int(initial_time)

    def get_initial_time(self) -> int:
        """Return the iteration number of the initial condition."""
        return self.__initial_time

    def __extend(self, u: numeric_like_t) -> NDArray[np.float64]:
        """Append the initial time to one initial condition or an ensemble."""
        u = validate_initial_conditions(u, self.__dimension, allow_ensemble=True)
        time = np.full(u.shape[:-1] + (1,), self.__initial_time, dtype=np.float64)
        return np.concatenate((u, time), axis=-1)

    def step(
        self,
        u: numeric_like_t,
        parameters: numeric_like_t | None = None,
    ) -> NDArray[np.float64]:
        """
        Apply the map once, at iteration `initial_time`.

        Takes the same arguments as
        :py:meth:`DiscreteDynamicalSystem.step`, and returns an array with
        the same shape as `u`.
        """
        return super().step(self.__extend(u), parameters)[..., :-1]

    def trajectory(
        self,
        u: numeric_like_t,
        total_time: int_t,
        parameters: numeric_like_t | None = None,
        transient_time: int_t | None = None,
        sample_times: NDArray[np.integer] | Sequence[int_t] | None = None,
        concatenate: bool | None = None,
    ) -> NDArray[np.float64]:
        """
        Generate a trajectory from a single initial condition or an ensemble.

        Takes the same arguments and returns the same shapes as
        :py:meth:`DiscreteDynamicalSystem.trajectory`. The initial condition
        is at iteration `initial_time`, and `total_time`, `transient_time`
        and `sample_times` count iterations from it.
        """
        u_extended = self.__extend(u)
        trajectory = super().trajectory(
            u_extended,
            total_time,
            parameters=parameters,
            transient_time=transient_time,
            sample_times=sample_times,
            concatenate=concatenate,
        )[..., :-1]

        # The base class drops the last axis of one-dimensional maps, except
        # for ensembles concatenated into one array.
        concatenated = u_extended.ndim == 2 and trajectory.ndim == 2
        if self.__dimension == 1 and not concatenated:
            return trajectory[..., 0]
        return trajectory

    def bifurcation_diagram(
        self,
        u: numeric_like_t,
        param_index: int,
        param_range: NDArray[np.float64] | tuple[float, float, int],
        total_time: int_t,
        parameters: numeric_like_t | None = None,
        transient_time: int_t = 0,
        continuation: bool = False,
        return_last_state: bool = False,
        observable_index: int_t = 0,
    ) -> (
        tuple[NDArray[np.float64], NDArray[np.float64]]
        | tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
    ):
        """
        Compute a bifurcation diagram by varying one system parameter.

        Takes the same arguments and returns the same values as
        :py:meth:`DiscreteDynamicalSystem.bifurcation_diagram`. Every
        parameter value starts at iteration `initial_time`. With
        `continuation=True`, each value continues from the last state of the
        previous one, and so does its iteration number.
        """
        validate_non_negative(observable_index, "observable_index", Integral)
        if observable_index >= self.__dimension:
            raise ValueError(
                f"observable_index {observable_index} out of bounds for system "
                f"dimension {self.__dimension}"
            )

        u_extended = self.__extend(u)
        if u_extended.ndim != 1:
            raise ValueError(
                "Ensemble of initial conditions not allowed in this context"
            )

        result = super().bifurcation_diagram(
            u_extended,
            param_index,
            param_range,
            total_time,
            parameters=parameters,
            transient_time=transient_time,
            continuation=continuation,
            return_last_state=return_last_state,
            observable_index=observable_index,
        )
        if return_last_state:
            param_values, results, last_state = result
            return param_values, results, last_state[:-1]
        return result

    @classmethod
    def available_models(cls) -> None:
        """Not available: non-autonomous maps have no built-in models."""
        raise NotImplementedError(
            "available_models is not available for non-autonomous maps: "
            "there are no built-in models"
        )

    @property
    def info(self) -> None:
        """Not available: non-autonomous maps have no built-in models."""
        raise NotImplementedError(
            "info is not available for non-autonomous maps: "
            "there are no built-in models"
        )

    set_frequency_map = _not_available(
        "set_frequency_map", "the rotation number needs an autonomous map"
    )
    rotation_number = _not_available(
        "rotation_number", "the rotation number needs an autonomous map"
    )
    classify_orbit = _not_available(
        "classify_orbit", "the rotation number needs an autonomous map"
    )
    dig = _not_available("dig", "weighted Birkhoff averages need an autonomous map")
    period = _not_available("period", _NO_FIXED_POINTS)
    is_periodic = _not_available("is_periodic", _NO_FIXED_POINTS)
    find_periodic_orbit = _not_available("find_periodic_orbit", _NO_FIXED_POINTS)
    eigenvalues_and_eigenvectors = _not_available(
        "eigenvalues_and_eigenvectors", _NO_FIXED_POINTS
    )
    classify_stability = _not_available("classify_stability", _NO_FIXED_POINTS)
    manifold = _not_available("manifold", _NO_FIXED_POINTS)

    # Tangent-space methods (next stage).
    lyapunov = _not_available("lyapunov", _NOT_YET)
    finite_time_lyapunov = _not_available("finite_time_lyapunov", _NOT_YET)
    CLV = _not_available("CLV", _NOT_YET)
    CLV_angles = _not_available("CLV_angles", _NOT_YET)
    SALI = _not_available("SALI", _NOT_YET)
    LDI = _not_available("LDI", _NOT_YET)
    GALI = _not_available("GALI", _NOT_YET)

    # Orbit statistics (stage after).
    build_pseudo_orbit = _not_available("build_pseudo_orbit", _NOT_YET)
    escape_analysis = _not_available("escape_analysis", _NOT_YET)
    survival_probability = _not_available("survival_probability", _NOT_YET)
    diffusion_coefficient = _not_available("diffusion_coefficient", _NOT_YET)
    average_in_time = _not_available("average_in_time", _NOT_YET)
    cumulative_average = _not_available("cumulative_average", _NOT_YET)
    root_mean_squared = _not_available("root_mean_squared", _NOT_YET)
    mean_squared_displacement = _not_available("mean_squared_displacement", _NOT_YET)
    ensemble_time_average = _not_available("ensemble_time_average", _NOT_YET)
    recurrence_times = _not_available("recurrence_times", _NOT_YET)
    recurrence_matrix = _not_available("recurrence_matrix", _NOT_YET)
    recurrence_time_entropy = _not_available("recurrence_time_entropy", _NOT_YET)
    finite_time_recurrence_time_entropy = _not_available(
        "finite_time_recurrence_time_entropy", _NOT_YET
    )
    hurst_exponent = _not_available("hurst_exponent", _NOT_YET)
    finite_time_hurst_exponent = _not_available("finite_time_hurst_exponent", _NOT_YET)
