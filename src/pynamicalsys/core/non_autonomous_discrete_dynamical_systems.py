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
from pynamicalsys.common.types import int_t, numeric_like_t, numeric_t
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
    is `[[J(n, u, parameters), 0], [0, 0]]`, so a deviation vector never has a
    time component and the tangent dynamics are the ones of `F` alone.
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
    - Times that count iterations, such as `total_time`, `transient_time`,
      `sample_times`, and escape times, count them from the initial condition,
      not from `n = 0`.
    - Methods that rely on fixed or periodic orbits, on invariant sets, or on
      a frequency map raise `NotImplementedError`, as do the built-in model
      methods `available_models` and `info`.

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
        # The time is not one of the coordinates of the system.
        self._physical_dimension = self.__dimension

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

    @staticmethod
    def __strip_last_state(result: Any, return_last_state: bool) -> Any:
        """Drop the time from the last state of `(result, last_state)`."""
        if return_last_state:
            value, last_state = result
            return value, last_state[:-1]
        return result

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
        concatenate: bool = False,
    ) -> NDArray[np.float64]:
        """
        Generate a trajectory from a single initial condition or an ensemble.

        Takes the same arguments and returns the same shapes as
        :py:meth:`DiscreteDynamicalSystem.trajectory`, except that
        `concatenate` is False by default: an ensemble is returned with shape
        `(num_initial_conditions, sample_size, system_dimension)`. The initial
        condition is at iteration `initial_time`, and `total_time`,
        `transient_time` and `sample_times` count iterations from it.
        """
        if not isinstance(concatenate, bool):
            raise TypeError("concatenate must be a boolean")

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

    def lyapunov(
        self,
        u: numeric_like_t,
        total_time: int_t,
        parameters: numeric_like_t | None = None,
        method: str = "QR",
        return_history: bool = False,
        sample_times: NDArray[np.integer] | Sequence[int_t] | None = None,
        transient_time: int_t | None = None,
        num_exponents: int_t | None = None,
        log_base: numeric_t = np.e,
        return_last_state: bool = False,
        seed: int_t = 13121989,
        deviation_vectors: numeric_like_t | None = None,
    ) -> (
        float
        | NDArray[np.float64]
        | tuple[float, NDArray[np.float64]]
        | tuple[NDArray[np.float64], NDArray[np.float64]]
    ):
        """
        Compute the Lyapunov exponents.

        Takes the same arguments and returns the same values as
        :py:meth:`DiscreteDynamicalSystem.lyapunov`. The orbit starts at
        iteration `initial_time`, and the exponents are averages over the
        iterations that follow, so they depend on both `initial_time` and
        `total_time`.
        """
        result = super().lyapunov(
            self.__extend(u),
            total_time,
            parameters=parameters,
            method=method,
            return_history=return_history,
            sample_times=sample_times,
            transient_time=transient_time,
            num_exponents=num_exponents,
            log_base=log_base,
            return_last_state=return_last_state,
            seed=seed,
            deviation_vectors=deviation_vectors,
        )
        return self.__strip_last_state(result, return_last_state)

    def finite_time_lyapunov(
        self,
        u: numeric_like_t,
        total_time: int_t,
        finite_time: int_t,
        parameters: numeric_like_t | None = None,
        num_exponents: int_t | None = None,
        method: str = "QR",
        transient_time: int_t | None = None,
        log_base: numeric_t = np.e,
        return_points: bool = False,
        seed: int_t = 13121989,
        deviation_vectors: numeric_like_t | None = None,
    ) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Compute finite-time Lyapunov exponents along a trajectory.

        Takes the same arguments and returns the same values as
        :py:meth:`DiscreteDynamicalSystem.finite_time_lyapunov`. The first
        window starts at iteration `initial_time + transient_time`, and each
        window starts where the previous one ends.
        """
        result = super().finite_time_lyapunov(
            self.__extend(u),
            total_time,
            finite_time,
            parameters=parameters,
            num_exponents=num_exponents,
            method=method,
            transient_time=transient_time,
            log_base=log_base,
            return_points=return_points,
            seed=seed,
            deviation_vectors=deviation_vectors,
        )
        if return_points:
            exponents, points = result
            return exponents, points[:, :-1]
        return result

    def CLV(
        self,
        u: numeric_like_t,
        total_time: int_t,
        parameters: numeric_like_t | None = None,
        num_clvs: int_t | None = None,
        transient_time: int_t = 0,
        warmup_time: int_t = 0,
        tail_time: int_t = 0,
        seed: int_t = 13121989,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Compute covariant Lyapunov vectors (CLVs) along a trajectory.

        Takes the same arguments and returns the same values as
        :py:meth:`DiscreteDynamicalSystem.CLV`. The orbit starts at iteration
        `initial_time`, and the iteration number advances during
        `transient_time`, `warmup_time` and `tail_time` too.
        """
        clvs, trajectory = super().CLV(
            self.__extend(u),
            total_time,
            parameters=parameters,
            num_clvs=num_clvs,
            transient_time=transient_time,
            warmup_time=warmup_time,
            tail_time=tail_time,
            seed=seed,
        )
        return clvs[:, :-1], trajectory[:, :-1]

    def CLV_angles(
        self,
        u: numeric_like_t,
        total_time: int_t,
        parameters: numeric_like_t | None = None,
        subspaces: Sequence[Tuple[Sequence[int], Sequence[int]]] | None = None,
        pairs: Sequence[Tuple[int, int]] | None = None,
        window_time: int_t | None = None,
        transient_time: int_t = 0,
        warmup_time: int_t = 0,
        tail_time: int_t = 0,
        seed: int_t = 13121989,
        use_abs: bool = True,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Compute angles between covariant Lyapunov vectors (CLVs).

        Takes the same arguments and returns the same values as
        :py:meth:`DiscreteDynamicalSystem.CLV_angles`. The iteration number
        advances as in :py:meth:`CLV`.
        """
        angles, states = super().CLV_angles(
            self.__extend(u),
            total_time,
            parameters=parameters,
            subspaces=subspaces,
            pairs=pairs,
            window_time=window_time,
            transient_time=transient_time,
            warmup_time=warmup_time,
            tail_time=tail_time,
            seed=seed,
            use_abs=use_abs,
        )
        return angles, states[:, :-1]

    def SALI(
        self,
        u: numeric_like_t,
        total_time: int_t,
        parameters: numeric_like_t | None = None,
        return_history: bool = False,
        sample_times: Sequence[int_t] | NDArray[np.integer] | None = None,
        threshold: numeric_t = 1e-16,
        transient_time: int_t | None = None,
        seed: int_t = 13121989,
        return_last_state: bool = False,
        deviation_vectors: numeric_like_t | None = None,
    ) -> (
        float
        | NDArray[np.float64]
        | tuple[float, NDArray[np.float64]]
        | tuple[NDArray[np.float64], NDArray[np.float64]]
    ):
        """
        Compute the Smallest Alignment Index (SALI).

        Takes the same arguments and returns the same values as
        :py:meth:`DiscreteDynamicalSystem.SALI`, without the deprecated
        `tol`. The orbit starts at iteration `initial_time`.
        """
        result = super().SALI(
            self.__extend(u),
            total_time,
            parameters=parameters,
            return_history=return_history,
            sample_times=sample_times,
            threshold=threshold,
            transient_time=transient_time,
            seed=seed,
            return_last_state=return_last_state,
            deviation_vectors=deviation_vectors,
        )
        return self.__strip_last_state(result, return_last_state)

    def LDI(
        self,
        u: numeric_like_t,
        total_time: int_t,
        k: int_t,
        parameters: numeric_like_t | None = None,
        return_history: bool = False,
        sample_times: Sequence[int_t] | NDArray[np.integer] | None = None,
        threshold: numeric_t = 1e-16,
        transient_time: int_t | None = None,
        seed: int_t = 13121989,
        return_last_state: bool = False,
        deviation_vectors: numeric_like_t | None = None,
    ) -> (
        float
        | NDArray[np.float64]
        | tuple[float, NDArray[np.float64]]
        | tuple[NDArray[np.float64], NDArray[np.float64]]
    ):
        """
        Compute the Linear Dependence Index (LDI_k).

        Takes the same arguments and returns the same values as
        :py:meth:`DiscreteDynamicalSystem.LDI`, without the deprecated
        `tol`. The orbit starts at iteration `initial_time`.
        """
        result = super().LDI(
            self.__extend(u),
            total_time,
            k,
            parameters=parameters,
            return_history=return_history,
            sample_times=sample_times,
            threshold=threshold,
            transient_time=transient_time,
            seed=seed,
            return_last_state=return_last_state,
            deviation_vectors=deviation_vectors,
        )
        return self.__strip_last_state(result, return_last_state)

    def GALI(
        self,
        u: numeric_like_t,
        total_time: int_t,
        k: int_t,
        parameters: numeric_like_t | None = None,
        return_history: bool = False,
        sample_times: Sequence[int_t] | NDArray[np.integer] | None = None,
        method: str = "QR",
        threshold: numeric_t = 1e-16,
        transient_time: int_t | None = None,
        seed: int_t = 13121989,
        return_last_state: bool = False,
        deviation_vectors: numeric_like_t | None = None,
    ) -> (
        float
        | NDArray[np.float64]
        | tuple[float, NDArray[np.float64]]
        | tuple[NDArray[np.float64], NDArray[np.float64]]
    ):
        """
        Compute the Generalized Alignment Index (GALI_k).

        Takes the same arguments and returns the same values as
        :py:meth:`DiscreteDynamicalSystem.GALI`, without the deprecated
        `tol`. The orbit starts at iteration `initial_time`.
        """
        result = super().GALI(
            self.__extend(u),
            total_time,
            k,
            parameters=parameters,
            return_history=return_history,
            sample_times=sample_times,
            method=method,
            threshold=threshold,
            transient_time=transient_time,
            seed=seed,
            return_last_state=return_last_state,
            deviation_vectors=deviation_vectors,
        )
        return self.__strip_last_state(result, return_last_state)

    def FLI(
        self,
        u: numeric_like_t,
        total_time: int_t,
        parameters: numeric_like_t | None = None,
        return_history: bool = False,
        sample_times: Sequence[int_t] | NDArray[np.integer] | None = None,
        transient_time: int_t | None = None,
        norm: str = "euclidean",
        deviation_vector: numeric_like_t | None = None,
        log_base: numeric_t = np.e,
        seed: int_t = 13121989,
        return_last_state: bool = False,
    ) -> (
        float
        | NDArray[np.float64]
        | tuple[float, NDArray[np.float64]]
        | tuple[NDArray[np.float64], NDArray[np.float64]]
    ):
        """
        Compute the Fast Lyapunov Indicator (FLI).

        Takes the same arguments and returns the same values as
        :py:meth:`DiscreteDynamicalSystem.FLI`. The orbit starts at iteration
        `initial_time`.
        """
        result = super().FLI(
            self.__extend(u),
            total_time,
            parameters=parameters,
            return_history=return_history,
            sample_times=sample_times,
            transient_time=transient_time,
            norm=norm,
            deviation_vector=deviation_vector,
            log_base=log_base,
            seed=seed,
            return_last_state=return_last_state,
        )
        return self.__strip_last_state(result, return_last_state)

    def MEGNO(
        self,
        u: numeric_like_t,
        total_time: int_t,
        parameters: numeric_like_t | None = None,
        return_history: bool = False,
        sample_times: Sequence[int_t] | NDArray[np.integer] | None = None,
        transient_time: int_t | None = None,
        norm: str = "euclidean",
        deviation_vector: numeric_like_t | None = None,
        seed: int_t = 13121989,
        return_last_state: bool = False,
    ) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Compute the Mean Exponential Growth factor of Nearby Orbits (MEGNO).

        Takes the same arguments and returns the same values as
        :py:meth:`DiscreteDynamicalSystem.MEGNO`. The orbit starts at iteration
        `initial_time`.
        """
        result = super().MEGNO(
            self.__extend(u),
            total_time,
            parameters=parameters,
            return_history=return_history,
            sample_times=sample_times,
            transient_time=transient_time,
            norm=norm,
            deviation_vector=deviation_vector,
            seed=seed,
            return_last_state=return_last_state,
        )
        return self.__strip_last_state(result, return_last_state)

    def escape_analysis(
        self,
        u: numeric_like_t,
        max_time: int_t,
        exits: (
            NDArray[np.float64]
            | Sequence[Sequence[float]]
            | Sequence[NDArray[np.float64]]
        ),
        parameters: numeric_like_t | None = None,
        escape: str = "entering",
        hole_size: numeric_like_t | None = None,
        periods: numeric_like_t | None = None,
    ) -> Tuple[int, int_t]:
        """
        Compute the escape index and the escape time of an orbit.

        Takes the same arguments and returns the same values as
        :py:meth:`DiscreteDynamicalSystem.escape_analysis`. The orbit starts
        at iteration `initial_time`, and the escape time counts iterations
        from it.
        """
        return super().escape_analysis(
            self.__extend(u),
            max_time,
            exits,
            parameters=parameters,
            escape=escape,
            hole_size=hole_size,
            periods=periods,
        )

    def diffusion_coefficient(
        self,
        u: numeric_like_t,
        total_time: int_t,
        parameters: numeric_like_t | None = None,
        axis: int_t = 1,
    ) -> np.float64:
        """
        Compute the diffusion coefficient of an ensemble.

        Takes the same arguments and returns the same values as
        :py:meth:`DiscreteDynamicalSystem.diffusion_coefficient`. Every initial condition
        starts at iteration `initial_time`.
        """
        return super().diffusion_coefficient(
            self.__extend(u),
            total_time,
            parameters=parameters,
            axis=axis,
        )

    def average_in_time(
        self,
        u: numeric_like_t,
        total_time: int_t,
        parameters: numeric_like_t | None = None,
        sample_times: NDArray[np.integer] | Sequence[int_t] | None = None,
        axis: int_t = 1,
    ) -> NDArray[np.float64]:
        """
        Compute the ensemble average of a coordinate at each time.

        Takes the same arguments and returns the same values as
        :py:meth:`DiscreteDynamicalSystem.average_in_time`. Every initial condition
        starts at iteration `initial_time`.
        """
        return super().average_in_time(
            self.__extend(u),
            total_time,
            parameters=parameters,
            sample_times=sample_times,
            axis=axis,
        )

    def cumulative_average(
        self,
        u: numeric_like_t,
        total_time: int_t,
        parameters: numeric_like_t | None = None,
        sample_times: NDArray[np.integer] | Sequence[int_t] | None = None,
        axis: int_t = 1,
    ) -> NDArray[np.float64]:
        """
        Compute the ensemble average of the running mean of a coordinate.

        Takes the same arguments and returns the same values as
        :py:meth:`DiscreteDynamicalSystem.cumulative_average`. Every initial condition
        starts at iteration `initial_time`.
        """
        return super().cumulative_average(
            self.__extend(u),
            total_time,
            parameters=parameters,
            sample_times=sample_times,
            axis=axis,
        )

    def root_mean_squared(
        self,
        u: numeric_like_t,
        total_time: int_t,
        parameters: numeric_like_t | None = None,
        sample_times: NDArray[np.integer] | Sequence[int_t] | None = None,
        axis: int_t = 1,
    ) -> NDArray[np.float64]:
        """
        Compute the root mean square of a coordinate up to each time.

        Takes the same arguments and returns the same values as
        :py:meth:`DiscreteDynamicalSystem.root_mean_squared`. Every initial condition
        starts at iteration `initial_time`.
        """
        return super().root_mean_squared(
            self.__extend(u),
            total_time,
            parameters=parameters,
            sample_times=sample_times,
            axis=axis,
        )

    def mean_squared_displacement(
        self,
        u: numeric_like_t,
        total_time: int_t,
        parameters: numeric_like_t | None = None,
        sample_times: NDArray[np.integer] | Sequence[int_t] | None = None,
        axis: int_t = 1,
    ) -> NDArray[np.float64]:
        """
        Compute the mean squared displacement of an ensemble.

        Takes the same arguments and returns the same values as
        :py:meth:`DiscreteDynamicalSystem.mean_squared_displacement`. Every initial condition
        starts at iteration `initial_time`.
        """
        return super().mean_squared_displacement(
            self.__extend(u),
            total_time,
            parameters=parameters,
            sample_times=sample_times,
            axis=axis,
        )

    def ensemble_time_average(
        self,
        u: numeric_like_t,
        total_time: int_t,
        parameters: numeric_like_t | None = None,
        axis: int_t = 1,
    ) -> NDArray[np.float64]:
        """
        Compute the time average of each orbit minus the ensemble mean.

        Takes the same arguments and returns the same values as
        :py:meth:`DiscreteDynamicalSystem.ensemble_time_average`. Every initial condition
        starts at iteration `initial_time`.
        """
        return super().ensemble_time_average(
            self.__extend(u),
            total_time,
            parameters=parameters,
            axis=axis,
        )

    def recurrence_times(
        self,
        u: numeric_like_t,
        total_time: int_t,
        parameters: numeric_like_t | None = None,
        eps: numeric_t = 1e-2,
        transient_time: int_t | None = None,
        periods: numeric_like_t | None = None,
    ) -> NDArray[np.int64]:
        """
        Compute the recurrence times to the neighborhood of a point.

        Takes the same arguments and returns the same values as
        :py:meth:`DiscreteDynamicalSystem.recurrence_times`. The state recurs
        when its coordinates come back, at any iteration number.
        """
        return super().recurrence_times(
            self.__extend(u),
            total_time,
            parameters=parameters,
            eps=eps,
            transient_time=transient_time,
            periods=periods,
        )

    def recurrence_matrix(
        self,
        u: numeric_like_t,
        total_time: int_t,
        parameters: numeric_like_t | None = None,
        transient_time: int_t | None = None,
        **kwargs: Any,
    ) -> NDArray[np.uint8]:
        """
        Compute the recurrence matrix of a trajectory.

        Takes the same arguments and returns the same values as
        :py:meth:`DiscreteDynamicalSystem.recurrence_matrix`. Two states are
        recurrent when their coordinates are close, at any iteration numbers.
        """
        return super().recurrence_matrix(
            self.__extend(u),
            total_time,
            parameters=parameters,
            transient_time=transient_time,
            **kwargs,
        )

    def recurrence_time_entropy(
        self,
        u: numeric_like_t,
        total_time: int_t,
        parameters: numeric_like_t | None = None,
        transient_time: int_t | None = None,
        **kwargs: Any,
    ) -> Any:
        """
        Compute the recurrence time entropy (RTE) of a trajectory.

        Takes the same arguments and returns the same values as
        :py:meth:`DiscreteDynamicalSystem.recurrence_time_entropy`. States are
        compared as in :py:meth:`recurrence_matrix`.
        """
        result = super().recurrence_time_entropy(
            self.__extend(u),
            total_time,
            parameters=parameters,
            transient_time=transient_time,
            **kwargs,
        )
        if kwargs.get("return_final_state", False):
            rte, final_state, *others = result
            return (rte, final_state[:-1], *others)
        return result

    def finite_time_recurrence_time_entropy(
        self,
        u: numeric_like_t,
        total_time: int_t,
        finite_time: int_t,
        parameters: numeric_like_t | None = None,
        return_points: bool = False,
        **kwargs: Any,
    ) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Compute the recurrence time entropy in consecutive windows.

        Takes the same arguments and returns the same values as
        :py:meth:`DiscreteDynamicalSystem.finite_time_recurrence_time_entropy`.
        Each window starts where the previous one ends.
        """
        result = super().finite_time_recurrence_time_entropy(
            self.__extend(u),
            total_time,
            finite_time,
            parameters=parameters,
            return_points=return_points,
            **kwargs,
        )
        if return_points:
            rte, points = result
            return rte, points[:, :-1]
        return result

    def hurst_exponent(
        self,
        u: numeric_like_t,
        total_time: int_t,
        parameters: numeric_like_t | None = None,
        wmin: int_t = 2,
        transient_time: int_t | None = None,
    ) -> float | NDArray[np.float64]:
        """
        Estimate the Hurst exponent of each coordinate of a trajectory.

        Takes the same arguments and returns the same values as
        :py:meth:`DiscreteDynamicalSystem.hurst_exponent`. The orbit starts at
        iteration `initial_time`.
        """
        result = super().hurst_exponent(
            self.__extend(u),
            total_time,
            parameters=parameters,
            wmin=wmin,
            transient_time=transient_time,
        )
        return result if self.__dimension == 1 else result[:-1]

    def finite_time_hurst_exponent(
        self,
        u: numeric_like_t,
        total_time: int_t,
        finite_time: int_t,
        parameters: numeric_like_t | None = None,
        wmin: int_t = 2,
        return_points: bool = False,
    ) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Estimate the Hurst exponents in consecutive windows.

        Takes the same arguments and returns the same values as
        :py:meth:`DiscreteDynamicalSystem.finite_time_hurst_exponent`. Each
        window starts where the previous one ends.
        """
        result = super().finite_time_hurst_exponent(
            self.__extend(u),
            total_time,
            finite_time,
            parameters=parameters,
            wmin=wmin,
            return_points=return_points,
        )
        if return_points:
            exponents, points = result
            return exponents[:, :-1], points[:, :-1]
        return result[:, :-1]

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
    build_pseudo_orbit = _not_available(
        "build_pseudo_orbit",
        "it approximates an invariant set, which a map that changes at every "
        "iteration does not have",
    )
