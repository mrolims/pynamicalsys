# fli.py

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

import numpy as np
from numba import njit
from numpy.typing import NDArray

from pynamicalsys.common.linalg import vector_norm_by_id
from pynamicalsys.common.types import flow_jacobian_t, flow_t
from pynamicalsys.continuous_time.buffers import ensure_row, new_buffer
from pynamicalsys.continuous_time.step import evolve_system, step_to
from pynamicalsys.continuous_time.step_methods import rk4_step_wrapped


@njit
def fli(
    u: NDArray[np.float64],
    parameters: NDArray[np.float64],
    total_time: np.float64,
    equations_of_motion: flow_t,
    jacobian: flow_jacobian_t,
    v: NDArray[np.float64],
    norm_id: int,
    transient_time: np.float64 | None = None,
    time_step: np.float64 = np.float64(0.01),
    atol: np.float64 = np.float64(1e-6),
    rtol: np.float64 = np.float64(1e-3),
    integrator=rk4_step_wrapped,
    return_history: bool = False,
    sample_times: NDArray[np.float64] | None = None,
    log_base: np.float64 = np.float64(np.e),
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute the Fast Lyapunov Indicator (FLI) of a continuous-time dynamical
    system.

    Parameters
    ----------
    u : NDArray[np.float64]
        Initial state vector of shape `(neq,)`.
    parameters : NDArray[np.float64]
        System parameters passed to the equations of motion and Jacobian.
    total_time : np.float64
        Final integration time.
    equations_of_motion : flow_t
        Continuous-time vector field with signature
        `(time, u, parameters) -> dudt`.
    jacobian : flow_jacobian_t
        Jacobian of the vector field with signature
        `(time, u, parameters) -> J`.
    v : NDArray[np.float64]
        Initial deviation vector of shape `(neq,)`. It must not be zero, and
        it does not need to be normalized.
    norm_id : int
        Code of the norm of the deviation vector: 0 for supremum, 1 for
        Manhattan, and 2 for Euclidean.
    transient_time : np.float64 | None, optional
        Initial integration time discarded before evolving the deviation
        vector.
    time_step : np.float64, optional
        Initial integration step size.
    atol : np.float64, optional
        Absolute tolerance used by adaptive integrators.
    rtol : np.float64, optional
        Relative tolerance used by adaptive integrators.
    integrator : callable, optional
        Step method with unified signature returning
        `(u_next, time_next, time_step_next, accept)`.
    return_history : bool, optional
        If True, return the time evolution of the FLI.
    sample_times : NDArray[np.float64] | None, optional
        Sorted times in `(transient_time, total_time]` at which the history
        is stored when `return_history=True`. The integration lands exactly
        on each of them. If None, the history is stored at every
        accepted integration step.
    log_base : np.float64, optional
        Base of the logarithm. Default is `np.e`.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        The result and the state of the system at `total_time`. The result is
        an array of rows `[time, FLI]`, of shape `(1, 2)` if
        `return_history=False` and `(n_samples, 2)` otherwise.

    Notes
    -----
    The deviation vector is renormalized at every accepted step, and the
    logarithms of its growth are summed. The sum is
    `log(||v(t)|| / ||v(0)||)`, and the norm itself is never formed, so it
    cannot overflow.
    """
    neq = len(u)
    log_den = np.log(log_base)

    u = u.copy()

    if transient_time is not None:
        u = evolve_system(
            u=u,
            parameters=parameters,
            total_time=transient_time,
            equations_of_motion=equations_of_motion,
            time_step=time_step,
            atol=atol,
            rtol=rtol,
            integrator=integrator,
        )
        time = transient_time
    else:
        time = np.float64(0.0)

    uv = np.empty(2 * neq, dtype=np.float64)
    uv[:neq] = u
    uv[neq:] = v / vector_norm_by_id(v, norm_id)

    log_growth = 0.0
    history = new_buffer(2)
    count = 0

    num_samples = len(sample_times) if sample_times is not None else 0
    sample_index = 0
    while time < total_time:
        if sample_times is not None and sample_index < num_samples:
            target_time = sample_times[sample_index]
        else:
            target_time = total_time

        uv, time, time_step, reached = step_to(
            time=time,
            u=uv,
            target_time=target_time,
            parameters=parameters,
            equations_of_motion=equations_of_motion,
            jacobian=jacobian,
            time_step=time_step,
            atol=atol,
            rtol=rtol,
            integrator=integrator,
            number_of_deviation_vectors=1,
        )

        at_sample = reached and sample_times is not None and sample_index < num_samples
        if at_sample:
            sample_index += 1

        growth = vector_norm_by_id(uv[neq:], norm_id)
        log_growth += np.log(growth)
        if growth > 0.0:
            uv[neq:] /= growth

        if return_history and (sample_times is None or at_sample):
            history = ensure_row(history, count)
            history[count, 0] = time
            history[count, 1] = log_growth / log_den
            count += 1

    if return_history:
        return history[:count].copy(), uv[:neq].copy()

    result = np.empty((1, 2), dtype=np.float64)
    result[0, 0] = time
    result[0, 1] = log_growth / log_den
    return result, uv[:neq].copy()
