# ldi.py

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

from numpy.typing import NDArray
from numba import njit
import numpy as np

from pynamicalsys.common.types import flow_t, flow_jacobian_t
from pynamicalsys.common.linalg import qr
from pynamicalsys.continuous_time.step_methods import rk4_step_wrapped
from pynamicalsys.continuous_time.step import evolve_system, step_to
from pynamicalsys.continuous_time.buffers import ensure_row, new_buffer


@njit
def ldi_k(
    u: NDArray[np.float64],
    parameters: NDArray[np.float64],
    total_time: np.float64,
    equations_of_motion: flow_t,
    jacobian: flow_jacobian_t,
    number_deviation_vectors: int,
    transient_time: np.float64 | None = None,
    time_step: np.float64 = np.float64(0.01),
    atol: np.float64 = np.float64(1e-6),
    rtol: np.float64 = np.float64(1e-3),
    integrator=rk4_step_wrapped,
    return_history: bool = False,
    sample_times: NDArray[np.float64] | None = None,
    seed: int = 13121989,
    threshold: np.float64 = np.float64(1e-16),
    deviation_vectors: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute the Linear Dependence Index of order `k` for a continuous-time
    dynamical system.

    Parameters
    ----------
    u : NDArray[np.float64]
        Initial state vector.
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
    number_deviation_vectors : int
        Number of deviation vectors used in the computation.
    transient_time : np.float64 | None, optional
        Initial integration time discarded before LDI accumulation.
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
        If True, return the time evolution of LDI.
    sample_times : NDArray[np.float64] | None, optional
        Sorted times in `(transient_time, total_time]` at which the history
        is stored when `return_history=True`. The integration lands exactly
        on each of them. If None, the history is stored at every
        accepted integration step.
    seed : int, optional
        Random seed used to initialize the deviation vectors.
    threshold : np.float64, optional
        Early stopping threshold. Integration stops when LDI falls below this
        value.
    deviation_vectors : NDArray[np.float64] | None, optional
        Initial deviation vectors, one per column, of shape `(neq, number_deviation_vectors)`.
        If None, they are drawn with `seed`.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        The result and the state of the system at the time the integration
        stopped. The result is:

        - If `return_history=False`, returns an array of shape `(1, 2)`
          containing `[time, LDI_k]`.
        - If `return_history=True`, returns an array of shape `(n_samples, 2)`
          whose first column contains time and whose second column contains
          `LDI_k`.

    Notes
    -----
    `LDI_k` is computed from the singular values of the matrix formed by the
    normalized deviation vectors. If `sigma_i` are those singular values, then

    - `LDI_k = prod_i sigma_i`

    The product is evaluated as

    - `exp(sum_i log(sigma_i))`

    to reduce underflow and overflow problems.
    """
    neq = len(u)
    ndv = number_deviation_vectors
    nt = neq + neq * ndv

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

    uv = np.zeros(nt, dtype=np.float64)
    uv[:neq] = u.copy()

    np.random.seed(seed)
    if deviation_vectors is None:
        uv[neq:] = -1.0 + 2.0 * np.random.rand(nt - neq)
        v = uv[neq:].reshape(neq, ndv)
        v, _ = qr(v)
        uv[neq:] = v.reshape(neq * ndv)
    else:
        uv[neq:] = deviation_vectors.reshape(neq * ndv)

    history = new_buffer(2)
    count = 0
    ldi = np.float64(0.0)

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
            number_of_deviation_vectors=ndv,
        )

        at_sample = reached and sample_times is not None and sample_index < num_samples
        if at_sample:
            sample_index += 1

        v = uv[neq:].reshape(neq, ndv)

        for i in range(ndv):
            v[:, i] /= np.linalg.norm(v[:, i])

        _, singular_values, _ = np.linalg.svd(v, full_matrices=False)
        ldi = np.exp(np.sum(np.log(singular_values)))

        if return_history and (sample_times is None or at_sample):
            history = ensure_row(history, count)
            history[count, 0] = time
            history[count, 1] = ldi
            count += 1

        if ldi < threshold:
            break

        uv[neq:] = v.reshape(neq * ndv)

    if return_history:
        return history[:count].copy(), uv[:neq].copy()

    result = np.empty((1, 2), dtype=np.float64)
    result[0, 0] = time
    result[0, 1] = ldi
    return result, uv[:neq].copy()
