# sali.py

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


from numba import njit
import numpy as np
from numpy.typing import NDArray
from typing import Optional, Tuple
from pynamicalsys.common.types import int_t, numeric_t, map_t, jacobian_t
from pynamicalsys.common.linalg import pad_rows, qr, vector_norm


@njit
def sali(
    u: NDArray[np.float64],
    parameters: NDArray[np.float64],
    total_time: int_t,
    mapping: map_t,
    jacobian: jacobian_t,
    sample_times: NDArray[np.integer] | None,
    return_history: bool = False,
    tol: numeric_t = 1e-16,
    transient_time: Optional[int_t] = None,
    seed: int_t = 13121989,
    tangent_dimension: Optional[int_t] = None,
    deviation_vectors: NDArray[np.float64] | None = None,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute the Smallest Alignment Index (SALI) for a discrete dynamical system.

    SALI quantifies the alignment of two deviation vectors evolved in tangent
    space. For chaotic trajectories, SALI typically decays rapidly toward zero,
    whereas for regular trajectories it remains bounded away from zero.

    Parameters
    ----------
    u : NDArray[np.float64]
        Initial condition of shape `(neq,)`, where `neq` is the system dimension.
    parameters : NDArray[np.float64]
        Parameter array passed to `mapping` and `jacobian`.
    total_time : int_t
        Total number of iterations used in the computation.
    mapping : map_t
        Function defining the time evolution of the system.
    jacobian : jacobian_t
        Function returning the Jacobian matrix of the map.
    sample_times : Optional[NDArray[np.integer]]
        Array of iteration times at which SALI is recorded when
        `return_history=True`.
    return_history : bool, optional
        If True, return SALI evaluated at `sample_times`. Otherwise, return only
        the final SALI value. Default is False.
    tol : numeric_t, optional
        Tolerance for early stopping. If `SALI < tol`, the computation is
        interrupted. Default is `1e-16`.
    transient_time : Optional[int_t], optional
        Number of initial iterations to discard as transient before starting the
        SALI computation. If None, no transient is discarded.
    seed : int, optional
        Seed used to initialize the deviation vectors. Default is 13121989.
    tangent_dimension : Optional[int_t], optional
        Number of leading coordinates that can be perturbed. The deviation
        vectors start with zeros in the other ones. If None, all `neq`.
    deviation_vectors : NDArray[np.float64] | None, optional
        Initial deviation vectors, one per column, of shape `(tangent_dimension, 2)`.
        If None, they are drawn with `seed`.

    Returns
    -------
    Tuple[NDArray[np.float64], NDArray[np.float64]]
        - If `return_history=False`, returns:
          - a 1D array with shape `(1,)` containing the final SALI value
          - the final state of shape `(neq,)`
        - If `return_history=True`, returns:
          - a 1D array containing SALI evaluated at the requested sampling
            times. If the computation stops early, it contains only the values
            recorded up to the stop, so it may be shorter than `sample_times`
          - the final state of shape `(neq,)`

    Notes
    -----
    Two initially orthonormal deviation vectors are evolved with the Jacobian and
    renormalized at each step. SALI is defined as

        min(||v_1 + v_2||, ||v_1 - v_2||).

    This function is compiled with Numba via `@njit`.
    """
    np.random.seed(seed)  # For reproducibility
    num_samples = len(sample_times) if sample_times is not None else 0
    neq = len(u)

    # Only need 2 vectors for SALI
    num_rows = neq if tangent_dimension is None else tangent_dimension
    if deviation_vectors is None:
        v = np.ascontiguousarray(np.random.rand(num_rows, 2))
        v, _ = qr(v)
    else:
        v = deviation_vectors
    v = pad_rows(v, neq)

    sample_size = total_time - (transient_time if transient_time is not None else 0)
    if transient_time is not None:
        for _ in range(transient_time):
            u = mapping(u, parameters)

    history = np.empty(0, dtype=np.float64)
    if return_history and sample_times is not None:
        history = np.zeros(num_samples, dtype=np.float64)

    # Buffers reused at every step, so that the loop allocates nothing
    w = np.empty(neq, dtype=np.float64)
    vector_sum = np.empty(neq, dtype=np.float64)
    vector_difference = np.empty(neq, dtype=np.float64)

    sali_val = np.sqrt(2)
    sample_idx = 0
    for n in range(sample_size):
        J = np.ascontiguousarray(jacobian(u, parameters, mapping))
        u = mapping(u, parameters)

        for i in range(2):
            for row in range(neq):
                s = 0.0
                for col in range(neq):
                    s += J[row, col] * v[col, i]
                w[row] = s
            norm = vector_norm(w)
            for row in range(neq):
                v[row, i] = w[row] / norm

        # Compute SALI
        for row in range(neq):
            vector_sum[row] = v[row, 0] + v[row, 1]
            vector_difference[row] = v[row, 0] - v[row, 1]
        PAI = vector_norm(vector_sum)
        AAI = vector_norm(vector_difference)
        sali_val = min(PAI, AAI)

        if (
            return_history
            and sample_times is not None
            and sample_idx < num_samples
            and n + 1 == sample_times[sample_idx]
        ):
            history[sample_idx] = sali_val
            sample_idx += 1

        if sali_val < tol:
            break

    if return_history:
        return history[:sample_idx], u

    return np.array([sali_val]), u
