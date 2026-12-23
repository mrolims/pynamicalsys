# megno.py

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
from pynamicalsys.common.types import int_t, jacobian_t, map_t


@njit
def megno(
    u: NDArray[np.float64],
    parameters: NDArray[np.float64],
    total_time: int_t,
    mapping: map_t,
    jacobian: jacobian_t,
    v: NDArray[np.float64],
    norm_id: int,
    sample_times: NDArray[np.integer] | None = None,
    return_history: bool = False,
    transient_time: int_t | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute the Mean Exponential Growth factor of Nearby Orbits (MEGNO) of a
    discrete dynamical system.

    Parameters
    ----------
    u : NDArray[np.float64]
        Initial condition of shape `(neq,)`, where `neq` is the system dimension.
    parameters : NDArray[np.float64]
        Parameter array passed to `mapping` and `jacobian`.
    total_time : int_t
        Total number of iterations, including the transient.
    mapping : map_t
        Function defining the time evolution of the system.
    jacobian : jacobian_t
        Function returning the Jacobian matrix of the map.
    v : NDArray[np.float64]
        Initial deviation vector of shape `(neq,)`. It must not be zero, and
        it does not need to be normalized.
    norm_id : int
        Code of the norm of the deviation vector: 0 for supremum, 1 for
        Manhattan, and 2 for Euclidean.
    sample_times : NDArray[np.integer] | None, optional
        Sorted iterations, counted from the end of the transient, at which
        MEGNO is recorded when `return_history=True`.
    return_history : bool, optional
        If True, return MEGNO at `sample_times`. Otherwise, return only the
        final values.
    transient_time : int_t | None, optional
        Number of initial iterations to discard before evolving the deviation
        vector.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        - MEGNO and its time average, in this order: an array of shape
          `(1, 2)` with the final values, or `(len(sample_times), 2)` if
          `return_history=True`.
        - The final state of shape `(neq,)`.

    Notes
    -----
    With `g_k = ||v(k)|| / ||v(k - 1)||`, MEGNO and its time average are

        Y(n) = (2 / n) * sum_{k=1}^{n} k * log(g_k),
        mean_Y(n) = (1 / n) * sum_{k=1}^{n} Y(k).

    The deviation vector is renormalized at every iteration, so its norm
    cannot overflow. If the vector becomes exactly zero, both values are
    `-inf` from then on.
    """
    neq = len(u)
    num_samples = len(sample_times) if sample_times is not None else 0

    sample_size = total_time
    if transient_time is not None:
        sample_size -= transient_time
        for _ in range(transient_time):
            u = mapping(u, parameters)

    history = np.empty((num_samples, 2), dtype=np.float64)

    v = v / vector_norm_by_id(v, norm_id)
    w = np.empty(neq, dtype=np.float64)

    weighted_sum = 0.0
    megno_sum = 0.0
    result = np.zeros((1, 2), dtype=np.float64)
    sample_idx = 0
    for n in range(sample_size):
        J = jacobian(u, parameters, mapping)
        u = mapping(u, parameters)

        for row in range(neq):
            s = 0.0
            for col in range(neq):
                s += J[row, col] * v[col]
            w[row] = s

        growth = vector_norm_by_id(w, norm_id)
        weighted_sum += (n + 1) * np.log(growth)
        if growth > 0.0:
            for row in range(neq):
                v[row] = w[row] / growth

        result[0, 0] = 2.0 * weighted_sum / (n + 1)
        megno_sum += result[0, 0]
        result[0, 1] = megno_sum / (n + 1)

        if (
            return_history
            and sample_times is not None
            and sample_idx < num_samples
            and n + 1 == sample_times[sample_idx]
        ):
            history[sample_idx] = result[0]
            sample_idx += 1

    if return_history:
        return history, u

    return result, u
