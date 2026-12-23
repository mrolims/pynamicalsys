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
from pynamicalsys.common.types import symplectic_tangent_step_t, system_func_t


@njit
def fli_sep(
    q: NDArray[np.float64],
    p: NDArray[np.float64],
    total_time: np.float64,
    time_step: np.float64,
    parameters: NDArray[np.float64],
    grad_T: system_func_t,
    grad_V: system_func_t,
    hess_T: system_func_t,
    hess_V: system_func_t,
    v: NDArray[np.float64],
    norm_id: int,
    return_history: bool,
    integrator_traj_tan: symplectic_tangent_step_t,
    sample_steps: NDArray[np.int64] | None = None,
    log_base: np.float64 = np.float64(np.e),
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute the Fast Lyapunov Indicator (FLI) for a separable Hamiltonian
    system, H(q, p) = T(p) + V(q), integrated with an explicit symplectic
    stepper (velocity Verlet or fourth-order Yoshida).

    Parameters
    ----------
    q : NDArray[np.float64]
        Initial generalized coordinates of shape `(dof,)`.
    p : NDArray[np.float64]
        Initial generalized momenta of shape `(dof,)`.
    total_time : np.float64
        Total integration time.
    time_step : np.float64
        Integration time step.
    parameters : NDArray[np.float64]
        Additional system parameters.
    grad_T : system_func_t
        Gradient of the kinetic energy with respect to the momenta.
    grad_V : system_func_t
        Gradient of the potential energy with respect to the coordinates.
    hess_T : system_func_t
        Hessian of the kinetic energy with respect to the momenta.
    hess_V : system_func_t
        Hessian of the potential energy with respect to the coordinates.
    v : NDArray[np.float64]
        Initial deviation vector of shape `(2 * dof,)`, ordered as `(q, p)`.
        It must not be zero, and it does not need to be normalized.
    norm_id : int
        Code of the norm of the deviation vector: 0 for supremum, 1 for
        Manhattan, and 2 for Euclidean.
    return_history : bool
        If True, return the time evolution of the FLI.
    integrator_traj_tan : symplectic_tangent_step_t
        Symplectic step for the trajectory and tangent dynamics.
    sample_steps : NDArray[np.int64] | None, optional
        Sorted integration step indices, between 1 and the number of steps,
        at which the history is stored when `return_history=True`. If None,
        the history is stored at every integration step.
    log_base : np.float64, optional
        Base of the logarithm. Default is `np.e`.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
        The result and the final coordinates and momenta `(q, p)`. The result
        is an array of rows `[time, FLI]`, of shape `(1, 2)` if
        `return_history=False` and `(n_samples, 2)` otherwise.
    """
    num_steps = round(total_time / time_step)
    neq = 2 * len(q)
    log_den = np.log(log_base)

    dv = (v / vector_norm_by_id(v, norm_id)).reshape(neq, 1)

    num_samples = len(sample_steps) if sample_steps is not None else 0
    num_rows = 0
    if return_history:
        num_rows = num_samples if sample_steps is not None else num_steps
    history = np.empty((num_rows, 2), dtype=np.float64)

    log_growth = 0.0
    time = np.float64(0.0)
    count = 0
    for i in range(num_steps):
        time = np.float64(i + 1) * time_step

        q, p, dv = integrator_traj_tan(
            q, p, dv, time_step, grad_T, grad_V, hess_T, hess_V, parameters
        )

        growth = vector_norm_by_id(dv[:, 0], norm_id)
        log_growth += np.log(growth)
        if growth > 0.0:
            dv /= growth

        if count < num_rows and (
            sample_steps is None or i + 1 == sample_steps[count]
        ):
            history[count, 0] = time
            history[count, 1] = log_growth / log_den
            count += 1

    if return_history:
        return history, q.copy(), p.copy()

    result = np.empty((1, 2), dtype=np.float64)
    result[0, 0] = time
    result[0, 1] = log_growth / log_den
    return result, q.copy(), p.copy()


@njit
def fli_imp(
    q: NDArray[np.float64],
    p: NDArray[np.float64],
    total_time: np.float64,
    time_step: np.float64,
    parameters: NDArray[np.float64],
    eom: system_func_t,
    hess_H: system_func_t,
    v: NDArray[np.float64],
    norm_id: int,
    return_history: bool,
    tol: np.float64,
    max_iter: int,
    integrator_traj_tan: symplectic_tangent_step_t,
    sample_steps: NDArray[np.int64] | None = None,
    log_base: np.float64 = np.float64(np.e),
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute the Fast Lyapunov Indicator (FLI) for a general (possibly
    non-separable) Hamiltonian system H(q, p), integrated with the implicit
    midpoint method.

    Parameters
    ----------
    q : NDArray[np.float64]
        Initial generalized coordinates of shape `(dof,)`.
    p : NDArray[np.float64]
        Initial generalized momenta of shape `(dof,)`.
    total_time : np.float64
        Total integration time.
    time_step : np.float64
        Integration time step.
    parameters : NDArray[np.float64]
        Additional system parameters.
    eom : system_func_t
        Equations of motion of the system.
    hess_H : system_func_t
        Hessian of the Hamiltonian w.r.t. z = (q, p).
    v : NDArray[np.float64]
        Initial deviation vector of shape `(2 * dof,)`, ordered as `(q, p)`.
        It must not be zero, and it does not need to be normalized.
    norm_id : int
        Code of the norm of the deviation vector: 0 for supremum, 1 for
        Manhattan, and 2 for Euclidean.
    return_history : bool
        If True, return the time evolution of the FLI.
    tol : np.float64
        Newton convergence tolerance on the residual norm.
    max_iter : int
        Maximum Newton iterations per step.
    integrator_traj_tan : symplectic_tangent_step_t
        Symplectic step for the trajectory and tangent dynamics.
    sample_steps : NDArray[np.int64] | None, optional
        Sorted integration step indices, between 1 and the number of steps,
        at which the history is stored when `return_history=True`. If None,
        the history is stored at every integration step.
    log_base : np.float64, optional
        Base of the logarithm. Default is `np.e`.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
        The result and the final coordinates and momenta `(q, p)`. The result
        is an array of rows `[time, FLI]`, of shape `(1, 2)` if
        `return_history=False` and `(n_samples, 2)` otherwise.
    """
    num_steps = round(total_time / time_step)
    neq = 2 * len(q)
    log_den = np.log(log_base)

    dv = (v / vector_norm_by_id(v, norm_id)).reshape(neq, 1)

    num_samples = len(sample_steps) if sample_steps is not None else 0
    num_rows = 0
    if return_history:
        num_rows = num_samples if sample_steps is not None else num_steps
    history = np.empty((num_rows, 2), dtype=np.float64)

    log_growth = 0.0
    time = np.float64(0.0)
    count = 0
    for i in range(num_steps):
        time = np.float64(i + 1) * time_step

        q, p, dv = integrator_traj_tan(
            q, p, dv, time_step, eom, hess_H, parameters, tol, max_iter
        )

        growth = vector_norm_by_id(dv[:, 0], norm_id)
        log_growth += np.log(growth)
        if growth > 0.0:
            dv /= growth

        if count < num_rows and (
            sample_steps is None or i + 1 == sample_steps[count]
        ):
            history[count, 0] = time
            history[count, 1] = log_growth / log_den
            count += 1

    if return_history:
        return history, q.copy(), p.copy()

    result = np.empty((1, 2), dtype=np.float64)
    result[0, 0] = time
    result[0, 1] = log_growth / log_den
    return result, q.copy(), p.copy()
