# gali.py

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
import numpy as np
from numba import njit

from pynamicalsys.common.types import system_func_t, symplectic_tangent_step_t
from pynamicalsys.common.linalg import qr, qr_inplace_log_diagonal, vector_norm


@njit
def gali_k_sep(
    q: NDArray[np.float64],
    p: NDArray[np.float64],
    total_time: np.float64,
    time_step: np.float64,
    parameters: NDArray[np.float64],
    grad_T: system_func_t,
    grad_V: system_func_t,
    hess_T: system_func_t,
    hess_V: system_func_t,
    k: int,
    return_history: bool,
    seed: int,
    threshold: np.float64,
    method: str,
    integrator_traj_tan: symplectic_tangent_step_t,
    sample_steps: NDArray[np.int64] | None = None,
    deviation_vectors: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute the Generalized Alignment Index (GALI) for a separable Hamiltonian
    system, H(q, p) = T(p) + V(q), integrated with an explicit symplectic
    stepper (velocity Verlet or fourth-order Yoshida).

    Requires grad_T, grad_V, hess_T, and hess_V to advance the trajectory
    and tangent vectors.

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
    k : int
        Number of deviation vectors used in the computation.
    return_history : bool
        If True, return the time evolution of GALI.
    sample_steps : NDArray[np.int64] | None, optional
        Sorted integration step indices, between 1 and the number of steps,
        at which the history is stored when `return_history=True`. If None,
        the history is stored at every integration step.
    seed : int
        Random seed used to initialize the deviation vectors.
    integrator_traj_tan : symplectic_tangent_step_t
        Symplectic step for the trajectory and tangent dynamics.
    threshold : np.float64
        Early stopping threshold. Integration stops when GALI falls below this value.
    method : str, optional
        Method used to compute GALI. Supported options are:

        - `"DET"`:
          Compute GALI from the Gram matrix `G = V^T V`, where `V` is the
          deviation-vector matrix. In this case,

          `GALI_k = sqrt(det(G))`.

        - `"QR"`:
          Compute GALI from the diagonal of the triangular factor returned by the
          internal QR routine `qr`. If `V = Q R`, then

          `GALI_k = prod_i |R_ii|`.

        - `"QR_HH"`:
          Compute GALI from the diagonal of the triangular factor returned by
          `numpy.linalg.qr`, again through

          `GALI_k = prod_i |R_ii|`.

        Default is `"QR"`.
    deviation_vectors : NDArray[np.float64] | None, optional
        Initial deviation vectors, one per column, of shape `(2 * dof, k)`.
        If None, they are drawn with `seed`.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
        The result and the final coordinates and momenta `(q, p)`. The
        result is:

        - If `return_history=True`, returns an array of shape `(n_samples, 2)`
          whose first column is time and whose second column is `GALI_k`.
        - If `return_history=False`, returns an array of shape `(1, 2)`
          containing the final time and final `GALI_k` value.
    """
    num_steps = round(total_time / time_step)
    dof = len(q)
    neq = 2 * dof

    np.random.seed(seed)
    if deviation_vectors is None:
        dv = -np.float64(1.0) + np.float64(2.0) * np.random.rand(neq, k)
        dv, _ = qr(dv)
        dv = np.ascontiguousarray(dv)
    else:
        dv = deviation_vectors.copy()

    history = np.zeros((num_steps, 2), dtype=np.float64)
    q_buffer = np.empty((neq, k), dtype=np.float64)
    log_diagonal = np.empty(k, dtype=np.float64)
    gali_val = np.float64(0.0)
    time = np.float64(0.0)
    count = 0

    num_samples = len(sample_steps) if sample_steps is not None else 0
    sample_index = 0
    for i in range(num_steps):
        at_sample = False
        if (
            sample_steps is not None
            and sample_index < num_samples
            and i + 1 == sample_steps[sample_index]
        ):
            at_sample = True
            sample_index += 1

        time = np.float64(i + 1) * time_step

        q, p, dv = integrator_traj_tan(
            q,
            p,
            dv,
            time_step,
            grad_T,
            grad_V,
            hess_T,
            hess_V,
            parameters,
        )

        for j in range(k):
            norm = vector_norm(dv[:, j])
            dv[:, j] /= norm

        if method == "DET":
            G = dv.T @ dv
            gali_val = np.sqrt(np.linalg.det(G))
        elif method == "QR":
            # The QR factorization is taken of a copy, since the deviation
            # vectors stay normalized but not orthogonal
            q_buffer[:, :] = dv
            qr_inplace_log_diagonal(q_buffer, log_diagonal)
            gali_val = np.exp(np.sum(log_diagonal))
        elif method == "QR_HH":
            _, R = np.linalg.qr(dv)
            gali_val = np.exp(np.sum(np.log(np.abs(np.diag(R)))))
        else:
            raise ValueError("method must be 'DET', 'QR', or 'QR_HH'")

        if return_history and (sample_steps is None or at_sample):
            history[count, 0] = time
            history[count, 1] = gali_val
            count += 1

        if gali_val < threshold:
            break

    if return_history:
        return history[:count], q.copy(), p.copy()

    result = np.zeros((1, 2), dtype=np.float64)
    result[0, 0] = time
    result[0, 1] = gali_val
    return result, q.copy(), p.copy()


@njit
def gali_k_imp(
    q: NDArray[np.float64],
    p: NDArray[np.float64],
    total_time: np.float64,
    time_step: np.float64,
    parameters: NDArray[np.float64],
    eom: system_func_t,
    hess_H: system_func_t,
    k: int,
    return_history: bool,
    seed: int,
    threshold: np.float64,
    method: str,
    tol: np.float64,
    max_iter: int,
    integrator_traj_tan: symplectic_tangent_step_t,
    sample_steps: NDArray[np.int64] | None = None,
    deviation_vectors: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute the Generalized Alignment Index (GALI) for a general (possibly
    non-separable) Hamiltonian system H(q, p), integrated with the implicit
    midpoint method.

    Requires eom and hess_H to jointly advance the trajectory and tangent
    vectors via implicit_midpoint_step_traj_tan.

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
    k : int
        Number of deviation vectors used in the computation.
    return_history : bool
        If True, return the time evolution of GALI.
    sample_steps : NDArray[np.int64] | None, optional
        Sorted integration step indices, between 1 and the number of steps,
        at which the history is stored when `return_history=True`. If None,
        the history is stored at every integration step.
    seed : int
        Random seed used to initialize the deviation vectors.
    threshold : np.float64
        Early stopping threshold. Integration stops when GALI falls below this value.
    method : str, optional
        Method used to compute GALI. Supported options are:

        - `"DET"`:
          Compute GALI from the Gram matrix `G = V^T V`, where `V` is the
          deviation-vector matrix. In this case,

          `GALI_k = sqrt(det(G))`.

        - `"QR"`:
          Compute GALI from the diagonal of the triangular factor returned by the
          internal QR routine `qr`. If `V = Q R`, then

          `GALI_k = prod_i |R_ii|`.

        - `"QR_HH"`:
          Compute GALI from the diagonal of the triangular factor returned by
          `numpy.linalg.qr`, again through

          `GALI_k = prod_i |R_ii|`.

        Default is `"QR"`.
    tol : np.float64
        Newton convergence tolerance on the residual norm.
    max_iter : int
        Maximum Newton iterations per step.
    integrator_traj_tan : symplectic_tangent_step_t
        Symplectic step for the trajectory and tangent dynamics.
    deviation_vectors : NDArray[np.float64] | None, optional
        Initial deviation vectors, one per column, of shape `(2 * dof, k)`.
        If None, they are drawn with `seed`.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
        The result and the final coordinates and momenta `(q, p)`. The
        result is:

        - If `return_history=True`, returns an array of shape `(n_samples, 2)`
          whose first column is time and whose second column is `GALI_k`.
        - If `return_history=False`, returns an array of shape `(1, 2)`
          containing the final time and final `GALI_k` value.
    """
    num_steps = round(total_time / time_step)
    dof = len(q)
    neq = 2 * dof

    np.random.seed(seed)
    if deviation_vectors is None:
        dv = -np.float64(1.0) + np.float64(2.0) * np.random.rand(neq, k)
        dv, _ = qr(dv)
        dv = np.ascontiguousarray(dv)
    else:
        dv = deviation_vectors.copy()

    history = np.zeros((num_steps, 2), dtype=np.float64)
    q_buffer = np.empty((neq, k), dtype=np.float64)
    log_diagonal = np.empty(k, dtype=np.float64)
    gali_val = np.float64(0.0)
    time = np.float64(0.0)
    count = 0

    num_samples = len(sample_steps) if sample_steps is not None else 0
    sample_index = 0
    for i in range(num_steps):
        at_sample = False
        if (
            sample_steps is not None
            and sample_index < num_samples
            and i + 1 == sample_steps[sample_index]
        ):
            at_sample = True
            sample_index += 1

        time = np.float64(i + 1) * time_step

        q, p, dv = integrator_traj_tan(
            q, p, dv, time_step, eom, hess_H, parameters, tol, max_iter
        )

        for j in range(k):
            norm = vector_norm(dv[:, j])
            dv[:, j] /= norm

        if method == "DET":
            G = dv.T @ dv
            gali_val = np.sqrt(np.linalg.det(G))
        elif method == "QR":
            # The QR factorization is taken of a copy, since the deviation
            # vectors stay normalized but not orthogonal
            q_buffer[:, :] = dv
            qr_inplace_log_diagonal(q_buffer, log_diagonal)
            gali_val = np.exp(np.sum(log_diagonal))
        elif method == "QR_HH":
            _, R = np.linalg.qr(dv)
            gali_val = np.exp(np.sum(np.log(np.abs(np.diag(R)))))
        else:
            raise ValueError("method must be 'DET', 'QR', or 'QR_HH'")

        if return_history and (sample_steps is None or at_sample):
            history[count, 0] = time
            history[count, 1] = gali_val
            count += 1

        if gali_val < threshold:
            break

    if return_history:
        return history[:count], q.copy(), p.copy()

    result = np.zeros((1, 2), dtype=np.float64)
    result[0, 0] = time
    result[0, 1] = gali_val
    return result, q.copy(), p.copy()
