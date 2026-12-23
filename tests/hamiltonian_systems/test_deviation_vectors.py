"""
Initial deviation vectors chosen by the user in lyapunov, SALI, LDI, and GALI
of Hamiltonian systems.

The indicators are compared with their definitions applied to the exact
solutions of quadratic Hamiltonians.
"""

import numpy as np
import pytest
from numba import njit

from pynamicalsys import HamiltonianSystem as HS

INTEGRATORS = ["vv2", "svy4", "imp"]
Q = [0.0, 0.1]
P = [0.3, 0.0]
VECTORS = np.array([[1.0, 2.0], [-3.0, 1.0]])
VECTORS_4D = np.array([[1.0, 2.0, 0.0, 0.0], [0.0, 1.0, -1.0, 3.0]])


# H = p**2 / 2 + k q**2 / 2


@njit
def grad_T(p, parameters):
    return p.copy()


@njit
def grad_V(q, parameters):
    return parameters[0] * q


@njit
def hess_T(p, parameters):
    return np.eye(len(p))


@njit
def hess_V(q, parameters):
    return parameters[0] * np.eye(len(q))


@njit
def eom(q, p, parameters):
    return p.copy(), -parameters[0] * q


@njit
def hess_H(q, p, parameters):
    return np.array([[parameters[0], 0.0], [0.0, 1.0]])


def quadratic(k, integrator):
    functions = (
        dict(eom=eom, hess_H=hess_H)
        if integrator == "imp"
        else dict(grad_T=grad_T, grad_V=grad_V, hess_T=hess_T, hess_V=hess_V)
    )
    hs = HS(degrees_of_freedom=1, parameters=[k], **functions)
    hs.integrator(integrator, time_step=0.01)
    return hs


def compute(hs, method, **options):
    arguments = {"lyapunov": (None, 2), "LDI": (2,), "GALI": (2,)}
    return getattr(hs, method)(Q, P, 2.0, *arguments.get(method, ()), **options)


METHODS = ["lyapunov", "SALI", "LDI", "GALI"]


@pytest.mark.parametrize("integrator", INTEGRATORS)
def test_alignment_indices_follow_the_definition(integrator):
    # Free particle: v(t) = (vq + t vp, vp)
    hs = quadratic(0.0, integrator)
    options = dict(return_history=True, deviation_vectors=VECTORS)
    time, sali = hs.SALI([0.1], [0.2], 5.0, **options).T
    _, ldi = hs.LDI([0.1], [0.2], 5.0, 2, **options).T
    _, gali = hs.GALI([0.1], [0.2], 5.0, 2, **options).T

    v = np.array([[x + time * y, np.full(time.size, y)] for x, y in VECTORS])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    expected = np.minimum(
        np.linalg.norm(v[0] + v[1], axis=0), np.linalg.norm(v[0] - v[1], axis=0)
    )
    volume = np.abs(v[0, 0] * v[1, 1] - v[0, 1] * v[1, 0])
    np.testing.assert_allclose(sali, expected, rtol=1e-9)
    np.testing.assert_allclose(ldi, volume, rtol=1e-9)
    np.testing.assert_allclose(gali, volume, rtol=1e-9)


@pytest.mark.parametrize("integrator", INTEGRATORS)
@pytest.mark.parametrize("method", ["QR", "QR_HH"])
def test_lyapunov_starts_from_the_first_vector(integrator, method):
    # Saddle with the unstable direction (1, 1) and the stable one (1, -1).
    hs = quadratic(-1.0, integrator)
    options = dict(method=method)
    for vectors, rate in (([1, 1], 1.0), ([[1, -1]], -1.0)):
        exponent = hs.lyapunov(
            [0.0], [0.0], 3.0, num_exponents=1, deviation_vectors=vectors, **options
        )
        assert exponent == pytest.approx(rate, abs=1e-4)

    # The second vector is orthogonalized to the first one.
    spectrum = hs.lyapunov(
        [0.0], [0.0], 3.0, deviation_vectors=[[1, -1], [1, 0]], **options
    )
    np.testing.assert_allclose(spectrum, [-1.0, 1.0], atol=1e-4)


@pytest.mark.parametrize("integrator", INTEGRATORS)
@pytest.mark.parametrize("method", METHODS)
def test_seed_has_no_effect_and_the_input_is_kept(method, integrator):
    hs = HS(model="henon heiles")
    hs.integrator(integrator)
    vectors = VECTORS_4D.copy()
    result = compute(hs, method, deviation_vectors=vectors)
    np.testing.assert_array_equal(vectors, VECTORS_4D)
    np.testing.assert_array_equal(
        compute(hs, method, deviation_vectors=vectors, seed=7), result
    )
    assert np.any(compute(hs, method) != result)


@pytest.mark.parametrize("method", METHODS)
def test_invalid_vectors(method):
    hs = HS(model="henon heiles")
    with pytest.raises(ValueError, match="shape"):
        compute(hs, method, deviation_vectors=VECTORS)
    with pytest.raises(ValueError, match="independent"):
        compute(hs, method, deviation_vectors=np.ones((2, 4)))
    with pytest.raises(TypeError, match="deviation_vectors"):
        compute(hs, method, deviation_vectors="ab")
