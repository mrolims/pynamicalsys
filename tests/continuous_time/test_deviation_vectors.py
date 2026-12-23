"""
Initial deviation vectors chosen by the user in lyapunov, SALI, LDI, and GALI
of continuous systems.

The indicators are compared with their definitions applied to the exact
solutions of linear flows.
"""

import numpy as np
import pytest
from numba import njit

from pynamicalsys import ContinuousDynamicalSystem as CDS

U = [1.0, 1.0, 1.0]
VECTORS = np.array([[1.0, 2.0], [-3.0, 1.0]])
VECTORS_3D = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, -1.0], [1.0, 0.0, 1.0]])


@njit
def linear_flow(time, u, parameters):
    a, b, c, d = parameters
    return np.array([a * u[0] + b * u[1], c * u[0] + d * u[1]])


@njit
def linear_flow_jacobian(time, u, parameters):
    a, b, c, d = parameters
    return np.array([[a, b], [c, d]])


def linear(matrix):
    ds = CDS(
        equations_of_motion=linear_flow,
        jacobian=linear_flow_jacobian,
        system_dimension=2,
        parameters=np.ravel(matrix).astype(np.float64),
    )
    ds.integrator("rk4", time_step=0.01)
    return ds


def lorenz():
    ds = CDS(model="lorenz system")
    ds.set_parameters([10.0, 28.0, 8.0 / 3.0])
    ds.integrator("rk4", time_step=0.01)
    return ds


def compute(ds, method, **options):
    arguments = {"LDI": (3,), "GALI": (3,)}
    return getattr(ds, method)(U, 2.0, *arguments.get(method, ()), **options)


METHODS = ["lyapunov", "SALI", "LDI", "GALI"]


def vectors_for(method):
    return VECTORS_3D[:2] if method == "SALI" else VECTORS_3D


def test_alignment_indices_follow_the_definition():
    # v(t) = (v1 + t v2, v2)
    ds = linear([[0.0, 1.0], [0.0, 0.0]])
    options = dict(return_history=True, deviation_vectors=VECTORS)
    time, sali = ds.SALI([0.1, 0.2], 5.0, **options).T
    _, ldi = ds.LDI([0.1, 0.2], 5.0, 2, **options).T
    _, gali = ds.GALI([0.1, 0.2], 5.0, 2, **options).T

    v = np.array([[x + time * y, np.full(time.size, y)] for x, y in VECTORS])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    expected = np.minimum(
        np.linalg.norm(v[0] + v[1], axis=0), np.linalg.norm(v[0] - v[1], axis=0)
    )
    volume = np.abs(v[0, 0] * v[1, 1] - v[0, 1] * v[1, 0])
    np.testing.assert_allclose(sali, expected, rtol=1e-9)
    np.testing.assert_allclose(ldi, volume, rtol=1e-9)
    np.testing.assert_allclose(gali, volume, rtol=1e-9)


@pytest.mark.parametrize("method", ["QR", "QR_HH"])
def test_lyapunov_starts_from_the_first_vector(method):
    ds = linear([[1.0, 0.0], [0.0, -1.0]])
    for vectors, rate in (([1, 0], 1.0), ([[0, 1]], -1.0)):
        exponent = ds.lyapunov(
            [0.0, 0.0], 5.0, num_exponents=1, method=method, deviation_vectors=vectors
        )
        assert exponent == pytest.approx(rate, abs=1e-8)

    # The second vector is orthogonalized to the first one.
    spectrum = ds.lyapunov(
        [0.0, 0.0], 5.0, method=method, deviation_vectors=[[0, 1], [1, 5]]
    )
    np.testing.assert_allclose(spectrum, [-1.0, 1.0], atol=1e-8)


@pytest.mark.parametrize("method", METHODS)
def test_seed_has_no_effect_and_the_input_is_kept(method):
    ds = lorenz()
    vectors = vectors_for(method).copy()
    result = compute(ds, method, deviation_vectors=vectors)
    np.testing.assert_array_equal(vectors, vectors_for(method))
    np.testing.assert_array_equal(
        compute(ds, method, deviation_vectors=vectors, seed=7), result
    )
    assert np.any(compute(ds, method) != result)


@pytest.mark.parametrize("method", METHODS)
def test_invalid_vectors(method):
    ds = lorenz()
    vectors = vectors_for(method)
    with pytest.raises(ValueError, match="shape"):
        compute(ds, method, deviation_vectors=vectors[:1])
    with pytest.raises(ValueError, match="independent"):
        compute(ds, method, deviation_vectors=np.ones_like(vectors))
    with pytest.raises(TypeError, match="deviation_vectors"):
        compute(ds, method, deviation_vectors="ab")
