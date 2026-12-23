"""
Initial deviation vectors chosen by the user in lyapunov, finite_time_lyapunov,
SALI, LDI, and GALI of discrete systems.

The indicators are compared with their definitions applied to the vectors
evolved with NumPy in linear maps.
"""

import numpy as np
import pytest
from numba import njit

from pynamicalsys import Billiard
from pynamicalsys import DiscreteDynamicalSystem as DDS
from pynamicalsys import NonAutonomousDiscreteDynamicalSystem as NDDS

U = [0.05, 0.05]
SHEAR = np.array([[1.0, 1.0], [0.0, 1.0]])
HYPERBOLIC = np.array([[2.0, 0.0], [0.0, 0.5]])
VECTORS = np.array([[1.0, 2.0], [-3.0, 1.0]])


@njit
def linear_map(u, parameters):
    a, b, c, d = parameters
    return np.array([a * u[0] + b * u[1], c * u[0] + d * u[1]])


@njit
def linear_map_jacobian(u, parameters, *args):
    a, b, c, d = parameters
    return np.array([[a, b], [c, d]])


def linear(matrix):
    return DDS(
        mapping=linear_map,
        jacobian=linear_map_jacobian,
        system_dimension=2,
        parameters=np.ravel(matrix),
    )


def standard_map():
    ds = DDS(model="standard map")
    ds.set_parameters([1.5])
    return ds


def alignment(v):
    # SALI, and LDI = GALI, of the vectors in the columns of `v`.
    v = v / np.linalg.norm(v, axis=0)
    sali = min(np.linalg.norm(v[:, 0] + v[:, 1]), np.linalg.norm(v[:, 0] - v[:, 1]))
    return sali, np.sqrt(np.linalg.det(v.T @ v))


def compute(ds, name, u=U, total_time=20, **options):
    arguments = {"finite_time_lyapunov": (10,), "LDI": (2,), "GALI": (2,)}
    return getattr(ds, name)(u, total_time, *arguments.get(name, ()), **options)


METHODS = ["lyapunov", "finite_time_lyapunov", "SALI", "LDI", "GALI"]


def test_alignment_indices_follow_the_definition():
    # The rows of VECTORS are not orthogonal, and only their norms change.
    expected = []
    v = VECTORS.T
    for _ in range(30):
        v = SHEAR @ v
        expected.append(alignment(v))
    sali, volume = np.array(expected).T

    ds = linear(SHEAR)
    options = dict(return_history=True, deviation_vectors=VECTORS)
    np.testing.assert_allclose(ds.SALI(U, 30, **options), sali, rtol=1e-10)
    np.testing.assert_allclose(ds.LDI(U, 30, 2, **options), volume, rtol=1e-10)
    for method in ("DET", "QR", "QR_HH"):
        gali = ds.GALI(U, 30, 2, method=method, **options)
        np.testing.assert_allclose(gali, volume, rtol=1e-10)


@pytest.mark.parametrize("method", ["QR", "QR_HH"])
def test_lyapunov_starts_from_the_first_vector(method):
    ds = linear(HYPERBOLIC)
    rate = np.log(2.0)
    for vectors, sign in (([1, 0], 1), ([[0, 1]], -1)):
        options = dict(num_exponents=1, method=method, deviation_vectors=vectors)
        assert ds.lyapunov([0.0, 0.0], 20, **options) == pytest.approx(sign * rate)
        windows = ds.finite_time_lyapunov([0.0, 0.0], 20, 5, **options)
        np.testing.assert_allclose(windows, np.full((4, 1), sign * rate))

    # The second vector is orthogonalized to the first one.
    spectrum = ds.lyapunov(
        [0.0, 0.0], 20, method=method, deviation_vectors=[[0, 1], [1, 5]]
    )
    np.testing.assert_allclose(spectrum, [-rate, rate], atol=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_seed_has_no_effect_and_the_input_is_kept(method):
    ds = standard_map()
    vectors = VECTORS.copy()
    result = compute(ds, method, deviation_vectors=vectors)
    np.testing.assert_array_equal(vectors, VECTORS)
    np.testing.assert_array_equal(
        compute(ds, method, deviation_vectors=vectors, seed=7), result
    )
    assert np.any(compute(ds, method) != result)
    # Only the directions matter.
    scaled = VECTORS * [[2.0], [0.1]]
    np.testing.assert_allclose(compute(ds, method, deviation_vectors=scaled), result)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "vectors, error, message",
    [
        ([1.0, 0.0], ValueError, "shape"),
        ([[1.0, 0.0]], ValueError, "shape"),
        ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], ValueError, "shape"),
        ([[1.0, 0.0], [0.0, 0.0]], ValueError, "zero"),
        ([[1.0, 2.0], [-2.0, -4.0]], ValueError, "independent"),
        ([[1.0, 0.0], [np.nan, 1.0]], ValueError, "finite"),
        ("ab", TypeError, "deviation_vectors"),
        ([[1.0, 0.0], [1.0]], TypeError, "deviation_vectors"),
    ],
)
def test_invalid_vectors(method, vectors, error, message):
    with pytest.raises(error, match=message):
        compute(standard_map(), method, deviation_vectors=vectors)


@pytest.mark.parametrize("method", ["lyapunov", "finite_time_lyapunov"])
def test_eckmann_ruelle_does_not_accept_them(method):
    with pytest.raises(ValueError, match="ER"):
        compute(standard_map(), method, method="ER", deviation_vectors=VECTORS)


def test_one_dimensional_map():
    ds = DDS(model="logistic map")
    ds.set_parameters([4.0])
    assert ds.lyapunov(0.2, 100, deviation_vectors=[-3.0]) == ds.lyapunov(0.2, 100)


def test_more_dimensions_than_vectors():
    ds = DDS(model="4d symplectic map")
    ds.set_parameters([0.5, 0.1, 0.001])
    u = [0.5, 0.1, 0.3, 0.2]
    options = dict(return_history=True)
    subset = ds.GALI(u, 50, 2, deviation_vectors=np.eye(4)[:2], **options)
    np.testing.assert_allclose(
        subset, ds.LDI(u, 50, 2, deviation_vectors=np.eye(4)[:2], **options), rtol=1e-8
    )
    assert ds.lyapunov(u, 50, num_exponents=3, deviation_vectors=np.eye(4)[1:]).shape == (3,)


@pytest.mark.parametrize("method", METHODS)
def test_billiard(method):
    billiard = Billiard("oval", solver="md", parameters=[0.1, 2.0])
    state = [0.5, 1.0]
    result = compute(billiard, method, u=state, deviation_vectors=np.eye(2))
    assert np.all(np.isfinite(result))
    assert np.any(result != compute(billiard, method, u=state))


@njit
def standard_with_time(n, u, parameters):
    y = u[1] + parameters[0] * np.sin(2 * np.pi * u[0]) / (2 * np.pi)
    return np.array([(u[0] + y) % 1.0, y % 1.0])


@njit
def standard_with_time_jacobian(n, u, parameters):
    c = parameters[0] * np.cos(2 * np.pi * u[0])
    return np.array([[1.0 + c, 1.0], [c, 1.0]])


@pytest.mark.parametrize("method", METHODS)
def test_non_autonomous(method):
    # The vectors have the coordinates of the map, without the time.
    system = NDDS(
        standard_with_time,
        system_dimension=2,
        jacobian=standard_with_time_jacobian,
        parameters=[1.5],
    )
    np.testing.assert_allclose(
        compute(system, method, deviation_vectors=VECTORS),
        compute(standard_map(), method, deviation_vectors=VECTORS),
        rtol=1e-8,
    )
