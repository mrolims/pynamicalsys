"""
The Fast Lyapunov Indicator of discrete systems, log(||v(t)|| / ||v(0)||).

It is compared with exact solutions of linear maps, with a direct product of
Jacobians, with the largest Lyapunov exponent, and with the values published
by Lega, Guzzo, and Froeschlé (2016) for the standard map.
"""

import numpy as np
import pytest
from numba import njit

from pynamicalsys import Billiard
from pynamicalsys import DiscreteDynamicalSystem as DDS
from pynamicalsys import NonAutonomousDiscreteDynamicalSystem as NDDS

NORMS = {"euclidean": 2, "manhattan": 1, "supremum": np.inf}
U = [0.05, 0.05]


@njit
def linear_map(u, parameters):
    a, b, c, d = parameters
    return np.array([a * u[0] + b * u[1], c * u[0] + d * u[1]])


@njit
def linear_map_jacobian(u, parameters, *args):
    a, b, c, d = parameters
    return np.array([[a, b], [c, d]])


@njit
def lega_map(u, parameters):
    # The standard map in the form used by Lega, Guzzo, and Froeschlé (2016).
    action, angle = u
    return np.array(
        [action + parameters[0] * np.sin(angle + action), angle + action]
    )


@njit
def lega_map_jacobian(u, parameters, *args):
    c = parameters[0] * np.cos(u[0] + u[1])
    return np.array([[1.0 + c, c], [1.0, 1.0]])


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


@pytest.mark.parametrize("norm, order", NORMS.items())
def test_shear_map(norm, order):
    # v(n) = (v1 + n v2, v2)
    n = np.arange(1, 501)
    v = np.array([1.0, 2.0])
    vectors = np.array([v[0] + n * v[1], np.full(n.size, v[1])])
    expected = np.log(np.linalg.norm(vectors, ord=order, axis=0))
    expected -= np.log(np.linalg.norm(v, ord=order))

    fli = linear([[1.0, 1.0], [0.0, 1.0]]).FLI(
        U, 500, return_history=True, norm=norm, deviation_vector=v
    )

    np.testing.assert_allclose(fli, expected, rtol=0, atol=1e-12)


def test_hyperbolic_map_grows_linearly_without_overflow():
    # ||v(n)|| = 2**n, far beyond the largest float.
    fli = linear([[2.0, 0.0], [0.0, 0.5]]).FLI(
        [0.0, 0.0], 5000, return_history=True, deviation_vector=[1, 0], log_base=2
    )
    np.testing.assert_allclose(fli, np.arange(1, 5001), rtol=1e-12)


def test_rotation_does_not_grow():
    c, s = np.cos(1.0), np.sin(1.0)
    fli = linear([[c, -s], [s, c]]).FLI(U, 1000, return_history=True)
    np.testing.assert_allclose(fli, 0.0, atol=1e-12)


@pytest.mark.parametrize("norm, order", NORMS.items())
def test_matches_product_of_jacobians(norm, order):
    ds = standard_map()
    v0 = np.array([0.3, -0.7])
    states = np.vstack([U, ds.trajectory(U, 59)])
    v = v0.copy()
    expected = []
    for x, _ in states:
        c = 1.5 * np.cos(2 * np.pi * x)
        v = np.array([[1 + c, 1.0], [c, 1.0]]) @ v
        expected.append(np.log(np.linalg.norm(v, order) / np.linalg.norm(v0, order)))

    fli = ds.FLI(U, 60, return_history=True, norm=norm, deviation_vector=v0)

    np.testing.assert_allclose(fli, expected, rtol=1e-10)


@pytest.mark.parametrize(
    "u, published", [([0.0, 1.5], 2.0), ([1.5, 0.0], 3.0)], ids=["libration", "circulation"]
)
def test_published_values(u, published):
    # Figure 2.3 of Lega, Guzzo, and Froeschlé (2016): supremum over time of
    # the base-10 logarithm at t = 1000, read from the plot.
    ds = DDS(
        mapping=lega_map,
        jacobian=lega_map_jacobian,
        system_dimension=2,
        parameters=[0.3],
    )
    history = ds.FLI(
        u, 1000, return_history=True, deviation_vector=[1.0, 0.0], log_base=10
    )
    assert history.max() == pytest.approx(published, abs=0.05)


def test_divided_by_time_approaches_the_largest_exponent():
    ds = standard_map()
    total_time = 100_000
    exponent = ds.lyapunov(U, total_time, num_exponents=1)
    # Both follow the same orbit, so they differ only by the alignment of the
    # deviation vectors, which is a constant divided by the time.
    assert ds.FLI(U, total_time) / total_time == pytest.approx(exponent, abs=1e-4)


def test_one_dimensional_map():
    ds = DDS(model="logistic map")
    ds.set_parameters([4.0])
    exponent = ds.lyapunov(0.2, 1000)
    assert ds.FLI(0.2, 1000) == pytest.approx(1000 * exponent, rel=1e-12)
    assert ds.FLI(0.2, 1000, deviation_vector=-3.0) == ds.FLI(0.2, 1000)


def test_superstable_orbit_gives_minus_infinity():
    ds = DDS(model="logistic map")
    ds.set_parameters([2.0])
    assert ds.FLI(0.5, 10) == -np.inf


def test_transient_and_sample_times():
    ds = standard_map()
    options = dict(deviation_vector=[1.0, 0.0], return_history=True)
    full, last = ds.FLI(U, 500, transient_time=100, return_last_state=True, **options)
    assert full.shape == (400,)
    np.testing.assert_array_equal(last, ds.trajectory(U, 500)[-1])

    # The deviation vector starts at the end of the transient.
    start = ds.trajectory(U, 100)[-1]
    np.testing.assert_array_equal(full, ds.FLI(start, 400, **options))

    sampled = ds.FLI(U, 500, transient_time=100, sample_times=[300, 101, 500, 300], **options)
    np.testing.assert_array_equal(sampled, full[[0, 199, 399]])
    assert ds.FLI(U, 500, transient_time=100, deviation_vector=[1, 0]) == full[-1]

    with pytest.raises(ValueError, match="sample_times"):
        ds.FLI(U, 500, transient_time=100, sample_times=[100], **options)
    with pytest.warns(UserWarning, match="sample_times"):
        ds.FLI(U, 500, sample_times=[100])


def test_deviation_vector():
    ds = standard_map()
    v = np.array([1.0, 0.0])
    reference = ds.FLI(U, 50, deviation_vector=v)
    # Only the direction matters, and it replaces the seed.
    assert ds.FLI(U, 50, deviation_vector=[-4, 0]) == pytest.approx(reference, rel=1e-12)
    assert ds.FLI(U, 50, deviation_vector=v, seed=7) == reference
    np.testing.assert_array_equal(v, [1.0, 0.0])
    assert ds.FLI(U, 50, seed=1) != ds.FLI(U, 50, seed=2)


@pytest.mark.parametrize(
    "options, error, message",
    [
        ({"norm": "max"}, ValueError, "norm"),
        ({"norm": 2}, TypeError, "norm"),
        ({"deviation_vector": [0.0, 0.0]}, ValueError, "zero"),
        ({"deviation_vector": [1.0, 0.0, 0.0]}, ValueError, "shape"),
        ({"deviation_vector": [[1.0, 0.0]]}, ValueError, "shape"),
        ({"deviation_vector": [np.nan, 0.0]}, ValueError, "finite"),
        ({"deviation_vector": "ab"}, TypeError, "deviation_vector"),
        ({"log_base": 1}, ValueError, "base 1"),
        ({"log_base": -2.0}, ValueError, "log_base"),
        ({"seed": 1.5}, TypeError, "seed"),
        ({"seed": -1}, ValueError, "seed"),
    ],
)
def test_invalid_options(options, error, message):
    with pytest.raises(error, match=message):
        standard_map().FLI(U, 10, **options)


def test_norm_name_ignores_case():
    ds = standard_map()
    assert ds.FLI(U, 10, norm="Manhattan") == ds.FLI(U, 10, norm="manhattan")


def test_billiard():
    billiard = Billiard("oval", solver="md", parameters=[0.1, 2.0])
    state = [0.5, 1.0]
    total_time = 2000
    fli = billiard.FLI(state, total_time)
    exponent = billiard.lyapunov(state, total_time, num_exponents=1)
    assert np.isfinite(fli)
    assert fli / total_time == pytest.approx(exponent, abs=1e-2)


@njit
def standard_with_time(n, u, parameters):
    y = u[1] + parameters[0] * np.sin(2 * np.pi * u[0]) / (2 * np.pi)
    return np.array([(u[0] + y) % 1.0, y % 1.0])


@njit
def standard_with_time_jacobian(n, u, parameters):
    c = parameters[0] * np.cos(2 * np.pi * u[0])
    return np.array([[1.0 + c, 1.0], [c, 1.0]])


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("deviation_vector", [None, [1.0, 0.0]])
def test_non_autonomous(norm, deviation_vector):
    # A map that ignores the time must give the autonomous values.
    system = NDDS(
        standard_with_time,
        system_dimension=2,
        jacobian=standard_with_time_jacobian,
        parameters=[1.5],
        initial_time=4,
    )
    options = dict(
        norm=norm,
        deviation_vector=deviation_vector,
        return_history=True,
        return_last_state=True,
    )
    fli, last = system.FLI(U, 200, **options)
    expected, expected_last = standard_map().FLI(U, 200, **options)
    np.testing.assert_allclose(fli, expected, rtol=1e-9)
    np.testing.assert_allclose(last, expected_last, atol=1e-9)
