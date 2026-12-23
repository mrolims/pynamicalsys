"""
MEGNO of discrete systems and its time average.

They are compared with exact values of linear maps, with the Fast Lyapunov
Indicator, to which they are related by a sum by parts, and with their limits
for quasiperiodic and chaotic trajectories.
"""

import numpy as np
import pytest
from numba import njit

from pynamicalsys import Billiard
from pynamicalsys import DiscreteDynamicalSystem as DDS
from pynamicalsys import NonAutonomousDiscreteDynamicalSystem as NDDS

NORMS = ["euclidean", "manhattan", "supremum"]
U = [0.05, 0.05]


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


def standard_map(k=1.5):
    ds = DDS(model="standard map")
    ds.set_parameters([k])
    return ds


def from_fli(fli):
    # Sum by parts of (2 / n) sum_k k (F_k - F_(k - 1)), with F_0 = 0.
    n = np.arange(1, fli.size + 1)
    previous = np.concatenate(([0.0], fli[:-1]))
    megno = 2.0 * (fli - np.cumsum(previous) / n)
    return np.column_stack((megno, np.cumsum(megno) / n))


@pytest.mark.parametrize("factor", [2.0, 0.5])
def test_constant_growth(factor):
    # Y = log(g) (n + 1) and mean_Y = log(g) (n + 3) / 2, although the norm
    # leaves the range of the floats.
    n = np.arange(1, 5001)
    megno = linear([[factor, 0.0], [0.0, factor]]).MEGNO(
        [0.0, 0.0], 5000, return_history=True
    )
    expected = np.log(factor) * np.column_stack((n + 1, (n + 3) / 2))
    np.testing.assert_allclose(megno, expected, rtol=1e-12)


def test_shear_map_tends_to_two():
    megno, mean = linear([[1.0, 1.0], [0.0, 1.0]]).MEGNO(
        U, 100_000, deviation_vector=[0.0, 1.0]
    )
    assert megno == pytest.approx(2.0, abs=1e-3)
    assert mean == pytest.approx(2.0, abs=2e-3)


def test_rotation_gives_zero():
    c, s = np.cos(1.0), np.sin(1.0)
    megno = linear([[c, -s], [s, c]]).MEGNO(U, 1000, return_history=True)
    np.testing.assert_allclose(megno, 0.0, atol=1e-12)


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("u", [U, [0.5, 0.25]], ids=["chaotic", "regular"])
def test_relation_to_fli(norm, u):
    ds = standard_map()
    options = dict(return_history=True, norm=norm, deviation_vector=[0.3, -0.7])
    expected = from_fli(ds.FLI(u, 1000, **options))
    np.testing.assert_allclose(ds.MEGNO(u, 1000, **options), expected, atol=1e-9)


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("u", [[0.5, 0.2], [0.5, 0.62]], ids=["island", "rotational"])
def test_quasiperiodic_average_tends_to_two(norm, u):
    _, mean = standard_map(0.9).MEGNO(u, 100_000, norm=norm)
    assert mean == pytest.approx(2.0, abs=0.02)


def test_chaotic_growth_rate():
    ds = standard_map(5.0)
    total_time = 100_000
    exponent = ds.lyapunov(U, total_time, num_exponents=1)
    megno, mean = ds.MEGNO(U, total_time)
    assert megno / total_time == pytest.approx(exponent, rel=0.02)
    assert 2 * mean / total_time == pytest.approx(exponent, rel=0.02)


def test_one_dimensional_map():
    ds = DDS(model="logistic map")
    ds.set_parameters([4.0])
    megno = ds.MEGNO(0.2, 1000, return_history=True)
    np.testing.assert_allclose(
        megno, from_fli(ds.FLI(0.2, 1000, return_history=True)), rtol=1e-9
    )


def test_superstable_orbit_gives_minus_infinity():
    ds = DDS(model="logistic map")
    ds.set_parameters([2.0])
    megno = ds.MEGNO(0.5, 10, return_history=True)
    np.testing.assert_array_equal(megno, np.full((10, 2), -np.inf))


def test_transient_and_sample_times():
    ds = standard_map()
    options = dict(deviation_vector=[1.0, 0.0], return_history=True)
    full, last = ds.MEGNO(U, 500, transient_time=100, return_last_state=True, **options)
    assert full.shape == (400, 2)
    np.testing.assert_array_equal(last, ds.trajectory(U, 500)[-1])

    # The deviation vector starts at the end of the transient.
    start = ds.trajectory(U, 100)[-1]
    np.testing.assert_array_equal(full, ds.MEGNO(start, 400, **options))

    # The time average uses every iteration, not only the sampled ones.
    sampled = ds.MEGNO(
        U, 500, transient_time=100, sample_times=[300, 101, 500, 300], **options
    )
    np.testing.assert_array_equal(sampled, full[[0, 199, 399]])

    final = ds.MEGNO(U, 500, transient_time=100, deviation_vector=[1, 0])
    assert final.shape == (2,)
    np.testing.assert_array_equal(final, full[-1])

    with pytest.raises(ValueError, match="sample_times"):
        ds.MEGNO(U, 500, transient_time=100, sample_times=[100], **options)
    with pytest.warns(UserWarning, match="sample_times"):
        ds.MEGNO(U, 500, sample_times=[100])


def test_deviation_vector():
    ds = standard_map()
    reference = ds.MEGNO(U, 50, deviation_vector=[1.0, 0.0])
    # Only the direction matters, and it replaces the seed.
    np.testing.assert_allclose(ds.MEGNO(U, 50, deviation_vector=[-4, 0]), reference)
    np.testing.assert_array_equal(
        ds.MEGNO(U, 50, deviation_vector=[1, 0], seed=7), reference
    )
    assert np.all(ds.MEGNO(U, 50, seed=1) != ds.MEGNO(U, 50, seed=2))


@pytest.mark.parametrize(
    "options, error, message",
    [
        ({"norm": "max"}, ValueError, "norm"),
        ({"norm": 2}, TypeError, "norm"),
        ({"deviation_vector": [0.0, 0.0]}, ValueError, "zero"),
        ({"deviation_vector": [1.0, 0.0, 0.0]}, ValueError, "shape"),
        ({"seed": 1.5}, TypeError, "seed"),
        ({"seed": -1}, ValueError, "seed"),
    ],
)
def test_invalid_options(options, error, message):
    with pytest.raises(error, match=message):
        standard_map().MEGNO(U, 10, **options)


def test_billiard():
    # An oval without deformation is a circle, whose deviation vectors grow
    # linearly.
    billiard = Billiard("oval", solver="circle", parameters=[0.0, 1])
    _, mean = billiard.MEGNO([0.5, 1.0], 20_000)
    assert mean == pytest.approx(2.0, abs=0.02)


@njit
def standard_with_time(n, u, parameters):
    y = u[1] + parameters[0] * np.sin(2 * np.pi * u[0]) / (2 * np.pi)
    return np.array([(u[0] + y) % 1.0, y % 1.0])


@njit
def standard_with_time_jacobian(n, u, parameters):
    c = parameters[0] * np.cos(2 * np.pi * u[0])
    return np.array([[1.0 + c, 1.0], [c, 1.0]])


@pytest.mark.parametrize("deviation_vector", [None, [1.0, 0.0]])
def test_non_autonomous(deviation_vector):
    # A map that ignores the time must give the autonomous values.
    system = NDDS(
        standard_with_time,
        system_dimension=2,
        jacobian=standard_with_time_jacobian,
        parameters=[1.5],
        initial_time=4,
    )
    options = dict(
        deviation_vector=deviation_vector, return_history=True, return_last_state=True
    )
    megno, last = system.MEGNO(U, 200, **options)
    expected, expected_last = standard_map().MEGNO(U, 200, **options)
    np.testing.assert_allclose(megno, expected, rtol=1e-7)
    np.testing.assert_allclose(last, expected_last, atol=1e-9)
