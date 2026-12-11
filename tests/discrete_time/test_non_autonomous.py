"""
NonAutonomousDiscreteDynamicalSystem: maps u_{n+1} = F(n, u_n; parameters).

A map that ignores n must give exactly what DiscreteDynamicalSystem gives for
the same autonomous map. A map that depends on n is checked against a plain
Python loop that starts at iteration initial_time.
"""

import numpy as np
import pytest
from numba import njit

from pynamicalsys import DiscreteDynamicalSystem as DDS
from pynamicalsys import NonAutonomousDiscreteDynamicalSystem as NADDS

ENSEMBLE = np.random.default_rng(5).uniform(-0.1, 0.1, size=(3, 2))


@njit
def henon(n, u, parameters):
    a, b = parameters
    return np.array([1.0 - a * u[0] ** 2 + u[1], b * u[0]])


@njit
def kicked_standard(n, u, parameters):
    k, eps = parameters
    k_n = k * (1.0 + eps * np.cos(0.3 * n))
    y = u[1] + k_n * np.sin(2 * np.pi * u[0]) / (2 * np.pi)
    return np.array([(u[0] + y) % 1.0, y % 1.0])


def kicked_standard_loop(u, k, eps, n0, total_time):
    u = np.array(u, dtype=np.float64)
    rows = []
    for n in range(n0, n0 + total_time):
        u = kicked_standard.py_func(n, u, np.array([k, eps]))
        rows.append(u)
    return np.array(rows)


@njit
def modulated_logistic(n, u, parameters):
    r = parameters[0] * (1.0 + 0.02 * np.cos(2 * np.pi * n / 7))
    return np.array([r * u[0] * (1.0 - u[0])])


@pytest.fixture
def henon_pair():
    return NADDS(henon, 2, parameters=[1.4, 0.3]), DDS(model="henon map")


def test_map_that_ignores_n_matches_the_autonomous_trajectory(henon_pair):
    system, reference = henon_pair
    reference.set_parameters([1.4, 0.3])
    np.testing.assert_array_equal(
        system.trajectory([0.1, 0.1], 500, transient_time=100),
        reference.trajectory([0.1, 0.1], 500, transient_time=100),
    )
    for concatenate in (False, True):
        np.testing.assert_array_equal(
            system.trajectory(ENSEMBLE, 200, concatenate=concatenate),
            reference.trajectory(ENSEMBLE, 200, concatenate=concatenate),
        )
    np.testing.assert_array_equal(system.step(ENSEMBLE), reference.step(ENSEMBLE))


def test_map_that_ignores_n_matches_the_autonomous_bifurcation_diagram(henon_pair):
    system, reference = henon_pair
    for continuation in (False, True):
        expected = reference.bifurcation_diagram(
            [0.1, 0.1],
            0,
            (1.0, 1.4, 20),
            300,
            parameters=[0.3],
            transient_time=200,
            continuation=continuation,
            return_last_state=True,
        )
        result = system.bifurcation_diagram(
            [0.1, 0.1],
            0,
            (1.0, 1.4, 20),
            300,
            parameters=[0.3],
            transient_time=200,
            continuation=continuation,
            return_last_state=True,
        )
        for got, want in zip(result, expected):
            np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("initial_time", [0, 7, -3])
def test_trajectory_follows_the_iteration_number(initial_time):
    system = NADDS(kicked_standard, 2, parameters=[0.9, 0.5])
    system.set_initial_time(initial_time)
    expected = kicked_standard_loop([0.2, 0.5], 0.9, 0.5, initial_time, 300)

    np.testing.assert_allclose(system.trajectory([0.2, 0.5], 300), expected)
    np.testing.assert_allclose(
        system.trajectory([0.2, 0.5], 300, transient_time=100), expected[100:]
    )
    np.testing.assert_allclose(
        system.trajectory([0.2, 0.5], 300, sample_times=[1, 50, 300]),
        expected[[0, 49, 299]],
    )
    np.testing.assert_allclose(system.step([0.2, 0.5]), expected[0])

    trajectories = system.trajectory(ENSEMBLE % 1.0, 100, concatenate=False)
    for i, u0 in enumerate(ENSEMBLE % 1.0):
        np.testing.assert_allclose(
            trajectories[i], kicked_standard_loop(u0, 0.9, 0.5, initial_time, 100)
        )


def test_initial_time_in_the_constructor():
    system = NADDS(kicked_standard, 2, parameters=[0.9, 0.5], initial_time=4)
    assert system.get_initial_time() == 4
    np.testing.assert_allclose(
        system.trajectory([0.2, 0.5], 50),
        kicked_standard_loop([0.2, 0.5], 0.9, 0.5, 4, 50),
    )


def test_one_dimensional_map_has_the_shapes_of_the_base_class():
    system = NADDS(modulated_logistic, 1, parameters=[3.7])
    reference = DDS(model="logistic map")
    reference.set_parameters([3.7])
    ensemble = np.array([[0.1], [0.2], [0.3]])

    assert system.trajectory(0.2, 50).shape == reference.trajectory(0.2, 50).shape
    for concatenate in (False, True):
        assert (
            system.trajectory(ensemble, 50, concatenate=concatenate).shape
            == reference.trajectory(ensemble, 50, concatenate=concatenate).shape
        )
    assert system.trajectory(ensemble, 50, sample_times=[10, 50]).shape == (3, 2)
    assert system.step(0.2).shape == reference.step(0.2).shape
    assert system.step(ensemble).shape == reference.step(ensemble).shape


def test_python_mapping_is_compiled():
    def mapping(n, u, parameters):
        return np.array([parameters[0] * u[0] + n])

    system = NADDS(mapping, 1, parameters=[0.5])
    np.testing.assert_allclose(system.trajectory(1.0, 3), [0.5, 1.25, 2.625])


def test_observable_index_cannot_select_the_time():
    system = NADDS(henon, 2, parameters=[1.4, 0.3])
    with pytest.raises(ValueError, match="observable_index"):
        system.bifurcation_diagram(
            [0.1, 0.1], 0, (1.0, 1.4, 5), 10, parameters=[0.3], observable_index=2
        )


def test_invalid_arguments():
    with pytest.raises(TypeError, match="initial_time"):
        NADDS(henon, 2, parameters=[1.4, 0.3], initial_time=1.5)
    with pytest.raises(ValueError, match="system_dimension"):
        NADDS(henon, 0, parameters=[1.4, 0.3])
    with pytest.raises(TypeError, match="callable"):
        NADDS(1.0, 2, parameters=[1.4, 0.3])
    with pytest.raises(ValueError, match="length 2"):
        NADDS(henon, 2, parameters=[1.4, 0.3]).trajectory([0.1, 0.1, 0.0], 10)


@pytest.mark.parametrize(
    "name", ["period", "find_periodic_orbit", "manifold", "rotation_number", "dig"]
)
def test_methods_without_meaning_raise(name):
    system = NADDS(henon, 2, parameters=[1.4, 0.3])
    with pytest.raises(NotImplementedError, match=name):
        getattr(system, name)([0.1, 0.1])


def test_models_are_not_available():
    with pytest.raises(NotImplementedError):
        NADDS.available_models()
    with pytest.raises(NotImplementedError):
        NADDS(henon, 2, parameters=[1.4, 0.3]).info
