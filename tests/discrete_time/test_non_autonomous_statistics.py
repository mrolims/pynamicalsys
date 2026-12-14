"""
NonAutonomousDiscreteDynamicalSystem: escape, transport, recurrence, and Hurst.

A map that ignores n calls the same compiled function as the built-in model, so
the results must be identical. A map that depends on n is checked against NumPy
computations on an orbit iterated in plain Python from iteration initial_time.
"""

import inspect

import numpy as np
import pytest
from numba import njit

from pynamicalsys import DiscreteDynamicalSystem as DDS
from pynamicalsys import NonAutonomousDiscreteDynamicalSystem as NADDS
from pynamicalsys.discrete_time.models import logistic_map, standard_map

U = [0.05, 0.05]
ENSEMBLE = np.random.default_rng(7).uniform(size=(20, 2))
TOTAL_TIME = 400
PARAMETERS = np.array([0.9, 0.5])


@njit
def standard(n, u, parameters):
    return standard_map(u, parameters)


@njit
def logistic(n, u, parameters):
    return logistic_map(u, parameters)


@njit
def kicked_standard(n, u, parameters):
    k, eps = parameters
    k_n = k * (1.0 + eps * np.cos(0.3 * n))
    y = u[1] + k_n * np.sin(2 * np.pi * u[0]) / (2 * np.pi)
    return np.array([(u[0] + y) % 1.0, y])


def orbit(u, n0, total_time):
    """States after iterations 1, ..., total_time of the kicked map."""
    states = []
    for n in range(n0, n0 + total_time):
        u = kicked_standard.py_func(n, np.asarray(u, dtype=float), PARAMETERS)
        states.append(u)
    return np.array(states)


def assert_same(got, want):
    if isinstance(want, tuple):
        assert isinstance(got, tuple) and len(got) == len(want)
        for a, b in zip(got, want):
            assert_same(a, b)
    else:
        assert np.shape(got) == np.shape(want)
        np.testing.assert_array_equal(got, want)


SERIES = [
    "average_in_time",
    "cumulative_average",
    "root_mean_squared",
    "mean_squared_displacement",
]
CALLS = {
    "diffusion_coefficient": lambda ds: ds.diffusion_coefficient(ENSEMBLE, 100),
    "ensemble_time_average": lambda ds: ds.ensemble_time_average(ENSEMBLE, 100, axis=0),
    **{name: lambda ds, name=name: getattr(ds, name)(ENSEMBLE, 100) for name in SERIES},
    **{
        f"{name} sampled": lambda ds, name=name: getattr(ds, name)(
            ENSEMBLE, 100, sample_times=[3, 80], axis=0
        )
        for name in SERIES
    },
    "entering": lambda ds: ds.escape_analysis(U, 5_000, [0.5, 0.5], hole_size=0.1),
    "entering, periods": lambda ds: ds.escape_analysis(
        U, 5_000, [[0.0, 0.5], [0.5, 0.0]], hole_size=[[0.1], [0.2]], periods=[1, 1]
    ),
    "exiting": lambda ds: ds.escape_analysis(
        U, 5_000, [[0.0, 0.9], [0.0, 0.95]], escape="exiting"
    ),
    "recurrence_times": lambda ds: ds.recurrence_times(
        U, 20_000, eps=0.1, transient_time=10
    ),
    "recurrence_times, periods": lambda ds: ds.recurrence_times(
        U, 20_000, eps=0.1, periods=[1.0, 1.0]
    ),
    "recurrence_matrix": lambda ds: ds.recurrence_matrix(U, 200, transient_time=20),
    "recurrence_matrix, rr": lambda ds: ds.recurrence_matrix(
        U, 200, threshold=0.05, threshold_mode="rr", metric="euclidean"
    ),
    "recurrence_time_entropy": lambda ds: ds.recurrence_time_entropy(U, 500),
    "recurrence_time_entropy, all": lambda ds: ds.recurrence_time_entropy(
        U,
        500,
        transient_time=20,
        return_final_state=True,
        return_recmat=True,
        return_p=True,
    ),
    "recurrence_time_entropy, matrix": lambda ds: ds.recurrence_time_entropy(
        U, 500, return_recmat=True
    ),
    "finite_time_rte": lambda ds: ds.finite_time_recurrence_time_entropy(U, 600, 200),
    "finite_time_rte, points": lambda ds: ds.finite_time_recurrence_time_entropy(
        U, 600, 200, return_points=True
    ),
    "hurst": lambda ds: ds.hurst_exponent(U, 1_000, transient_time=100),
    "finite_time_hurst": lambda ds: ds.finite_time_hurst_exponent(U, 1_000, 200),
    "finite_time_hurst, points": lambda ds: ds.finite_time_hurst_exponent(
        U, 1_000, 200, return_points=True
    ),
}


@pytest.mark.parametrize("name", CALLS)
def test_map_that_ignores_n_matches_the_autonomous_methods(name):
    system = NADDS(standard, 2, parameters=[1.5])
    reference = DDS(model="standard map")
    reference.set_parameters([1.5])
    assert_same(CALLS[name](system), CALLS[name](reference))


def test_one_dimensional_map_matches_the_autonomous_methods():
    system = NADDS(logistic, 1, parameters=[3.9])
    reference = DDS(model="logistic map")
    reference.set_parameters([3.9])
    ensemble = ENSEMBLE[:, :1]
    for call in (
        lambda ds: ds.average_in_time(ensemble, 50, axis=0),
        lambda ds: ds.escape_analysis(0.2, 500, [0.5], hole_size=0.01),
        lambda ds: ds.escape_analysis(0.2, 500, [[0.1, 0.97]], escape="exiting"),
        lambda ds: ds.recurrence_times(0.2, 5_000),
        lambda ds: ds.recurrence_matrix(0.2, 100),
        lambda ds: ds.recurrence_time_entropy(0.2, 500, return_final_state=True),
        lambda ds: ds.hurst_exponent(0.2, 500),
        lambda ds: ds.finite_time_hurst_exponent(0.2, 500, 100, return_points=True),
    ):
        assert_same(call(system), call(reference))
    assert isinstance(system.hurst_exponent(0.2, 500), float)


@pytest.fixture(params=[0, 7, -3])
def kicked(request):
    return NADDS(kicked_standard, 2, parameters=PARAMETERS, initial_time=request.param)


def test_transport_follows_the_iteration_number(kicked):
    n0, total_time = kicked.get_initial_time(), 40
    y = np.array([orbit(u, n0, total_time)[:, 1] for u in ENSEMBLE])
    y0, times = ENSEMBLE[:, 1:], np.arange(1, total_time + 1)
    msd = np.mean((y - y0) ** 2, axis=0)
    means = y.mean(axis=1)

    for name, expected in {
        "average_in_time": y.mean(axis=0),
        "cumulative_average": (np.cumsum(y, axis=1) / times).mean(axis=0),
        "root_mean_squared": np.sqrt((np.cumsum(y**2, axis=1) / times).mean(axis=0)),
        "mean_squared_displacement": msd,
        "diffusion_coefficient": msd[-1] / (2 * total_time),
        "ensemble_time_average": means - means.mean(),
    }.items():
        np.testing.assert_allclose(
            getattr(kicked, name)(ENSEMBLE, total_time),
            expected,
            atol=1e-9,
            err_msg=name,
        )


def test_escape_follows_the_iteration_number(kicked):
    states = orbit(U, kicked.get_initial_time(), TOTAL_TIME)

    hole = np.all(np.abs(states - [0.5, 0.0]) <= 0.1, axis=1)
    expected = (0, np.argmax(hole) + 1) if hole.any() else (-1, TOTAL_TIME)
    assert (
        kicked.escape_analysis(
            U, TOTAL_TIME, [0.5, 0.0], hole_size=0.2, periods=[np.inf, np.inf]
        )
        == expected
    )

    above = states[:, 1] > 0.1
    below = states[:, 1] < -0.1
    time = np.argmax(above | below)
    assert (above | below).any()
    assert kicked.escape_analysis(
        U, TOTAL_TIME, [[-np.inf, np.inf], [-0.1, 0.1]], escape="exiting"
    ) == (3 if above[time] else 2, time + 1)


def test_recurrence_follows_the_iteration_number(kicked):
    states = orbit(U, kicked.get_initial_time(), TOTAL_TIME)

    inside = np.all(np.abs(states - U) <= 0.1, axis=1)
    returns = np.flatnonzero(inside) + 1
    assert returns.size > 1
    np.testing.assert_array_equal(
        kicked.recurrence_times(U, TOTAL_TIME, eps=0.2),
        np.diff(np.concatenate(([0], returns))),
    )

    distances = np.abs(states[:, None] - states[None]).max(axis=2)
    matrix = kicked.recurrence_matrix(
        U, TOTAL_TIME, threshold=0.05, threshold_mode="direct"
    )
    np.testing.assert_array_equal(matrix, distances < 0.05)


def test_windows_continue_the_iteration_number(kicked):
    states = orbit(U, kicked.get_initial_time(), TOTAL_TIME)

    values, points = kicked.finite_time_recurrence_time_entropy(
        U, TOTAL_TIME, 100, return_points=True
    )
    np.testing.assert_allclose(points, [U, *states[[99, 199, 299]]], atol=1e-9)
    later = NADDS(
        kicked_standard,
        2,
        parameters=PARAMETERS,
        initial_time=kicked.get_initial_time() + 100,
    )
    assert values[1] == later.recurrence_time_entropy(points[1], 100)

    _, points = kicked.finite_time_hurst_exponent(
        U, TOTAL_TIME, 100, return_points=True
    )
    np.testing.assert_allclose(points, states[99::100], atol=1e-9)


def test_survival_probability_is_inherited():
    system = NADDS(standard, 2, parameters=[1.5])
    times, probability = system.survival_probability([1, 2, 2, 4], 4)
    np.testing.assert_array_equal(times, [1, 2, 3, 4])
    np.testing.assert_allclose(probability, [0.75, 0.25, 0.25, 0.25])


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda ds: ds.average_in_time(ENSEMBLE, 5, axis=2), r"range \[0, 1\]"),
        (lambda ds: ds.diffusion_coefficient(ENSEMBLE, 5, axis=2), r"range \[0, 1\]"),
        (lambda ds: ds.diffusion_coefficient(U, 5), r"\(num_ic, 2\)"),
        (lambda ds: ds.escape_analysis(U, 5, [0, 0, 0], hole_size=1), "length 2"),
        (
            lambda ds: ds.escape_analysis(U, 5, [[0, 1]] * 3, escape="exiting"),
            r"shape \(2, 2\)",
        ),
        (lambda ds: ds.recurrence_times(U, 5, periods=[1, 1, 1]), r"shape \(2,\)"),
    ],
)
def test_the_time_is_not_a_coordinate(call, message):
    with pytest.raises(ValueError, match=message):
        call(NADDS(standard, 2, parameters=[1.5]))


def test_pseudo_orbits_are_not_available():
    with pytest.raises(NotImplementedError, match="invariant set"):
        NADDS(standard, 2, parameters=[1.5]).build_pseudo_orbit(U, [[0, 1]] * 2)


def test_every_public_method_is_adapted_to_the_extra_coordinate():
    """
    A method added to DiscreteDynamicalSystem would run here on the state with
    the time appended, and could return wrong results without an error. Adapt it
    in NonAutonomousDiscreteDynamicalSystem, or list it below if it does not
    use the state.
    """
    independent_of_the_state = {
        "get_parameters",
        "set_parameters",
        "survival_probability",
    }
    public = {name for name, _ in inspect.getmembers(DDS) if not name.startswith("_")}
    assert public - set(vars(NADDS)) == independent_of_the_state
