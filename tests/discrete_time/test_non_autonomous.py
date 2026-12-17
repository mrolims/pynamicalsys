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
def henon_jacobian(n, u, parameters):
    a, b = parameters
    return np.array([[-2.0 * a * u[0], 1.0], [b, 0.0]])


@njit
def kicked_standard_jacobian(n, u, parameters):
    k, eps = parameters
    k_n = k * (1.0 + eps * np.cos(0.3 * n))
    c = k_n * np.cos(2 * np.pi * u[0])
    return np.array([[1.0 + c, 1.0], [c, 1.0]])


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


def test_ensembles_are_not_concatenated_by_default(recwarn):
    system = NADDS(henon, 2, parameters=[1.4, 0.3])
    assert system.trajectory(ENSEMBLE, 10).shape == (3, 10, 2)
    assert not recwarn.list
    with pytest.raises(TypeError, match="concatenate"):
        system.trajectory(ENSEMBLE, 10, concatenate=None)


# Tangent-space methods.

U = [0.1, 0.1]
HISTORY = dict(return_history=True, return_last_state=True)
TANGENT_CALLS = {
    "lyapunov": lambda ds: ds.lyapunov(U, 300, return_last_state=True),
    "lyapunov QR_HH": lambda ds: ds.lyapunov(
        U, 300, method="QR_HH", transient_time=50, **HISTORY
    ),
    "lyapunov ER": lambda ds: ds.lyapunov(U, 300, method="ER", **HISTORY),
    "lyapunov ER, one": lambda ds: ds.lyapunov(
        U, 300, method="ER", num_exponents=1, return_last_state=True
    ),
    "lyapunov sampled": lambda ds: ds.lyapunov(
        U, 300, transient_time=50, sample_times=[60, 300], **HISTORY
    ),
    "finite_time_lyapunov": lambda ds: ds.finite_time_lyapunov(
        U, 300, 10, transient_time=50, return_points=True
    ),
    "finite_time_lyapunov ER": lambda ds: ds.finite_time_lyapunov(
        U, 300, 10, method="ER", return_points=True
    ),
    "SALI": lambda ds: ds.SALI(U, 300, threshold=1e-8, transient_time=50, **HISTORY),
    "LDI": lambda ds: ds.LDI(U, 300, 2, sample_times=[2, 9], **HISTORY),
    "GALI": lambda ds: ds.GALI(U, 300, 2, threshold=1e-8, **HISTORY),
    "GALI DET": lambda ds: ds.GALI(U, 6, 2, method="DET", return_last_state=True),
    "CLV": lambda ds: ds.CLV(U, 100, transient_time=10, warmup_time=50, tail_time=50),
    "CLV, one": lambda ds: ds.CLV(U, 100, num_clvs=1, warmup_time=50),
    "CLV_angles": lambda ds: ds.CLV_angles(
        U, 100, pairs=[(0, 1)], subspaces=[([0], [1])], warmup_time=50, tail_time=50
    ),
    "CLV_angles windows": lambda ds: ds.CLV_angles(
        U, 100, pairs=(0, 1), window_time=20, warmup_time=50, tail_time=50
    ),
}


@pytest.mark.parametrize("jacobian", [henon_jacobian, None])
@pytest.mark.parametrize("name", TANGENT_CALLS)
def test_map_that_ignores_n_matches_the_autonomous_tangent_methods(name, jacobian):
    system = NADDS(henon, 2, jacobian=jacobian, parameters=[1.4, 0.3])
    reference = DDS(model="henon map")
    reference.set_parameters([1.4, 0.3])

    got = TANGENT_CALLS[name](system)
    want = TANGENT_CALLS[name](reference)
    assert len(got) == len(want) == 2
    atol = 1e-11 if jacobian is not None else 1e-6
    for a, b in zip(got, want):
        assert np.shape(a) == np.shape(b)
        np.testing.assert_allclose(a, b, rtol=0, atol=atol)


def test_one_dimensional_map_matches_the_autonomous_exponent():
    @njit
    def logistic(n, u, parameters):
        return np.array([parameters[0] * u[0] * (1.0 - u[0])])

    system = NADDS(logistic, 1, parameters=[3.9])
    reference = DDS(model="logistic map")
    reference.set_parameters([3.9])
    for options in ({}, {"method": "ER"}, {"transient_time": 20}):
        np.testing.assert_allclose(
            system.lyapunov(0.2, 500, **options),
            reference.lyapunov(0.2, 500, **options),
            atol=1e-7,
        )
    np.testing.assert_allclose(
        system.finite_time_lyapunov(0.2, 500, 50),
        reference.finite_time_lyapunov(0.2, 500, 50),
        atol=1e-6,
    )
    for call in (
        lambda: system.SALI(0.2, 10),
        lambda: system.CLV(0.2, 10),
        lambda: system.CLV_angles(0.2, 10, pairs=[(0, 1)]),
        lambda: system.LDI(0.2, 10, 2),
        lambda: system.GALI(0.2, 10, 2),
    ):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("initial_time", [0, 7, -3])
@pytest.mark.parametrize("method", ["ER", "QR"])
def test_exponents_follow_the_iteration_number(method, initial_time):
    """
    The product of J(n, u_n) for n = n0, ..., n0 + N - 1, built here in plain
    Python, gives the growth of each starting vector. "ER" starts from the
    first axis and "QR" from the seeded random vectors.
    """
    total_time, parameters = 30, np.array([0.9, 0.5])
    product, u = np.eye(2), np.array([0.2, 0.5])
    for n in range(initial_time, initial_time + total_time):
        product = kicked_standard_jacobian.py_func(n, u, parameters) @ product
        u = kicked_standard.py_func(n, u, parameters)
    if method == "ER":
        start = np.array([1.0, 0.0])
    else:
        start = np.random.RandomState(13121989).rand(2, 2)[:, 0]
        start /= np.linalg.norm(start)
    expected = np.log(np.linalg.norm(product @ start)) / total_time

    system = NADDS(
        kicked_standard,
        2,
        jacobian=kicked_standard_jacobian,
        parameters=parameters,
        initial_time=initial_time,
    )
    exponents, last_state = system.lyapunov(
        [0.2, 0.5], total_time, method=method, return_last_state=True
    )
    np.testing.assert_allclose(exponents[0], expected, atol=1e-12)
    np.testing.assert_allclose(last_state, u, atol=1e-12)
    # The map preserves area, so this holds at any length.
    np.testing.assert_allclose(exponents.sum(), 0.0, atol=1e-12)


def test_windows_continue_the_iteration_number():
    """Each window starts at the state and at the n where the last one ended."""
    system = NADDS(
        kicked_standard, 2, jacobian=kicked_standard_jacobian, parameters=[0.9, 0.5]
    )
    _, points = system.finite_time_lyapunov([0.2, 0.5], 60, 20, return_points=True)
    orbit = kicked_standard_loop([0.2, 0.5], 0.9, 0.5, 0, 40)
    np.testing.assert_allclose(points, [[0.2, 0.5], orbit[19], orbit[39]])

    _, points = system.CLV_angles([0.2, 0.5], 60, pairs=(0, 1), window_time=20)
    np.testing.assert_allclose(points, [[0.2, 0.5], orbit[19], orbit[39]])


def test_clvs_are_carried_by_the_jacobian_of_each_iteration():
    """J(n, u_n) maps each CLV at n onto the same CLV at n + 1."""
    parameters = np.array([0.9, 0.5])
    system = NADDS(
        kicked_standard,
        2,
        jacobian=kicked_standard_jacobian,
        parameters=parameters,
        initial_time=5,
    )
    clvs, states = system.CLV([0.2, 0.5], 40, warmup_time=10, tail_time=30)
    for i in range(40):
        J = kicked_standard_jacobian.py_func(15 + i, states[i], parameters)
        image = J @ clvs[i]
        image /= np.linalg.norm(image, axis=0)
        np.testing.assert_allclose(
            np.abs(np.sum(image * clvs[i + 1], axis=0)), 1.0, atol=1e-10
        )


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda ds: ds.lyapunov(U, 10, num_exponents=3), "num_exponents"),
        (
            lambda ds: ds.finite_time_lyapunov(U, 10, 5, num_exponents=3),
            "num_exponents",
        ),
        (lambda ds: ds.LDI(U, 10, 3), "k must be in range"),
        (lambda ds: ds.GALI(U, 10, 3), "k must be in range"),
        (lambda ds: ds.CLV(U, 10, num_clvs=3), "num_clvs"),
        (lambda ds: ds.CLV_angles(U, 10, pairs=[(0, 2)]), "num_clvs=2"),
        (lambda ds: ds.lyapunov(ENSEMBLE, 10), "Ensemble"),
    ],
)
def test_the_time_is_not_a_tangent_direction(call, message):
    with pytest.raises(ValueError, match=message):
        call(NADDS(henon, 2, parameters=[1.4, 0.3]))
