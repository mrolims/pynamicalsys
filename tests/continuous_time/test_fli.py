"""
The Fast Lyapunov Indicator of continuous systems, log(||v(t)|| / ||v(0)||).

It is compared with exact solutions of linear flows and with the largest
Lyapunov exponent.
"""

import numpy as np
import pytest
from numba import njit

from pynamicalsys import ContinuousDynamicalSystem as CDS

NORMS = {"euclidean": 2, "manhattan": 1, "supremum": np.inf}
U = [1.0, 1.0, 1.0]


@njit
def linear_flow(time, u, parameters):
    a, b, c, d = parameters
    return np.array([a * u[0] + b * u[1], c * u[0] + d * u[1]])


@njit
def linear_flow_jacobian(time, u, parameters):
    a, b, c, d = parameters
    return np.array([[a, b], [c, d]])


def linear(matrix, integrator="rk4", **options):
    ds = CDS(
        equations_of_motion=linear_flow,
        jacobian=linear_flow_jacobian,
        system_dimension=2,
        parameters=np.ravel(matrix).astype(np.float64),
    )
    ds.integrator(integrator, **options)
    return ds


def lorenz(integrator="rk4", **options):
    ds = CDS(model="lorenz system")
    ds.set_parameters([10.0, 28.0, 8.0 / 3.0])
    ds.integrator(integrator, **(options or {"time_step": 0.01}))
    return ds


@pytest.mark.parametrize("norm, order", NORMS.items())
@pytest.mark.parametrize(
    "integrator, options",
    [("rk4", {"time_step": 0.01}), ("rk45", {"atol": 1e-10, "rtol": 1e-10})],
)
def test_shear_flow(integrator, options, norm, order):
    # v(t) = (v1 + t v2, v2)
    v = np.array([1.0, 2.0])
    history = linear([[0.0, 1.0], [0.0, 0.0]], integrator, **options).FLI(
        [0.1, 0.2], 50.0, return_history=True, norm=norm, deviation_vector=v
    )
    time = history[:, 0]
    vectors = np.array([v[0] + time * v[1], np.full(time.size, v[1])])
    expected = np.log(np.linalg.norm(vectors, ord=order, axis=0))
    expected -= np.log(np.linalg.norm(v, ord=order))

    assert time[-1] == 50.0
    np.testing.assert_allclose(history[:, 1], expected, atol=1e-7)


def test_saddle_grows_linearly_without_overflow():
    time, fli = linear([[1.0, 0.0], [0.0, -1.0]], time_step=0.01).FLI(
        [0.0, 0.0], 2000.0, deviation_vector=[1, 0]
    )
    assert fli == pytest.approx(time, rel=1e-8)


def test_stable_fixed_point_decreases_linearly():
    time, fli = linear([[-0.5, 0.0], [0.0, -0.5]], time_step=0.01).FLI(
        [0.0, 0.0], 100.0
    )
    assert fli == pytest.approx(-0.5 * time, rel=1e-8)


def test_divided_by_time_approaches_the_largest_exponent():
    ds = lorenz()
    total_time = 2000.0
    exponent = float(np.ravel(ds.lyapunov(U, total_time, num_exponents=1))[0])
    _, fli = ds.FLI(U, total_time)
    assert fli / total_time == pytest.approx(exponent, abs=5e-3)


def test_log_base():
    ds = lorenz()
    natural = ds.FLI(U, 10.0)[1]
    assert ds.FLI(U, 10.0, log_base=10)[1] == pytest.approx(natural / np.log(10))


def test_transient_and_last_state():
    ds = lorenz()
    options = dict(deviation_vector=[1.0, 0.0, 0.0], return_history=True)
    history, last = ds.FLI(U, 8.0, transient_time=3.0, return_last_state=True, **options)
    start = ds.evolve_system(U, 3.0)
    shifted, shifted_last = ds.FLI(start, 5.0, return_last_state=True, **options)

    # The deviation vector starts at the end of the transient.
    assert history.shape == (500, 2)
    np.testing.assert_allclose(history[:, 0], shifted[:, 0] + 3.0, atol=1e-10)
    np.testing.assert_allclose(history[:, 1], shifted[:, 1], atol=1e-6)
    np.testing.assert_allclose(last, shifted_last, atol=1e-6)
    assert ds.FLI(U, 8.0, transient_time=3.0, deviation_vector=[1, 0, 0])[1] == history[-1, 1]


def test_sample_times_fixed_step():
    ds = lorenz()
    full = ds.FLI(U, 8.0, return_history=True)
    sampled = ds.FLI(U, 8.0, return_history=True, sample_times=[5.0, 1.0, 8.0, 5.0])
    np.testing.assert_allclose(sampled[:, 0], [1.0, 5.0, 8.0])
    np.testing.assert_allclose(sampled[:, 1], full[[99, 499, 799], 1], atol=1e-6)


def test_sample_times_adaptive():
    ds = lorenz("rk45", atol=1e-10, rtol=1e-10)
    times = [1.2345, 5.0, 8.0]
    sampled = ds.FLI(U, 8.0, return_history=True, sample_times=times)
    np.testing.assert_array_equal(sampled[:, 0], times)
    for time, value in sampled:
        assert ds.FLI(U, time)[1] == pytest.approx(value, abs=1e-4)


def test_sample_times_without_history_warns():
    with pytest.warns(UserWarning, match="sample_times"):
        lorenz().FLI(U, 1.0, sample_times=[0.5])


def test_deviation_vector():
    ds = lorenz()
    reference = ds.FLI(U, 5.0, deviation_vector=[1.0, 0.0, 0.0])[1]
    assert ds.FLI(U, 5.0, deviation_vector=[-4, 0, 0])[1] == pytest.approx(reference)
    assert ds.FLI(U, 5.0, deviation_vector=[1, 0, 0], seed=7)[1] == reference
    assert ds.FLI(U, 5.0, seed=1)[1] != ds.FLI(U, 5.0, seed=2)[1]


@pytest.mark.parametrize(
    "options, error, message",
    [
        ({"norm": "max"}, ValueError, "norm"),
        ({"norm": 2}, TypeError, "norm"),
        ({"deviation_vector": [0.0, 0.0, 0.0]}, ValueError, "zero"),
        ({"deviation_vector": [1.0, 0.0]}, ValueError, "shape"),
        ({"log_base": 1}, ValueError, "base 1"),
        ({"seed": 1.5}, TypeError, "seed"),
    ],
)
def test_invalid_options(options, error, message):
    with pytest.raises(error, match=message):
        lorenz().FLI(U, 1.0, **options)


def test_requires_jacobian():
    ds = CDS(
        equations_of_motion=linear_flow,
        system_dimension=2,
        parameters=[0.0, 1.0, 0.0, 0.0],
    )
    with pytest.raises(ValueError, match="Jacobian"):
        ds.FLI([0.1, 0.2], 1.0)
