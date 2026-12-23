"""
MEGNO of continuous systems and its time average.

They are compared with exact values of linear flows, with the Fast Lyapunov
Indicator, to which they are related by an integration by parts, and with the
largest Lyapunov exponent.
"""

import numpy as np
import pytest
from numba import njit

from pynamicalsys import ContinuousDynamicalSystem as CDS

NORMS = ["euclidean", "manhattan", "supremum"]
U = [1.0, 1.0, 1.0]
INTEGRATORS = [
    ("rk4", {"time_step": 0.01}),
    ("rk45", {"atol": 1e-10, "rtol": 1e-10}),
]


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
    ds.integrator(integrator, **(options or {"time_step": 0.01}))
    return ds


def lorenz(integrator="rk4", **options):
    ds = CDS(model="lorenz system")
    ds.set_parameters([10.0, 28.0, 8.0 / 3.0])
    ds.integrator(integrator, **(options or {"time_step": 0.01}))
    return ds


def running_integral(time, values):
    # Trapezoidal rule from time 0, where both functions are 0.
    time = np.concatenate(([0.0], time))
    values = np.concatenate(([0.0], values))
    return np.cumsum(0.5 * (values[1:] + values[:-1]) * np.diff(time))


@pytest.mark.parametrize("integrator, options", INTEGRATORS)
@pytest.mark.parametrize("rate", [1.0, -0.5])
def test_constant_growth(integrator, options, rate):
    # Y = rate * t and mean_Y = rate * t / 2.
    history = linear([[rate, 0.0], [0.0, rate]], integrator, **options).MEGNO(
        [0.0, 0.0], 1000.0, return_history=True
    )
    time = history[:, 0]
    np.testing.assert_allclose(history[:, 1], rate * time, rtol=1e-6)
    np.testing.assert_allclose(history[:, 2], rate * time / 2, rtol=1e-6)


@pytest.mark.parametrize("integrator, options", INTEGRATORS)
def test_shear_flow(integrator, options):
    # With v(0) = (0, 1), ||v(t)||^2 = 1 + t^2, so Y = 2 (1 - arctan(t) / t).
    # The sample times keep the steps short, since rk45 would take very long
    # ones in this flow and the integrals use the integration steps.
    time = 0.01 * np.arange(1, 20_001)
    history = linear([[0.0, 1.0], [0.0, 0.0]], integrator, **options).MEGNO(
        [0.1, 0.2],
        200.0,
        return_history=True,
        sample_times=time,
        deviation_vector=[0.0, 1.0],
    )
    expected = 2.0 * (1.0 - np.arctan(time) / time)
    np.testing.assert_allclose(history[:, 1], expected, atol=1e-4)


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("integrator, options", INTEGRATORS)
def test_relation_to_fli(integrator, options, norm):
    # Y = 2 (FLI - time average of FLI), exact also for the trapezoidal rule.
    ds = lorenz(integrator, **options)
    arguments = dict(return_history=True, norm=norm, deviation_vector=[1.0, 2.0, 3.0])
    time, fli = ds.FLI(U, 30.0, **arguments).T
    megno = 2.0 * (fli - running_integral(time, fli) / time)
    mean = running_integral(time, megno) / time

    expected = np.column_stack((time, megno, mean))
    np.testing.assert_allclose(ds.MEGNO(U, 30.0, **arguments), expected, atol=1e-9)


def test_chaotic_growth_rate():
    ds = lorenz()
    total_time = 3000.0
    exponent = float(np.ravel(ds.lyapunov(U, total_time, num_exponents=1))[0])
    _, megno, mean = ds.MEGNO(U, total_time)
    assert megno / total_time == pytest.approx(exponent, rel=0.03)
    assert 2 * mean / total_time == pytest.approx(exponent, rel=0.03)


def test_stable_limit_cycle_average_tends_to_zero():
    ds = CDS(model="rossler system")
    ds.set_parameters([0.2, 0.2, 2.5])
    ds.integrator("rk4", time_step=0.01)
    _, _, mean = ds.MEGNO([0.0, 0.1, 0.0], 6000.0, transient_time=1000.0)
    assert mean == pytest.approx(0.0, abs=0.02)


def test_transient_and_last_state():
    ds = lorenz()
    options = dict(deviation_vector=[1.0, 0.0, 0.0], return_history=True)
    history, last = ds.MEGNO(U, 8.0, transient_time=3.0, return_last_state=True, **options)
    start = ds.evolve_system(U, 3.0)
    shifted, shifted_last = ds.MEGNO(start, 5.0, return_last_state=True, **options)

    # The time in the weights starts at the end of the transient.
    assert history.shape == (500, 3)
    np.testing.assert_allclose(history[:, 0], shifted[:, 0] + 3.0, atol=1e-10)
    np.testing.assert_allclose(history[:, 1:], shifted[:, 1:], atol=1e-6)
    np.testing.assert_allclose(last, shifted_last, atol=1e-6)
    np.testing.assert_array_equal(
        ds.MEGNO(U, 8.0, transient_time=3.0, deviation_vector=[1, 0, 0]), history[-1]
    )


def test_sample_times():
    ds = lorenz()
    full = ds.MEGNO(U, 8.0, return_history=True)
    sampled = ds.MEGNO(U, 8.0, return_history=True, sample_times=[5.0, 1.0, 8.0, 5.0])
    np.testing.assert_allclose(sampled, full[[99, 499, 799]], atol=1e-6)

    ds = lorenz("rk45", atol=1e-10, rtol=1e-10)
    times = [1.2345, 5.0, 8.0]
    sampled = ds.MEGNO(U, 8.0, return_history=True, sample_times=times)
    np.testing.assert_array_equal(sampled[:, 0], times)

    with pytest.warns(UserWarning, match="sample_times"):
        ds.MEGNO(U, 1.0, sample_times=[0.5])


@pytest.mark.parametrize(
    "options, error, message",
    [
        ({"norm": "max"}, ValueError, "norm"),
        ({"deviation_vector": [0.0, 0.0, 0.0]}, ValueError, "zero"),
        ({"deviation_vector": [1.0, 0.0]}, ValueError, "shape"),
        ({"seed": 1.5}, TypeError, "seed"),
    ],
)
def test_invalid_options(options, error, message):
    with pytest.raises(error, match=message):
        lorenz().MEGNO(U, 1.0, **options)


def test_requires_jacobian():
    ds = CDS(
        equations_of_motion=linear_flow,
        system_dimension=2,
        parameters=[0.0, 1.0, 0.0, 0.0],
    )
    with pytest.raises(ValueError, match="Jacobian"):
        ds.MEGNO([0.1, 0.2], 1.0)
