"""
MEGNO of Hamiltonian systems and its time average.

They are compared with exact values of the free particle, with the Fast
Lyapunov Indicator, to which they are related by an integration by parts, and
with their limits for quasiperiodic and chaotic orbits.
"""

import numpy as np
import pytest
from numba import njit

from pynamicalsys import HamiltonianSystem as HS

NORMS = ["euclidean", "manhattan", "supremum"]
INTEGRATORS = ["vv2", "svy4", "imp"]
ENERGY = 1.0 / 8.0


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


def henon_heiles(integrator="svy4", time_step=0.05):
    hs = HS(model="henon heiles")
    hs.integrator(integrator, time_step=time_step)
    return hs


def orbit(y):
    px = np.sqrt(2.0 * (ENERGY - y**2 / 2.0 + y**3 / 3.0))
    return [0.0, y], [px, 0.0]


def running_integral(time, values):
    # Trapezoidal rule from time 0, where both functions are 0.
    time = np.concatenate(([0.0], time))
    values = np.concatenate(([0.0], values))
    return np.cumsum(0.5 * (values[1:] + values[:-1]) * np.diff(time))


@pytest.mark.parametrize("integrator", INTEGRATORS)
def test_free_particle(integrator):
    # With v(0) = (0, 1), ||v(t)||^2 = 1 + t^2, so Y = 2 (1 - arctan(t) / t).
    history = quadratic(0.0, integrator).MEGNO(
        [0.1], [0.2], 200.0, return_history=True, deviation_vector=[0.0, 1.0]
    )
    time = history[:, 0]
    assert history.shape == (20_000, 3)
    np.testing.assert_allclose(
        history[:, 1], 2.0 * (1.0 - np.arctan(time) / time), atol=1e-4
    )


@pytest.mark.parametrize("integrator", INTEGRATORS)
def test_saddle(integrator):
    # Along the unstable direction the rate is 1: Y = t and mean_Y = t / 2.
    time, megno, mean = quadratic(-1.0, integrator).MEGNO(
        [0.0], [0.0], 1000.0, deviation_vector=[1, 1]
    )
    assert megno == pytest.approx(time, rel=1e-4)
    assert mean == pytest.approx(time / 2, rel=1e-4)


@pytest.mark.parametrize("integrator", INTEGRATORS)
def test_harmonic_oscillator_gives_zero(integrator):
    history = quadratic(1.0, integrator).MEGNO([0.3], [0.1], 500.0, return_history=True)
    np.testing.assert_allclose(history[:, 1:], 0.0, atol=1e-4)


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("integrator", INTEGRATORS)
def test_relation_to_fli(integrator, norm):
    # Y = 2 (FLI - time average of FLI), exact also for the trapezoidal rule.
    hs = henon_heiles(integrator)
    options = dict(return_history=True, norm=norm, deviation_vector=[1, 2, 3, 4])
    time, fli = hs.FLI(*orbit(-0.15), 200.0, **options).T
    megno = 2.0 * (fli - running_integral(time, fli) / time)
    mean = running_integral(time, megno) / time

    expected = np.column_stack((time, megno, mean))
    result = hs.MEGNO(*orbit(-0.15), 200.0, **options)
    np.testing.assert_allclose(result, expected, atol=1e-9)


@pytest.mark.parametrize("norm", NORMS)
def test_quasiperiodic_average_tends_to_two(norm):
    _, _, mean = henon_heiles().MEGNO(*orbit(0.1), 10_000.0, norm=norm)
    assert mean == pytest.approx(2.0, abs=0.05)


def test_chaotic_growth_rate():
    hs = henon_heiles()
    total_time = 20_000.0
    fli = hs.FLI(*orbit(-0.15), total_time)[1]
    _, megno, mean = hs.MEGNO(*orbit(-0.15), total_time)
    assert megno / total_time == pytest.approx(fli / total_time, rel=0.15)
    assert 2 * mean / total_time == pytest.approx(fli / total_time, rel=0.15)


def test_sample_times_and_last_state():
    hs = henon_heiles(time_step=0.01)
    q0, p0 = orbit(-0.15)
    full, q, p = hs.MEGNO(q0, p0, 20.0, return_history=True, return_last_state=True)
    # The time average uses every step, not only the sampled ones.
    sampled = hs.MEGNO(
        q0, p0, 20.0, return_history=True, sample_times=[5.0, 1.0, 20.0, 5.0]
    )
    np.testing.assert_array_equal(sampled, full[[99, 499, 1999]])
    np.testing.assert_array_equal(hs.MEGNO(q0, p0, 20.0), full[-1])

    trajectory = hs.trajectory(q0, p0, 20.0)
    np.testing.assert_allclose(np.r_[q, p], trajectory[-1, 1:], atol=1e-12)

    with pytest.warns(UserWarning, match="sample_times"):
        hs.MEGNO(q0, p0, 1.0, sample_times=[0.5])


@pytest.mark.parametrize(
    "options, error, message",
    [
        ({"norm": "max"}, ValueError, "norm"),
        ({"deviation_vector": np.zeros(4)}, ValueError, "zero"),
        ({"deviation_vector": [1.0, 0.0]}, ValueError, "shape"),
        ({"seed": 1.5}, TypeError, "seed"),
    ],
)
def test_invalid_options(options, error, message):
    with pytest.raises(error, match=message):
        henon_heiles().MEGNO(*orbit(0.1), 1.0, **options)
