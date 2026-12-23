"""
The Fast Lyapunov Indicator of Hamiltonian systems, log(||v(t)|| / ||v(0)||).

It is compared with exact solutions of quadratic Hamiltonians, with the
largest Lyapunov exponent, and between the integrators.
"""

import numpy as np
import pytest
from numba import njit

from pynamicalsys import HamiltonianSystem as HS

NORMS = {"euclidean": 2, "manhattan": 1, "supremum": np.inf}
INTEGRATORS = ["vv2", "svy4", "imp"]
# A chaotic orbit of the Hénon-Heiles system at energy 1/8.
Q = [0.0, -0.2]
P = [np.sqrt(2.0 * (1.0 / 8.0 - (0.02 + 0.008 / 3.0))), 0.0]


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


def quadratic(k, integrator, time_step=0.01):
    functions = (
        dict(eom=eom, hess_H=hess_H)
        if integrator == "imp"
        else dict(grad_T=grad_T, grad_V=grad_V, hess_T=hess_T, hess_V=hess_V)
    )
    hs = HS(degrees_of_freedom=1, parameters=[k], **functions)
    hs.integrator(integrator, time_step=time_step)
    return hs


def henon_heiles(integrator="svy4", time_step=0.01):
    hs = HS(model="henon heiles")
    hs.integrator(integrator, time_step=time_step)
    return hs


@pytest.mark.parametrize("integrator", INTEGRATORS)
@pytest.mark.parametrize("norm, order", NORMS.items())
def test_free_particle(integrator, norm, order):
    # v(t) = (vq + t vp, vp), which the integrators solve exactly.
    v = np.array([1.0, 2.0])
    history = quadratic(0.0, integrator).FLI(
        [0.1], [0.2], 50.0, return_history=True, norm=norm, deviation_vector=v
    )
    time = history[:, 0]
    vectors = np.array([v[0] + time * v[1], np.full(time.size, v[1])])
    expected = np.log(np.linalg.norm(vectors, ord=order, axis=0))
    expected -= np.log(np.linalg.norm(v, ord=order))

    assert history.shape == (5000, 2)
    np.testing.assert_allclose(history[:, 1], expected, atol=1e-10)


@pytest.mark.parametrize("integrator", INTEGRATORS)
def test_saddle_grows_linearly_without_overflow(integrator):
    # Along the unstable direction (1, 1), the growth rate is 1.
    time, fli = quadratic(-1.0, integrator).FLI(
        [0.0], [0.0], 1000.0, deviation_vector=[1, 1]
    )
    assert fli == pytest.approx(time, rel=1e-4)


@pytest.mark.parametrize("integrator", INTEGRATORS)
def test_harmonic_oscillator_does_not_grow(integrator):
    history = quadratic(1.0, integrator).FLI([0.3], [0.1], 500.0, return_history=True)
    np.testing.assert_allclose(history[:, 1], 0.0, atol=1e-4)


def test_custom_system_with_only_eom_and_hess_H():
    # The implicit midpoint method does not need hess_T and hess_V.
    result = quadratic(1.0, "imp").FLI([0.3], [0.1], 1.0)
    assert result.shape == (2,)


def test_separable_system_requires_hessians():
    hs = HS(grad_T=grad_T, grad_V=grad_V, degrees_of_freedom=1, parameters=[1.0])
    with pytest.raises(ValueError, match="Hessian"):
        hs.FLI([0.3], [0.1], 1.0)


def test_divided_by_time_approaches_the_largest_exponent():
    hs = henon_heiles()
    total_time = 5000.0
    exponent = float(np.ravel(hs.lyapunov(Q, P, total_time, num_exponents=1))[-1])
    _, fli = hs.FLI(Q, P, total_time)
    assert fli / total_time == pytest.approx(exponent, abs=2e-3)


def test_integrators_agree():
    v = [1.0, 0.0, 0.0, 0.0]
    values = [
        henon_heiles(name, 1e-3).FLI(Q, P, 20.0, deviation_vector=v)[1]
        for name in INTEGRATORS
    ]
    np.testing.assert_allclose(values, values[1], atol=1e-3)


def test_sample_times_and_last_state():
    hs = henon_heiles()
    full, q, p = hs.FLI(Q, P, 20.0, return_history=True, return_last_state=True)
    sampled = hs.FLI(
        Q, P, 20.0, return_history=True, sample_times=[5.0, 1.0, 20.0, 5.0]
    )
    np.testing.assert_array_equal(sampled, full[[99, 499, 1999]])
    np.testing.assert_array_equal(hs.FLI(Q, P, 20.0), full[-1])

    trajectory = hs.trajectory(Q, P, 20.0)
    np.testing.assert_allclose(np.r_[q, p], trajectory[-1, 1:], atol=1e-12)

    with pytest.warns(UserWarning, match="sample_times"):
        hs.FLI(Q, P, 1.0, sample_times=[0.5])


def test_deviation_vector_and_log_base():
    hs = henon_heiles()
    v = [1.0, 0.0, 0.0, 0.0]
    reference = hs.FLI(Q, P, 20.0, deviation_vector=v)[1]
    assert hs.FLI(Q, P, 20.0, deviation_vector=[-3, 0, 0, 0])[1] == pytest.approx(reference)
    assert hs.FLI(Q, P, 20.0, deviation_vector=v, seed=7)[1] == reference
    assert hs.FLI(Q, P, 20.0, seed=1)[1] != hs.FLI(Q, P, 20.0, seed=2)[1]
    assert hs.FLI(Q, P, 20.0, deviation_vector=v, log_base=10)[1] == pytest.approx(
        reference / np.log(10)
    )


@pytest.mark.parametrize(
    "options, error, message",
    [
        ({"norm": "max"}, ValueError, "norm"),
        ({"norm": 2}, TypeError, "norm"),
        ({"deviation_vector": np.zeros(4)}, ValueError, "zero"),
        ({"deviation_vector": [1.0, 0.0]}, ValueError, "shape"),
        ({"log_base": 1}, ValueError, "base 1"),
        ({"seed": 1.5}, TypeError, "seed"),
    ],
)
def test_invalid_options(options, error, message):
    with pytest.raises(error, match=message):
        henon_heiles().FLI(Q, P, 1.0, **options)
