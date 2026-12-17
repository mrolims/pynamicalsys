"""
Lyapunov exponents of the built-in discrete-time maps.

Three different kinds of check appear here, and it is worth being explicit
about which is which, because they justify very different tolerances.

1. Exact analytic references. Where an orbit settles onto a fixed point the
   exponent is known in closed form and the computation reproduces it to
   round-off, so the tolerance can be tight.

2. Invariants. Quantities such as the sum of the spectrum are fixed by the
   structure of the map and hold to machine precision *regardless* of how well
   the individual exponents have converged. These are the strongest tests
   available for a chaotic system and the tolerance can be tight even when the
   exponents themselves are still drifting in the fourth decimal.

3. Reference values for chaotic orbits. These converge slowly and not
   monotonically, because a finite-time exponent is a fluctuating average.
   A longer run is not reliably a more accurate one, so the tolerance here is
   loose by necessity, not by sloppiness.
"""

import numpy as np
import pytest
from numba import njit

from pynamicalsys import DiscreteDynamicalSystem as DDS


# (model, parameters, initial condition, analytic det J).
#
# The sum of the Lyapunov spectrum equals ln|det J| whenever the determinant is
# constant: the area-preserving maps have det J = 1 and therefore a spectrum
# summing to zero, while Henon and Lozi contract by exactly b every step.
#
# The determinants are written out rather than read from the model's own
# Jacobian on purpose. A reference that is computed from the thing under test
# is not a reference; test_models.py checks the Jacobians against finite
# differences separately.
CONSTANT_DET_MODELS = [
    ("standard map", [1.5], [0.1, 0.2], 1.0),
    ("standard nontwist map", [0.3, 0.6], [0.1, 0.2], 1.0),
    ("extended standard nontwist map", [0.3, 0.6, 0.1, 3.0], [0.1, 0.2], 1.0),
    ("leonel map", [0.5, 1.0], [0.1, 1.0], 1.0),
    ("4d symplectic map", [0.5, 0.3, 0.1], [0.1, 0.2, 0.3, 0.4], 1.0),
    ("henon map", [1.4, 0.3], [0.1, 0.1], -0.3),
    ("lozi map", [1.7, 0.5], [0.1, 0.1], -0.5),
]

# Two-dimensional maps, where the analytic Eckmann-Ruelle method is available
# alongside the two QR implementations.
TWO_DIMENSIONAL_MODELS = [
    ("standard map", [1.5], [0.1, 0.2]),
    ("standard nontwist map", [0.3, 0.6], [0.1, 0.2]),
    ("henon map", [1.4, 0.3], [0.1, 0.1]),
    ("lozi map", [1.7, 0.5], [0.1, 0.1]),
]


def exponents(model, params, u, total_time, **kwargs):
    """Run `lyapunov` and always return a 1D array, whatever the arity."""
    ds = DDS(model=model)
    ds.set_parameters(params)
    return np.atleast_1d(np.ravel(ds.lyapunov(u, total_time, **kwargs)))


# --------------------------------------------------------------------------
# 1. Exact analytic references
# --------------------------------------------------------------------------

@pytest.mark.parametrize("r", [1.5, 2.5, 2.9])
def test_logistic_map_fixed_point_exponent(r):
    """
    On 1 < r < 3 the logistic map has an attracting fixed point x* = 1 - 1/r,
    where the derivative is r(1 - 2x*) = 2 - r. The Lyapunov exponent of an
    orbit that settles there is therefore exactly ln|2 - r|.

    Because the orbit converges onto the fixed point, this is not a statistical
    estimate and the agreement is at round-off level, so the tolerance is tight.
    """
    got = exponents("logistic map", r, [0.3], 20_000, transient_time=10_000)

    np.testing.assert_allclose(
        got, [np.log(abs(2 - r))], atol=1e-9,
        err_msg=f"logistic map at r={r}: exponent should be ln|2-r|",
    )


# --------------------------------------------------------------------------
# 2. Invariants
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "model, params, u, det", CONSTANT_DET_MODELS,
    ids=[case[0] for case in CONSTANT_DET_MODELS],
)
def test_sum_of_exponents_equals_log_det_jacobian(model, params, u, det):
    """
    The Lyapunov spectrum sums to ln|det J|.

    Each step multiplies phase-space volume by det J, and the spectrum measures
    the exponential growth rate of that volume, so the identity is structural.
    It holds far more accurately than any individual exponent: for the standard
    map at these settings the exponents are still around 5e-05 and drifting,
    while their sum is zero to about 1e-19.

    That gap is the reason to test invariants rather than values. This test is
    tight and meaningful at a run length where a test of the exponents
    themselves would have to be too loose to catch anything.
    """
    spectrum = exponents(model, params, u, 100_000, transient_time=1_000)

    assert len(spectrum) == len(u), (
        f"{model}: expected {len(u)} exponents, got {len(spectrum)}"
    )
    np.testing.assert_allclose(
        spectrum.sum(), np.log(abs(det)), atol=1e-9,
        err_msg=f"{model}: sum of the spectrum should equal ln|det J| = ln{abs(det)}",
    )


@pytest.mark.parametrize(
    "model, params, u", TWO_DIMENSIONAL_MODELS,
    ids=[case[0] for case in TWO_DIMENSIONAL_MODELS],
)
def test_requesting_one_exponent_matches_the_full_spectrum(model, params, u):
    """
    Asking for a single exponent must give the same number as the largest of
    the full spectrum.

    These take different code paths internally -- `maximum_lyapunov_er` versus
    `lyapunov_er` -- so this is a consistency check between two independent
    implementations of the same quantity, both driven by the same seed. They
    agree exactly, so the tolerance is tight.
    """
    common = dict(method="ER", transient_time=1_000)
    largest = exponents(model, params, u, 50_000, num_exponents=1, **common)
    full = exponents(model, params, u, 50_000, **common)

    np.testing.assert_allclose(
        largest[0], full[0], atol=1e-12,
        err_msg=f"{model}: num_exponents=1 disagrees with the full spectrum",
    )


@pytest.mark.parametrize(
    "model, params, u", TWO_DIMENSIONAL_MODELS,
    ids=[case[0] for case in TWO_DIMENSIONAL_MODELS],
)
def test_lyapunov_methods_agree(model, params, u):
    """
    The three available methods must produce the same spectrum.

    "ER" is the analytic Eckmann-Ruelle scheme for two-dimensional maps, "QR"
    uses the package's own modified Gram-Schmidt routine, and "QR_HH" defers to
    the Householder QR in NumPy. They are independent implementations, so
    agreement is real evidence rather than a tautology.

    QR and QR_HH agree to round-off. ER accumulates its rounding differently and
    departs by up to a few times 1e-05 at this run length, which sets the
    tolerance.
    """
    results = {
        method: exponents(model, params, u, 50_000, method=method,
                          transient_time=1_000)
        for method in ("ER", "QR", "QR_HH")
    }

    np.testing.assert_allclose(
        results["QR"], results["QR_HH"], atol=1e-12,
        err_msg=f"{model}: the two QR implementations disagree",
    )
    np.testing.assert_allclose(
        results["ER"], results["QR"], atol=1e-3,
        err_msg=f"{model}: Eckmann-Ruelle disagrees with QR",
    )


def test_er_method_rejected_above_two_dimensions():
    """
    The Eckmann-Ruelle method is derived for two-dimensional maps, and asking
    for it on a larger system must fail loudly rather than return something
    plausible.
    """
    ds = DDS(model="4d symplectic map")
    ds.set_parameters([0.5, 0.3, 0.1])

    with pytest.raises(ValueError, match="only valid for 2 dimensional"):
        ds.lyapunov([0.1, 0.2, 0.3, 0.4], 1_000, method="ER")


def test_finite_time_lyapunov_uses_the_requested_method():
    """
    finite_time_lyapunov must use the method that is passed. It used to replace
    "QR" with "ER" on two-dimensional maps and to reject "ER" by name.

    QR and QR_HH start every window from the same deviation vectors, so their
    window values agree to round-off. ER starts from different vectors, so over
    windows of 200 iterations it departs from them visibly.
    """
    ds = DDS(model="standard map")
    ds.set_parameters([1.5])
    u = [0.05, 0.05]

    windows = {
        method: ds.finite_time_lyapunov(u, 10_000, 200, method=method)
        for method in ("ER", "QR", "QR_HH")
    }

    np.testing.assert_allclose(windows["QR"], windows["QR_HH"], atol=1e-10)
    assert np.abs(windows["ER"] - windows["QR"]).max() > 1e-6
    np.testing.assert_allclose(
        ds.finite_time_lyapunov(u, 10_000, 200), windows["QR"], atol=0
    )


def test_finite_time_lyapunov_er_rejected_above_two_dimensions():
    ds = DDS(model="4d symplectic map")
    ds.set_parameters([0.5, 0.3, 0.1])

    with pytest.raises(ValueError, match="only valid for 2 dimensional"):
        ds.finite_time_lyapunov([0.1, 0.2, 0.3, 0.4], 1_000, 100, method="ER")


# --------------------------------------------------------------------------
# 3. Reference values for chaotic orbits
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "model, params, u, reference",
    [
        # The logistic map at r = 4 is conjugate to the tent map, whose
        # exponent is ln 2 exactly. The orbit is chaotic, so the computed value
        # is a fluctuating average that only approaches it.
        ("logistic map", 4.0, [0.1234], [np.log(2)]),
        # Henon at the classical parameters; widely quoted values.
        ("henon map", [1.4, 0.3], [0.1, 0.1], [0.41922, -1.62319]),
    ],
    ids=["logistic map r=4", "henon map"],
)
def test_reference_values_for_chaotic_orbits(model, params, u, reference):
    """
    Chaotic orbits reproduce their published exponents to about three decimals.

    The tolerance is loose on purpose. A finite-time Lyapunov exponent is an
    average over a fluctuating quantity, so its error does not fall off
    smoothly with run length: for the Henon map the error here is around 6e-05
    at 100000 iterations but around 8e-04 at 400000. Tightening the tolerance
    would buy no extra sensitivity and would make the test fail at random.

    These are not marked slow. Almost all of this file's runtime is Numba
    compiling a fresh specialisation of the tangent-space kernels for each
    map, not the iteration itself, so raising or lowering the iteration count
    barely moves the total.
    """
    got = exponents(model, params, u, 100_000, transient_time=1_000)

    np.testing.assert_allclose(
        got, reference, atol=2e-3,
        err_msg=f"{model}: exponents differ from the published values",
    )


# The seed of the random deviation vectors used by the QR methods.


@pytest.mark.parametrize("method", ["QR", "QR_HH"])
def test_lyapunov_seed_sets_the_deviation_vectors(method):
    ds = DDS(model="henon map")
    ds.set_parameters([1.4, 0.3])
    u = [0.1, 0.1]

    default = ds.lyapunov(u, 50, method=method, return_history=True)
    explicit = ds.lyapunov(u, 50, method=method, return_history=True, seed=13121989)
    other = ds.lyapunov(u, 50, method=method, return_history=True, seed=1)

    np.testing.assert_array_equal(default, explicit)
    assert not np.array_equal(default, other)


@pytest.mark.parametrize("method", ["QR", "QR_HH"])
def test_finite_time_lyapunov_seed_sets_the_deviation_vectors(method):
    ds = DDS(model="standard map")
    ds.set_parameters([1.5])
    u = [0.05, 0.05]

    default = ds.finite_time_lyapunov(u, 1000, 10, method=method)
    explicit = ds.finite_time_lyapunov(u, 1000, 10, method=method, seed=13121989)
    other = ds.finite_time_lyapunov(u, 1000, 10, method=method, seed=1)

    np.testing.assert_array_equal(default, explicit)
    assert not np.array_equal(default, other)


def test_seed_must_be_an_integer():
    ds = DDS(model="henon map")
    ds.set_parameters([1.4, 0.3])
    with pytest.raises(TypeError, match="seed"):
        ds.lyapunov([0.1, 0.1], 10, seed=1.5)
    with pytest.raises(TypeError, match="seed"):
        ds.finite_time_lyapunov([0.1, 0.1], 100, 10, seed=1.5)


# num_exponents must be a positive integer no larger than the dimension.


@pytest.mark.parametrize(
    "num_exponents, error",
    [(0, ValueError), (-1, ValueError), (3, ValueError), (1.5, TypeError), (True, TypeError), ("2", TypeError)],
)
def test_finite_time_lyapunov_rejects_invalid_num_exponents(num_exponents, error):
    ds = DDS(model="henon map")
    ds.set_parameters([1.4, 0.3])
    with pytest.raises(error, match="num_exponents"):
        ds.finite_time_lyapunov([0.1, 0.1], 100, 10, num_exponents=num_exponents)


@pytest.mark.parametrize(
    "num_exponents, error",
    [(0, ValueError), (-1, ValueError), (3, ValueError), (1.5, TypeError), (True, TypeError), ("2", TypeError)],
)
def test_lyapunov_rejects_invalid_num_exponents(num_exponents, error):
    ds = DDS(model="henon map")
    ds.set_parameters([1.4, 0.3])
    with pytest.raises(error, match="num_exponents"):
        ds.lyapunov([0.1, 0.1], 100, num_exponents=num_exponents)


# finite_time may be as long as the iterations left after the transient, which
# gives a single window, and no longer.


@pytest.mark.parametrize(
    "total_time, finite_time, transient_time",
    [(100, 80, None), (100, 100, None), (100, 60, 30), (100, 70, 30)],
)
def test_finite_time_lyapunov_accepts_a_single_window(total_time, finite_time, transient_time):
    ds = DDS(model="standard map")
    ds.set_parameters([1.5])
    exponents = ds.finite_time_lyapunov(
        [0.05, 0.05], total_time, finite_time, transient_time=transient_time
    )
    assert exponents.shape == (1, 2)


@pytest.mark.parametrize(
    "total_time, finite_time, transient_time",
    [(100, 101, None), (100, 50, 60), (100, 71, 30)],
)
def test_finite_time_lyapunov_rejects_windows_longer_than_the_iterations_left(
    total_time, finite_time, transient_time
):
    ds = DDS(model="standard map")
    ds.set_parameters([1.5])
    with pytest.raises(ValueError, match="total_time - transient_time"):
        ds.finite_time_lyapunov(
            [0.05, 0.05], total_time, finite_time, transient_time=transient_time
        )


# The deviation vectors are carried from one window to the next, so the
# windows are consecutive pieces of one computation: their mean is the
# exponent over the whole interval, and methods that differ only in how they
# orthonormalize give the same windows once their frames have aligned.


@pytest.mark.parametrize(
    "method, num_exponents", [("QR", 2), ("QR_HH", 2), ("ER", 2), ("ER", 1)]
)
@pytest.mark.parametrize("K, finite_time", [(1.5, 200), (0.5, 2)])
def test_finite_time_windows_average_to_the_exponent(method, num_exponents, K, finite_time):
    ds = DDS(model="standard map")
    ds.set_parameters([K])
    u = [0.05, 0.05]
    total_time = 20_000

    windows = ds.finite_time_lyapunov(
        u, total_time, finite_time, method=method, num_exponents=num_exponents
    )
    exponents = ds.lyapunov(u, total_time, method=method, num_exponents=num_exponents)

    np.testing.assert_allclose(windows.mean(axis=0), exponents, rtol=0, atol=1e-12)


def test_finite_time_windows_agree_between_methods():
    ds = DDS(model="standard map")
    ds.set_parameters([1.5])
    u = [0.05, 0.05]
    windows = {
        method: ds.finite_time_lyapunov(u, 20_000, 200, method=method)
        for method in ("QR", "QR_HH", "ER")
    }
    # The first window still depends on the initial frame of each method.
    np.testing.assert_allclose(windows["QR_HH"][1:], windows["QR"][1:], rtol=0, atol=1e-10)
    np.testing.assert_allclose(windows["ER"][1:], windows["QR"][1:], rtol=0, atol=1e-10)


# The Jacobian of each iteration is evaluated at the state it starts from.


@njit
def stretching_map(u, parameters):
    return np.array([np.sin(3.0 * u[0]) + 0.3 * u[1], 0.5 * u[0]])


@njit
def stretching_map_jacobian(u, parameters, *args):
    # Not the derivative of the map, only a matrix whose determinant varies.
    return np.array([[3.0 * np.cos(3.0 * u[0]), 0.3], [0.5, 0.2 * (u[0] + 2.0)]])


@pytest.mark.parametrize("transient_time", [None, 4])
@pytest.mark.parametrize("method", ["ER", "QR", "QR_HH"])
def test_exponents_use_the_jacobian_at_the_start_of_each_iteration(
    method, transient_time
):
    """
    The exponents add up to the mean of ln|det J(u_n)| for any starting
    vectors. With a determinant that depends on the state, the sum shows which
    states were used: u_0, ..., u_{N-1}, and not the last one, u_N. The
    Jacobian does not have to be the one of the map for this.
    """
    u0, total_time = np.array([0.4, 0.2]), 12
    start = 0 if transient_time is None else transient_time
    states = [u0]
    for _ in range(total_time):
        states.append(stretching_map.py_func(states[-1], None))
    log_det = [
        np.log(abs(np.linalg.det(stretching_map_jacobian.py_func(u, None))))
        for u in states[start:total_time]
    ]

    ds = DDS(
        mapping=stretching_map,
        jacobian=stretching_map_jacobian,
        system_dimension=2,
        parameters=[0.0],
    )
    common = dict(method=method, transient_time=transient_time)
    spectrum, last_state = ds.lyapunov(
        u0, total_time, return_last_state=True, **common
    )
    windows = ds.finite_time_lyapunov(u0, total_time, 4, **common)

    np.testing.assert_allclose(spectrum.sum(), np.mean(log_det), atol=1e-12)
    np.testing.assert_allclose(last_state, states[-1], atol=1e-14)
    np.testing.assert_allclose(
        windows.sum(axis=1),
        np.reshape(log_det, (-1, 4)).mean(axis=1),
        atol=1e-12,
    )


def test_one_dimensional_exponent_starts_at_the_initial_condition():
    """x = 0.5 is the critical point of the logistic map, where f' = 0."""
    ds = DDS(model="logistic map")
    ds.set_parameters([3.9])

    x, total = 0.2, 0.0
    for _ in range(10):
        total += np.log(abs(3.9 * (1.0 - 2.0 * x)))
        x = 3.9 * x * (1.0 - x)
    np.testing.assert_allclose(ds.lyapunov(0.2, 10), total / 10, atol=1e-13)

    assert ds.lyapunov(0.5, 100) == -np.inf
    assert np.isfinite(ds.lyapunov(0.5, 100, transient_time=1))
