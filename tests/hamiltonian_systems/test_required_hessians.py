"""
Which Hessians the tangent-space methods of HamiltonianSystem require.

The implicit midpoint method uses `hess_H`, and the separable integrators use
`hess_T` and `hess_V`.
"""

import numpy as np
import pytest

from pynamicalsys import HamiltonianSystem as HS
from pynamicalsys.hamiltonian_systems.models import (
    henon_heiles_eom,
    henon_heiles_grad_T,
    henon_heiles_grad_V,
    henon_heiles_hess_H,
)

Q = [0.0, 0.1]
P = [0.3, 0.0]
CLV_TIMES = dict(warmup_time=5.0, tail_time=5.0)
METHODS = {
    "lyapunov": {},
    "CLV": CLV_TIMES,
    "CLV_angles": dict(pairs=[(0, 1)], **CLV_TIMES),
    "SALI": {},
    "LDI": dict(k=2),
    "GALI": dict(k=2),
    "FLI": {},
    "MEGNO": {},
}


def compute(hs, method):
    return getattr(hs, method)(Q, P, 5.0, **METHODS[method])


@pytest.mark.parametrize("method", METHODS)
def test_implicit_midpoint_needs_only_eom_and_hess_H(method):
    custom = HS(
        eom=henon_heiles_eom,
        hess_H=henon_heiles_hess_H,
        degrees_of_freedom=2,
        number_of_parameters=0,
    )
    builtin = HS(model="henon heiles")
    builtin.integrator("imp")

    result, expected = compute(custom, method), compute(builtin, method)
    if not isinstance(result, tuple):
        result, expected = (result,), (expected,)
    for a, b in zip(result, expected, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("integrator", ["vv2", "svy4"])
@pytest.mark.parametrize("method", METHODS)
def test_separable_integrators_need_hess_T_and_hess_V(method, integrator):
    hs = HS(
        grad_T=henon_heiles_grad_T,
        grad_V=henon_heiles_grad_V,
        degrees_of_freedom=2,
        number_of_parameters=0,
    )
    hs.integrator(integrator)
    with pytest.raises(ValueError, match="hess_T and hess_V"):
        compute(hs, method)
