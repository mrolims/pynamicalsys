Mean Exponential Growth factor of Nearby Orbits
-----------------------------------------------

The Mean Exponential Growth factor of Nearby Orbits (MEGNO), introduced by `Cincotta and Simó (2000) <https://doi.org/10.1051/aas:2000108>`_, averages the growth of a deviation vector and gives more weight to later times. Let :math:`\mathbf{v}(t)` be a deviation vector that evolves under the tangent dynamics. MEGNO and its time average are (`Cincotta et al. (2003) <https://doi.org/10.1016/S0167-2789%2803%2900103-9>`_)

.. math::

    Y(t)=\frac{2}{t}\int_0^t\frac{\dot{v}(s)}{v(s)}\,s\,ds,
    \qquad
    \overline{Y}(t)=\frac{1}{t}\int_0^tY(s)\,ds,

where :math:`v(s)=\left\|\mathbf{v}(s)\right\|`.

On a quasiperiodic orbit, :math:`Y` oscillates around 2 and :math:`\overline{Y}` tends to 2. On a chaotic orbit with largest Lyapunov exponent :math:`\lambda_1`, :math:`Y\approx\lambda_1t` and :math:`\overline{Y}\approx\lambda_1t/2`. The harmonic oscillator is an exception among regular systems: its frequency does not depend on the energy, the deviation vector stays bounded, and :math:`\overline{Y}` tends to 0.

Regular and chaotic orbits
~~~~~~~~~~~~~~~~~~~~~~~~~~

Take two orbits of the Hénon-Heiles system at energy :math:`E=1/8`, both with :math:`x=0`, :math:`p_y=0`, and :math:`p_x>0` from the energy. The orbit with :math:`y=0.1` is on an invariant torus and the orbit with :math:`y=-0.15` is chaotic. The tangent dynamics require the Hessians of the Hamiltonian, which the built-in model provides:

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    from joblib import Parallel, delayed
    from pynamicalsys import HamiltonianSystem, PlotStyler

    system = HamiltonianSystem(model="henon heiles")
    system.integrator("svy4", time_step=0.01)

    energy = 1 / 8

    def state_on_section(y, py):
        potential = y**2 / 2 - y**3 / 3
        px_squared = 2 * (energy - potential) - py**2
        if px_squared < 0:
            return None
        return [0.0, y], [np.sqrt(px_squared), py]

    total_time = 5_000.0

Compute both histories with :py:meth:`MEGNO <pynamicalsys.core.hamiltonian_systems.HamiltonianSystem.MEGNO>`:

.. code-block:: python

    megno_histories = []
    for y in [0.1, -0.15]:
        q, p = state_on_section(y, 0.0)
        megno_histories.append(system.MEGNO(q, p, total_time, return_history=True))

With ``return_history=True``, the columns contain the time, :math:`Y`, and :math:`\overline{Y}`. The default returns only the final ``[time, Y, mean_Y]``.

.. code-block:: python

    titles = ["Regular, $y=0.1$", "Chaotic, $y=-0.15$"]

    ps = PlotStyler()
    ps.apply_style()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for i, history in enumerate(megno_histories):
        time, megno, mean_megno = history.T
        ax[i].plot(time, megno, color="red", lw=0.5, label="$Y$")
        ax[i].plot(time, mean_megno, color="black", label=r"$\overline{Y}$")
        ax[i].set_title(titles[i])
        ax[i].set_xlabel("Time $t$")
    ax[0].axhline(2, color="blue", ls="--")
    ax[0].set_xlim(0, total_time)
    ax[0].set_ylim(0, 3)
    ax[1].legend(frameon=False)
    fig.tight_layout()
    plt.show()

.. figure:: images/henon_heiles_megno.png
    :align: center
    :width: 100%

    MEGNO and its time average for a regular and for a chaotic orbit of the Hénon-Heiles system at :math:`E=1/8`. The dashed line is the value 2.

At :math:`t=5000`, :math:`\overline{Y}` is 1.97 on the regular orbit and above 100 on the chaotic one. In the intervals where :math:`Y` is almost flat on the chaotic orbit, the deviation vector grows slowly. `Cincotta et al. (2003) <https://doi.org/10.1016/S0167-2789%2803%2900103-9>`_ associate such intervals with stickiness.

Choosing the initial deviation vector
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

MEGNO depends on the direction of :math:`\mathbf{v}(0)`. By default, ``MEGNO`` draws a random direction from ``seed``, so every orbit starts with the same one unless ``seed`` changes. `Barrio et al. (2009) <https://doi.org/10.1016/j.chaos.2007.09.084>`_ show that on a grid of initial conditions a fixed vector creates patterns that are not in the dynamics in indicators based on one deviation vector, such as the FLI and MEGNO. They recommend the direction of the gradient of the Hamiltonian,

.. math::

    \mathbf{v}(0)=\frac{\nabla H}{\left\|\nabla H\right\|},

which is always orthogonal to the flow. Compare it with a fixed vector on the section :math:`x=0`. The components of ``deviation_vector`` follow the order :math:`(x,y,p_x,p_y)`:

.. code-block:: python

    system.integrator("svy4", time_step=0.05)

    grid_size = 150
    grid_time = 300.0
    y_values = np.linspace(-0.45, 0.7, grid_size)
    py_values = np.linspace(-0.5, 0.5, grid_size)

    def mean_megno_of_each_vector(y, py):
        state = state_on_section(y, py)
        if state is None:
            return [np.nan, np.nan]
        q, p = state
        gradient = [0.0, y - y**2, p[0], p[1]]
        return [
            system.MEGNO(q, p, grid_time, deviation_vector=vector)[2]
            for vector in ([1.0, 1.0, 1.0, 1.0], gradient)
        ]

    mean_megno_values = Parallel(n_jobs=-1)(
        delayed(mean_megno_of_each_vector)(y, py)
        for y in y_values
        for py in py_values
    )
    mean_megno_values = np.array(mean_megno_values).reshape(grid_size, grid_size, 2)

.. code-block:: python

    titles = [r"$\mathbf{v}(0)\propto(1,1,1,1)$", r"$\mathbf{v}(0)\propto\nabla H$"]

    ps = PlotStyler()
    ps.apply_style()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)
    for i in range(2):
        mesh = ax[i].pcolormesh(
            y_values,
            py_values,
            mean_megno_values[:, :, i].T,
            cmap="nipy_spectral",
            vmin=0,
            vmax=4,
            shading="auto",
        )
        ax[i].set_title(titles[i])
        ax[i].set_xlabel("$y$")
    ax[0].set_ylabel("$p_y$")
    fig.colorbar(mesh, ax=ax, label=r"$\overline{Y}$")
    plt.show()

.. figure:: images/henon_heiles_megno_grid.png
    :align: center
    :width: 100%

    Time average of MEGNO at :math:`t=300` on the section :math:`x=0` of the Hénon-Heiles system at :math:`E=1/8`, with a fixed initial deviation vector (left) and with the gradient of the Hamiltonian (right). The color scale stops at 4, so most chaotic orbits have the last color.

At :math:`t=300` the average has not converged completely, so the values in the islands are a little below 2. With the gradient, about 6% of the regular orbits are below 1.5. With the fixed vector the fraction is about 25%, and the low values form bands inside the islands.

Numerical options
~~~~~~~~~~~~~~~~~

``deviation_vector``
    Initial deviation vector with :math:`2d` components for :math:`d` degrees of freedom, first the ones along the coordinates and then the ones along the momenta. It cannot be zero, and its length has no effect. When it is given, ``seed`` is not used.

``norm``
    Norm of the deviation vector: ``"euclidean"`` (default), ``"manhattan"``, or ``"supremum"``. The limits above do not depend on it. ``"supremum"`` takes the largest component of the vector at each time, not the largest value over time.

``sample_times`` and ``return_last_state``
    With ``return_history=True``, ``sample_times`` stores the history only at the requested times, each rounded to the nearest integration step, and ``return_last_state`` returns the final coordinates and momenta. The time average still uses every integration step. Both behave as in ``lyapunov``, described on the :doc:`Lyapunov exponents <hs_lyapunov>` page.

``seed``
    Initializes the random deviation vector. It defaults to ``13121989``.

``time_step``, ``tol``, and ``max_iter``
    Set with ``integrator``. ``tol`` and ``max_iter`` apply only to ``imp``, as described in :doc:`hs_trajectories`. The integrals use the trapezoidal rule on the integration steps.

References
~~~~~~~~~~

.. container:: references-list

    - P\. M\. Cincotta and C\. Simó, `Simple tools to study global dynamics in non-axisymmetric galactic potentials - I <https://doi.org/10.1051/aas:2000108>`_, Astronomy and Astrophysics Supplement Series 147, 205-228 (2000).
    - P\. M\. Cincotta, C\. M\. Giordano, and C\. Simó, `Phase space structure of multi-dimensional systems by means of the mean exponential growth factor of nearby orbits <https://doi.org/10.1016/S0167-2789%2803%2900103-9>`_, Physica D 182, 151-178 (2003).
    - R\. Barrio, W\. Borczyk, and S\. Breiter, `Spurious structures in chaos indicators maps <https://doi.org/10.1016/j.chaos.2007.09.084>`_, Chaos, Solitons and Fractals 40, 1697-1714 (2009).
