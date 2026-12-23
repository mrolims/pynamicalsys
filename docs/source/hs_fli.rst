Fast Lyapunov Indicator
-----------------------

The Fast Lyapunov Indicator (FLI), introduced by `Froeschlé et al. (1997) <https://doi.org/10.1023/A:1008276418601>`_, detects chaos from the growth of a deviation vector over times that are too short for the largest Lyapunov exponent to converge. Let :math:`\mathbf{v}(t)` be a deviation vector that evolves under the tangent dynamics. We use the definition of `Froeschlé and Lega (2000) <https://doi.org/10.1023/A:1011141018230>`_,

.. math::

    \mathrm{FLI}(t)=\ln\frac{\left\|\mathbf{v}(t)\right\|}{\left\|\mathbf{v}(0)\right\|}.

Dividing the FLI by :math:`t` gives the finite-time estimate of the largest Lyapunov exponent :math:`\lambda_1`. Without the division, the two kinds of motion separate as :math:`t` increases. In chaotic motion the vector grows exponentially and :math:`\mathrm{FLI}(t)\approx\lambda_1t`. On an invariant torus it grows linearly, apart from oscillations, and :math:`\mathrm{FLI}(t)` increases as :math:`\ln t`.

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

Compute both histories with :py:meth:`FLI <pynamicalsys.core.hamiltonian_systems.HamiltonianSystem.FLI>`:

.. code-block:: python

    fli_histories = []
    for y in [0.1, -0.15]:
        q, p = state_on_section(y, 0.0)
        fli_histories.append(system.FLI(q, p, total_time, return_history=True))

With ``return_history=True``, the first column contains time and the second contains the FLI. The default returns only the final time and value.

.. code-block:: python

    colors = ["blue", "red"]
    labels = ["Regular, $y=0.1$", "Chaotic, $y=-0.15$"]

    ps = PlotStyler()
    ps.apply_style()
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, history in enumerate(fli_histories):
        ax.semilogx(history[:, 0], history[:, 1], color=colors[i], label=labels[i])
    ax.set_xlim(1, total_time)
    ax.set_ylim(-2, 20)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel(r"$\mathrm{FLI}$")
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()

.. figure:: images/henon_heiles_fli.png
    :align: center
    :width: 80%

    FLI of a regular and of a chaotic orbit of the Hénon-Heiles system at :math:`E=1/8`.

At :math:`t=5000` the chaotic value is above 200 and the regular one is about 6. Because the regular value increases with time, there is no fixed threshold between regular and chaotic motion: compare FLI values computed with the same ``total_time``.

The FLI is also defined with the supremum over time, which `Lega et al. (2016) <https://doi.org/10.1007/978-3-662-48410-4_2>`_ use to reduce the oscillations. Compute it from the full history with ``np.maximum.accumulate(history[:, 1])``.

Choosing the initial deviation vector
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The FLI depends on the direction of :math:`\mathbf{v}(0)`. By default, ``FLI`` draws a random direction from ``seed``, so every orbit starts with the same one unless ``seed`` changes. `Barrio et al. (2009) <https://doi.org/10.1016/j.chaos.2007.09.084>`_ show, for the pendulum and for the Hénon-Heiles system, that on a grid of initial conditions a fixed vector creates patterns that are not in the dynamics. In the pendulum, these patterns appear where the vector is tangent to the flow. They recommend the direction of the gradient of the Hamiltonian,

.. math::

    \mathbf{v}(0)=\frac{\nabla H}{\left\|\nabla H\right\|},

which is always orthogonal to the flow. Compare it with a fixed vector on the section :math:`x=0`. The components of ``deviation_vector`` follow the order :math:`(x,y,p_x,p_y)`:

.. code-block:: python

    system.integrator("svy4", time_step=0.05)

    grid_size = 200
    grid_time = 200.0
    y_values = np.linspace(-0.45, 0.7, grid_size)
    py_values = np.linspace(-0.5, 0.5, grid_size)

    def fli_of_each_vector(y, py):
        state = state_on_section(y, py)
        if state is None:
            return [np.nan, np.nan]
        q, p = state
        gradient = [0.0, y - y**2, p[0], p[1]]
        return [
            system.FLI(q, p, grid_time, deviation_vector=vector)[1]
            for vector in ([1.0, 1.0, 1.0, 1.0], gradient)
        ]

    fli_values = Parallel(n_jobs=-1)(
        delayed(fli_of_each_vector)(y, py) for y in y_values for py in py_values
    )
    fli_values = np.array(fli_values).reshape(grid_size, grid_size, 2)

.. code-block:: python

    titles = [r"$\mathbf{v}(0)\propto(1,1,1,1)$", r"$\mathbf{v}(0)\propto\nabla H$"]

    ps = PlotStyler()
    ps.apply_style()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)
    for i in range(2):
        mesh = ax[i].pcolormesh(
            y_values,
            py_values,
            fli_values[:, :, i].T,
            cmap="nipy_spectral",
            vmin=0,
            vmax=12,
            shading="auto",
        )
        ax[i].set_title(titles[i])
        ax[i].set_xlabel("$y$")
    ax[0].set_ylabel("$p_y$")
    fig.colorbar(mesh, ax=ax, label=r"$\mathrm{FLI}$")
    plt.show()

.. figure:: images/henon_heiles_fli_grid.png
    :align: center
    :width: 100%

    FLI at :math:`t=200` on the section :math:`x=0` of the Hénon-Heiles system at :math:`E=1/8`, with a fixed initial deviation vector (left) and with the gradient of the Hamiltonian (right). The color scale stops at 12, so strongly chaotic orbits have the last color.

The fixed vector leaves bands of low values inside the islands. They are not symmetric under :math:`p_y\rightarrow-p_y`, although the islands are. With the gradient, most of these bands disappear, and only faint arcs remain in the central island.

The maximum of the FLI over an orthonormal basis, suggested by `Lega et al. (2016) <https://doi.org/10.1007/978-3-662-48410-4_2>`_, also removes most of these patterns, but it needs one integration per vector.

Numerical options
~~~~~~~~~~~~~~~~~

``deviation_vector``
    Initial deviation vector with :math:`2d` components for :math:`d` degrees of freedom, first the ones along the coordinates and then the ones along the momenta. It cannot be zero, and its length has no effect. When it is given, ``seed`` is not used.

``norm``
    Norm of the deviation vector: ``"euclidean"`` (default), ``"manhattan"``, or ``"supremum"``. In dimension :math:`d`, changing the norm shifts the FLI by at most :math:`\ln d`, and its growth rate stays the same. ``"supremum"`` takes the largest component of the vector at each time; it is unrelated to the supremum over time defined above.

``log_base``
    Base of the logarithm. The default is the natural logarithm. Published values are sometimes given in base 10, so check the base before comparing.

``sample_times`` and ``return_last_state``
    With ``return_history=True``, ``sample_times`` stores the history only at the requested times, each rounded to the nearest integration step, and ``return_last_state`` returns the final coordinates and momenta. Both behave as in ``lyapunov``, described on the :doc:`Lyapunov exponents <hs_lyapunov>` page.

``seed``
    Initializes the random deviation vector. It defaults to ``13121989``.

``time_step``, ``tol``, and ``max_iter``
    Set with ``integrator``. ``tol`` and ``max_iter`` apply only to ``imp``, as described in :doc:`hs_trajectories`. The deviation vector is renormalized at every step, so long chaotic orbits do not overflow.

References
~~~~~~~~~~

.. container:: references-list

    - C\. Froeschlé, E\. Lega, and R\. Gonczi, `Fast Lyapunov indicators. Application to asteroidal motion <https://doi.org/10.1023/A:1008276418601>`_, Celestial Mechanics and Dynamical Astronomy 67, 41-62 (1997).
    - C\. Froeschlé and E\. Lega, `On the structure of symplectic mappings. The fast Lyapunov indicator: a very sensitive tool <https://doi.org/10.1023/A:1011141018230>`_, Celestial Mechanics and Dynamical Astronomy 78, 167-195 (2000).
    - R\. Barrio, W\. Borczyk, and S\. Breiter, `Spurious structures in chaos indicators maps <https://doi.org/10.1016/j.chaos.2007.09.084>`_, Chaos, Solitons and Fractals 40, 1697-1714 (2009).
    - E\. Lega, M\. Guzzo, and C\. Froeschlé, `Theory and applications of the Fast Lyapunov Indicator (FLI) method <https://doi.org/10.1007/978-3-662-48410-4_2>`_, in Chaos Detection and Predictability, Lecture Notes in Physics 915, 35-54 (2016).
