Non-autonomous maps
-------------------

A non-autonomous map changes with the iteration number :math:`n`:

.. math::

    \mathbf{u}_{n+1} = \mathbf{F}(n, \mathbf{u}_n; \text{parameters}).

A common case is a parameter that drifts in time. Define these maps with :py:class:`NonAutonomousDiscreteDynamicalSystem <pynamicalsys.core.non_autonomous_discrete_dynamical_systems.NonAutonomousDiscreteDynamicalSystem>`. It works like :py:class:`DiscreteDynamicalSystem <pynamicalsys.core.discrete_dynamical_systems.DiscreteDynamicalSystem>`, and its methods take the same arguments.

The examples on this page reproduce results of `de Moraes et al. (2025) <https://doi.org/10.1016/j.chaos.2025.116492>`_ for the standard nontwist map with a parameter that grows linearly in time:

.. math::

    \begin{aligned}
        y_{n+1} &= y_n - b_n\sin(2\pi x_n), \\
        x_{n+1} &= x_n + a\left(1 - y_{n+1}^2\right) \pmod{1}, \\
        b_n &= b_0 + vn,
    \end{aligned}

with :math:`x \in [-1/2, 1/2)`. Over :math:`N` iterations, :math:`b_n` goes from :math:`b_0` to :math:`b_f`, so :math:`v = (b_f - b_0)/N`.

Creating the system
~~~~~~~~~~~~~~~~~~~

The mapping takes the iteration number first, as an integer, then the state and the parameters. Here the parameters are ``[a, b0, v]``:

.. code-block:: python

    import numpy as np
    from numba import njit
    from pynamicalsys import NonAutonomousDiscreteDynamicalSystem as nadds


    @njit
    def nontwist_drift(n, u, parameters):
        a, b0, v = parameters
        b = b0 + v * n
        y = u[1] - b * np.sin(2 * np.pi * u[0])
        x = (u[0] + a * (1.0 - y**2) + 0.5) % 1.0 - 0.5
        return np.array([x, y])


    system = nadds(
        nontwist_drift, system_dimension=2, number_of_parameters=3
    )

    trajectory = system.trajectory(
        [0.1, 0.2], 1_000, parameters=[0.345, 0.3, 0.0007]
    )

The trajectory has the same shape as for an autonomous map, here ``(1000, 2)``. With ``v = 0``, the map is the standard nontwist map with fixed :math:`b = b_0`. A Jacobian, with signature ``J(n, u, parameters)``, can be passed with the ``jacobian`` argument. Without it, the Jacobian is computed by finite differences.

The initial time
~~~~~~~~~~~~~~~~

Every orbit starts at iteration ``initial_time``, which is 0 by default. The first iteration applies the map with :math:`n` equal to ``initial_time``, the second with ``initial_time + 1``, and so on. Set it in the constructor, with ``nadds(..., initial_time=50)``, or later:

.. code-block:: python

    import numpy as np
    from numba import njit
    from pynamicalsys import NonAutonomousDiscreteDynamicalSystem as nadds


    @njit
    def nontwist_drift(n, u, parameters):
        a, b0, v = parameters
        b = b0 + v * n
        y = u[1] - b * np.sin(2 * np.pi * u[0])
        x = (u[0] + a * (1.0 - y**2) + 0.5) % 1.0 - 0.5
        return np.array([x, y])


    system = nadds(
        nontwist_drift, system_dimension=2, number_of_parameters=3
    )
    system.set_initial_time(50)

    next_state = system.step([0.1, 0.2], parameters=[0.345, 0.3, 0.0007])

Here ``step`` applies the map once with :math:`n = 50`, that is, with :math:`b_{50} = 0.335`. The ``total_time``, ``transient_time``, and ``sample_times`` arguments count iterations from the initial condition, as for autonomous maps.

Snapshot torus
~~~~~~~~~~~~~~

With a drifting parameter, a single orbit no longer traces an invariant curve. Instead, follow an ensemble of initial conditions. Place them on the shearless curve of the map with fixed :math:`b_0`, by iterating that map from the point :math:`(-1/4, -b_0/2)`, which lies on the curve. Then evolve the whole ensemble with the drift. At each iteration, the image of the ensemble is called the snapshot torus. Pass ``sample_times`` to store it only at the iterations to plot:

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    from numba import njit
    from pynamicalsys import NonAutonomousDiscreteDynamicalSystem as nadds
    from pynamicalsys import PlotStyler


    @njit
    def nontwist_drift(n, u, parameters):
        a, b0, v = parameters
        b = b0 + v * n
        y = u[1] - b * np.sin(2 * np.pi * u[0])
        x = (u[0] + a * (1.0 - y**2) + 0.5) % 1.0 - 0.5
        return np.array([x, y])


    system = nadds(
        nontwist_drift, system_dimension=2, number_of_parameters=3
    )

    a, b0, bf, N = 0.345, 0.3, 1.0, 100
    shearless = system.trajectory(
        [-0.25, -b0 / 2], 10_000, parameters=[a, b0, 0.0]
    )
    snapshots = system.trajectory(
        shearless,
        70,
        parameters=[a, b0, (bf - b0) / N],
        sample_times=[20, 70],
    )

    ps = PlotStyler(markersize=0.5, markeredgewidth=0)
    ps.apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    panels = [(shearless, 0), (snapshots[:, 0], 20), (snapshots[:, 1], 70)]
    for ax, (points, n) in zip(axes, panels):
        ax.plot(points[:, 0], points[:, 1], "o", color="red")
        ax.set_xlim(-0.5, 0.5)
        ax.set_ylim(-1.0, 1.0)
        ax.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
        ax.set_xlabel("$x$")
        ax.set_title(rf"$n = {n}$, $b_n = {b0 + (bf - b0) * n / N:.2f}$")
    axes[0].set_ylabel("$y$")
    fig.tight_layout()
    plt.show()

``snapshots`` has shape ``(10000, 2, 2)``: ``snapshots[:, 0]`` is the ensemble after 20 iterations and ``snapshots[:, 1]`` after 70.

.. figure:: images/nontwist_drift_snapshot_torus.png
    :align: center
    :width: 100%

    Snapshot torus of the standard nontwist map with :math:`a = 0.345` and :math:`b_n` going from 0.3 to 1.0 in :math:`N = 100` iterations.

At :math:`n = 20`, the snapshot torus is still a smooth curve. At :math:`n = 70`, it is stretched and folded, although the ensemble started on a single curve.

Slow drift
~~~~~~~~~~

The slower the drift, the closer the ensemble stays to the invariant curves of the map with fixed parameters. Start on the shearless curve of :math:`b_0 = 0`, the line :math:`y = 0`, let :math:`b_n` reach :math:`b_f = 0.3` in :math:`N` iterations, and compare the final snapshot torus with the shearless curve of the map with fixed :math:`b = 0.3`:

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    from numba import njit
    from pynamicalsys import NonAutonomousDiscreteDynamicalSystem as nadds
    from pynamicalsys import PlotStyler


    @njit
    def nontwist_drift(n, u, parameters):
        a, b0, v = parameters
        b = b0 + v * n
        y = u[1] - b * np.sin(2 * np.pi * u[0])
        x = (u[0] + a * (1.0 - y**2) + 0.5) % 1.0 - 0.5
        return np.array([x, y])


    system = nadds(
        nontwist_drift, system_dimension=2, number_of_parameters=3
    )

    a, b0, bf = 0.345, 0.0, 0.3
    x0 = np.linspace(-0.5, 0.5, 10_000, endpoint=False)
    initial = np.column_stack((x0, np.zeros_like(x0)))
    static = system.trajectory(
        [-0.25, -bf / 2], 10_000, parameters=[a, bf, 0.0]
    )

    ps = PlotStyler(markersize=0.5, markeredgewidth=0)
    ps.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax in axes:
        ax.plot(
            static[:, 0], static[:, 1], "o", color="black", label="Static"
        )
    colors = {50: "red", 100: "blue", 500: "green"}
    for N, color in colors.items():
        final = system.trajectory(
            initial, N, parameters=[a, b0, (bf - b0) / N], sample_times=[N]
        )[:, 0]
        for ax in axes:
            ax.plot(
                final[:, 0],
                final[:, 1],
                "o",
                color=color,
                label=f"$N = {N}$",
            )
    axes[0].set_xlim(-0.5, 0.5)
    axes[0].set_ylim(-1.0, 1.0)
    axes[0].set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
    axes[0].add_patch(
        plt.Rectangle((0.1, 0.05), 0.2, 0.2, fill=False, edgecolor="gray")
    )
    axes[1].set_xlim(0.1, 0.3)
    axes[1].set_ylim(0.05, 0.25)
    axes[1].set_xticks([0.1, 0.15, 0.2, 0.25, 0.3])
    axes[1].set_yticks([0.1, 0.15, 0.2, 0.25])
    for ax in axes:
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
    axes[0].legend(loc="upper left", markerscale=10, frameon=False)
    fig.tight_layout()
    plt.show()

.. figure:: images/nontwist_drift_adiabatic.png
    :align: center
    :width: 100%

    Final snapshot torus for :math:`b_n` going from 0 to 0.3 in :math:`N = 50` (red), 100 (blue), and 500 (green) iterations, and the shearless curve of the map with fixed :math:`b = 0.3` (black). The right panel enlarges the gray box.

For :math:`N = 500`, the final snapshot torus is close to the shearless curve of the map with fixed parameters.

Available methods
~~~~~~~~~~~~~~~~~

``step``, ``trajectory``, and ``bifurcation_diagram`` are available. Fixed points, periodic orbits, invariant manifolds, and rotation numbers are not defined for a map that changes at every iteration, so the methods that compute them raise ``NotImplementedError``. So do ``available_models`` and ``info``, because there are no built-in non-autonomous models.

References
~~~~~~~~~~

.. container:: references-list

    - M\. V\. de Moraes, I\. L\. Caldas, and Y\. Elskens, `Non-autonomous standard nontwist map <https://doi.org/10.1016/j.chaos.2025.116492>`_, Chaos, Solitons and Fractals 198, 116492 (2025).
    - G\. C\. Grime, I\. L\. Caldas, and P\. J\. Morrison, `Parameter-drift models for plasma physics <https://doi.org/10.1063/5.0307494>`_, Physics of Plasmas 33, 010901 (2026).
