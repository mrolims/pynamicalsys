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

Chaotic indicators
~~~~~~~~~~~~~~~~~~

The methods described in :doc:`Lyapunov exponents <dds_lyapunov>`, :doc:`Covariant Lyapunov vectors <dds_clv>`, and :doc:`Alignment indices <dds_alignment_indices>` also work on non-autonomous maps. The indicators describe the iterations from ``initial_time`` to ``initial_time + total_time``. When a parameter drifts, they generally do not converge as ``total_time`` grows, because the map itself keeps changing, so compare values computed over the same iterations.

The examples in this section follow the analysis of `Grime et al. (2026) <https://doi.org/10.1063/5.0307494>`_, who compute the largest exponent of each orbit of an ensemble, here for the drifting standard nontwist map. They pass the Jacobian of the map, which is faster and more accurate than finite differences.

Color the snapshot torus by the largest exponent of each orbit up to that iteration:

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


    @njit
    def nontwist_drift_jacobian(n, u, parameters):
        a, b0, v = parameters
        b = b0 + v * n
        y = u[1] - b * np.sin(2 * np.pi * u[0])
        dy_dx = -2 * np.pi * b * np.cos(2 * np.pi * u[0])
        return np.array(
            [[1.0 - 2 * a * y * dy_dx, -2 * a * y], [dy_dx, 1.0]]
        )


    system = nadds(
        nontwist_drift,
        system_dimension=2,
        jacobian=nontwist_drift_jacobian,
        number_of_parameters=3,
    )

    a, b0, bf, N = 0.345, 0.3, 1.0, 100
    drift = [a, b0, (bf - b0) / N]
    times = [60, 80, 100]
    shearless = system.trajectory(
        [-0.25, -b0 / 2], 20_000, parameters=[a, b0, 0.0]
    )
    snapshots = system.trajectory(
        shearless, times[-1], parameters=drift, sample_times=times
    )
    exponents = np.array(
        [
            system.lyapunov(
                u,
                times[-1],
                parameters=drift,
                num_exponents=1,
                return_history=True,
                sample_times=times,
            )
            for u in shearless
        ]
    )

    ps = PlotStyler()
    ps.apply_style()
    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4.2), sharey=True, layout="constrained"
    )
    for i, ax in enumerate(axes):
        points = ax.scatter(
            snapshots[:, i, 0],
            snapshots[:, i, 1],
            c=exponents[:, i],
            s=1.0,
            edgecolor="none",
            cmap="nipy_spectral",
            vmin=0.0,
            vmax=0.2,
        )
        ax.set_xlim(-0.5, 0.5)
        ax.set_ylim(-1.0, 1.0)
        ax.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
        ax.set_xlabel("$x$")
        ax.set_title(f"$n = {times[i]}$")
    axes[0].set_ylabel("$y$")
    fig.colorbar(points, ax=axes, label=r"$\lambda_1$", extend="both")
    plt.show()

.. figure:: images/nontwist_drift_lyapunov_snapshots.png
    :align: center
    :width: 100%

    Snapshot torus for :math:`b_n` going from 0.3 to 1.0 in :math:`N = 100` iterations, colored by the largest Lyapunov exponent of each orbit up to iteration :math:`n`. Values outside the color scale take the colors at its ends.

The orbits start on the same curve, but their exponents differ. At :math:`n = 100`, the orbits that have left the central region have the largest ones.

The largest exponent on a grid of initial conditions shows where the orbits that separate slowly start:

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    from joblib import Parallel, delayed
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


    @njit
    def nontwist_drift_jacobian(n, u, parameters):
        a, b0, v = parameters
        b = b0 + v * n
        y = u[1] - b * np.sin(2 * np.pi * u[0])
        dy_dx = -2 * np.pi * b * np.cos(2 * np.pi * u[0])
        return np.array(
            [[1.0 - 2 * a * y * dy_dx, -2 * a * y], [dy_dx, 1.0]]
        )


    system = nadds(
        nontwist_drift,
        system_dimension=2,
        jacobian=nontwist_drift_jacobian,
        number_of_parameters=3,
    )

    a, b0, bf, N = 0.345, 0.3, 1.0, 100
    drift = [a, b0, (bf - b0) / N]
    shearless = system.trajectory(
        [-0.25, -b0 / 2], 20_000, parameters=[a, b0, 0.0]
    )

    grid_size = 400
    x_values = np.linspace(-0.5, 0.5, grid_size)
    y_values = np.linspace(-1.0, 1.0, grid_size)
    result = Parallel(n_jobs=-1)(
        delayed(system.lyapunov)(
            [x, y], N, parameters=drift, num_exponents=1
        )
        for x in x_values
        for y in y_values
    )
    exponents = np.array(result).reshape(grid_size, grid_size)

    ps = PlotStyler()
    ps.apply_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    mesh = ax.pcolormesh(
        x_values,
        y_values,
        exponents.T,
        cmap="nipy_spectral",
        shading="auto",
    )
    ax.plot(
        shearless[:, 0], shearless[:, 1], "o", color="white", ms=1, mew=0
    )
    fig.colorbar(mesh, ax=ax, label=r"$\lambda_1$")
    ax.set_xlabel("$x_0$")
    ax.set_ylabel("$y_0$")
    fig.tight_layout()
    plt.show()

.. figure:: images/nontwist_drift_lyapunov_grid.png
    :align: center
    :width: 80%

    The largest exponent after :math:`N = 100` iterations on a grid of initial conditions, and the shearless curve of the map with fixed :math:`b = 0.3` (white).

The shearless curve lies in the region of small exponents.

Escape and transport
~~~~~~~~~~~~~~~~~~~~

The methods of :doc:`Escape dynamics <dds_escape>` and :doc:`Transport and diffusion <dds_transport>` take the same arguments for non-autonomous maps. An escape time counts the iterations from the initial condition, which is at ``initial_time``.

In the standard nontwist map with :math:`a = 0.345`, the shearless curve breaks up at :math:`b \approx 0.83`. Below this value it is a barrier that orbits cannot cross. Compare the map with fixed :math:`b = 0.83` with two drifts over :math:`N = 500` iterations that cross this value halfway. An orbit escapes when it leaves :math:`|y| \leq 1`, and :math:`x` is not limited:

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    from joblib import Parallel, delayed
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

    a, N = 0.345, 500
    scenarios = [(0.83, 0.83), (0.73, 0.93), (0.63, 1.03)]
    region = [[-np.inf, np.inf], [-1.0, 1.0]]

    grid_size = 400
    x_values = np.linspace(-0.5, 0.5, grid_size)
    y_values = np.linspace(-1.0, 1.0, grid_size)

    ps = PlotStyler()
    ps.apply_style()
    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4.2), sharey=True, layout="constrained"
    )
    for ax, (b0, bf) in zip(axes, scenarios):
        result = Parallel(n_jobs=-1)(
            delayed(system.escape_analysis)(
                [x, y],
                N,
                region,
                parameters=[a, b0, (bf - b0) / N],
                escape="exiting",
            )
            for x in x_values
            for y in y_values
        )
        escape_times = np.array(result)[:, 1].reshape(grid_size, grid_size)
        mesh = ax.pcolormesh(
            x_values,
            y_values,
            escape_times.T,
            cmap="inferno",
            vmin=0,
            vmax=N,
            shading="auto",
        )
        ax.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
        ax.set_xlabel("$x_0$")
        ax.set_title(f"$b_0 = {b0}$, $b_f = {bf}$")
    axes[0].set_ylabel("$y_0$")
    fig.colorbar(mesh, ax=axes, label="Escape time")
    plt.show()

.. figure:: images/nontwist_drift_escape_times.png
    :align: center
    :width: 100%

    Escape times on a grid of initial conditions. Orbits that do not escape have an escape time of 500.

When :math:`b_n` starts lower, the orbits that start near the shearless curve take longer to escape, because the barrier still exists during the first iterations.

The mean squared displacement of an ensemble that starts on the line :math:`y = 0` shows the same delay:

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

    a, N = 0.345, 500
    scenarios = [(0.83, 0.83), (0.73, 0.93), (0.63, 1.03)]
    colors = ["blue", "green", "red"]

    x0 = np.linspace(-0.5, 0.5, 100_000, endpoint=False)
    ensemble = np.column_stack((x0, np.zeros_like(x0)))
    times = np.arange(1, N + 1)

    ps = PlotStyler()
    ps.apply_style()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (b0, bf), color in zip(scenarios, colors):
        displacement = system.mean_squared_displacement(
            ensemble, N, parameters=[a, b0, (bf - b0) / N]
        )
        ax.plot(
            times,
            displacement,
            color=color,
            label=f"$b_0 = {b0}$, $b_f = {bf}$",
        )
    ax.set_xlim(0, N)
    ax.set_ylim(0, 160)
    ax.set_xlabel("$n$")
    ax.set_ylabel(r"$\langle(\Delta y)^2\rangle$")
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()

.. figure:: images/nontwist_drift_msd.png
    :align: center
    :width: 80%

    Mean squared displacement for fixed :math:`b = 0.83` (blue) and for the two drifts (green and red).

For fixed :math:`b`, the displacement grows linearly. With a drift, it grows slowly at first and then faster and faster, because :math:`b_n` sets the size of the steps in :math:`y`.

Available methods
~~~~~~~~~~~~~~~~~

These methods are available:

- ``step``, ``trajectory``, and ``bifurcation_diagram``
- ``lyapunov``, ``finite_time_lyapunov``, ``CLV``, and ``CLV_angles``
- ``SALI``, ``LDI``, ``GALI``, ``FLI``, and ``MEGNO``
- ``escape_analysis`` and ``survival_probability``
- ``diffusion_coefficient``, ``average_in_time``, ``cumulative_average``, ``root_mean_squared``, ``mean_squared_displacement``, and ``ensemble_time_average``
- ``recurrence_times``, ``recurrence_matrix``, ``recurrence_time_entropy``, and ``finite_time_recurrence_time_entropy``
- ``hurst_exponent`` and ``finite_time_hurst_exponent``

``trajectory`` returns an ensemble with shape ``(num_initial_conditions, sample_size, system_dimension)`` by default. Pass ``concatenate=True`` to join the trajectories into one array.

The recurrence methods compare only the coordinates of the states, so a state recurs when the orbit comes back to it at any iteration number.

Fixed points, periodic orbits, invariant sets, and rotation numbers are not defined for a map that changes at every iteration, so the methods that compute them, including ``build_pseudo_orbit``, raise ``NotImplementedError``. So do ``available_models`` and ``info``, because there are no built-in non-autonomous models.

References
~~~~~~~~~~

.. container:: references-list

    - M\. V\. de Moraes, I\. L\. Caldas, and Y\. Elskens, `Non-autonomous standard nontwist map <https://doi.org/10.1016/j.chaos.2025.116492>`_, Chaos, Solitons and Fractals 198, 116492 (2025).
    - G\. C\. Grime, I\. L\. Caldas, and P\. J\. Morrison, `Parameter-drift models for plasma physics <https://doi.org/10.1063/5.0307494>`_, Physics of Plasmas 33, 010901 (2026).
