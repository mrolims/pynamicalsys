Mean Exponential Growth factor of Nearby Orbits
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Mean Exponential Growth factor of Nearby Orbits (MEGNO), introduced by `Cincotta and Simó (2000) <https://doi.org/10.1051/aas:2000108>`_, averages the growth of a deviation vector and gives more weight to later times. Let :math:`\mathbf{v}(n)` be a deviation vector that evolves under the Jacobian matrix of the map. For maps, `Cincotta et al. (2003) <https://doi.org/10.1016/S0167-2789%2803%2900103-9>`_ define a family of averages with two exponents. ``MEGNO`` uses :math:`(1,-1)`, the values of the original definition, for which MEGNO and its time average are

.. math::

    Y(n)=\frac{2}{n}\sum_{k=1}^{n}k\ln\frac{\left\|\mathbf{v}(k)\right\|}{\left\|\mathbf{v}(k-1)\right\|},
    \qquad
    \overline{Y}(n)=\frac{1}{n}\sum_{k=1}^{n}Y(k).

On a quasiperiodic trajectory of a conservative map, :math:`Y(n)` oscillates around 2 and :math:`\overline{Y}(n)` tends to 2. On a chaotic trajectory with largest Lyapunov exponent :math:`\lambda_1`, both grow linearly: :math:`Y(n)\approx\lambda_1n` and :math:`\overline{Y}(n)\approx\lambda_1n/2`.

MEGNO uses the same information as the :doc:`Fast Lyapunov Indicator <dds_fli>` (FLI). Summing by parts,

.. math::

    Y(n)=2\left[\mathrm{FLI}(n)-\frac{1}{n}\sum_{k=0}^{n-1}\mathrm{FLI}(k)\right].

The FLI of a regular trajectory increases with time, so it has to be compared with other trajectories. MEGNO has a fixed reference value, 2.

Chaotic and regular trajectories
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Compute MEGNO for three trajectories of the standard map with :py:meth:`MEGNO <pynamicalsys.core.discrete_dynamical_systems.DiscreteDynamicalSystem.MEGNO>`. For :math:`k=0.9`, the first initial condition is in the main island, the second is on a rotational circle, and the third is in the chaotic layer around the origin:

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    from joblib import Parallel, delayed
    from pynamicalsys import DiscreteDynamicalSystem as dds, PlotStyler

    system = dds(model="standard map")
    system.set_parameters([0.9])

    initial_states = np.array([[0.5, 0.1], [0.5, 0.62], [0.05, 0.05]])
    total_time = 10_000

    megno_histories = np.array(
        [
            system.MEGNO(initial_state, total_time, return_history=True)
            for initial_state in initial_states
        ]
    )

With ``return_history=True``, the columns of each history are :math:`Y` and :math:`\overline{Y}`, and row ``i`` contains the values after ``i + 1`` iterations. The default returns only the final ``[Y, mean_Y]``.

.. code-block:: python

    times = np.arange(1, total_time + 1)
    colors = ["blue", "green"]
    labels = ["Island", "Rotational circle"]

    ps = PlotStyler()
    ps.apply_style()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i in range(2):
        megno, mean_megno = megno_histories[i].T
        ax[0].semilogx(times, megno, color=colors[i], lw=0.5, alpha=0.4)
        ax[0].semilogx(times, mean_megno, color=colors[i], label=labels[i])
    ax[0].axhline(2, color="black", ls="--")
    ax[0].set_xlim(10, total_time)
    ax[0].set_ylim(-1, 5)
    ax[0].set_xlabel("$n$")
    ax[0].set_ylabel(r"$Y$, $\overline{Y}$")
    ax[0].legend(frameon=False)

    megno, mean_megno = megno_histories[2].T
    ax[1].plot(times, megno, color="red", label="$Y$")
    ax[1].plot(times, 2 * mean_megno, color="black", label=r"$2\overline{Y}$")
    ax[1].set_xlim(0, total_time)
    ax[1].set_xlabel("$n$")
    ax[1].legend(frameon=False)
    fig.tight_layout()
    plt.show()

.. figure:: images/standard_map_megno.png
    :align: center
    :width: 100%

    MEGNO in the standard map with :math:`k=0.9`. Left: :math:`Y` (light) and :math:`\overline{Y}` (dark) for two regular trajectories, with the value 2 as a dashed line. Right: :math:`Y` and :math:`2\overline{Y}` for a chaotic trajectory.

At :math:`n=10^4`, :math:`\overline{Y}` is 1.95 in the island and 1.96 on the rotational circle, while :math:`Y` still oscillates. On the chaotic trajectory :math:`\overline{Y}` is above 500. The growth is not uniform: between :math:`n\approx4000` and :math:`n\approx9000`, :math:`Y` is almost flat because the deviation vector grows more slowly. `Cincotta et al. (2003) <https://doi.org/10.1016/S0167-2789%2803%2900103-9>`_ associate such intervals with stickiness.

Close to a periodic orbit the convergence to 2 is slower, from below if the orbit is stable and from above if it is unstable (`Cincotta et al. (2003) <https://doi.org/10.1016/S0167-2789%2803%2900103-9>`_).

Choosing the initial deviation vector
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

MEGNO depends on the direction of :math:`\mathbf{v}(0)`, as the FLI does. By default, ``MEGNO`` draws a random direction from ``seed``, so every trajectory starts with the same one unless ``seed`` changes. On a grid of initial conditions, a single vector creates patterns that are not in the dynamics where it is tangent to the invariant curves. The :doc:`FLI page <dds_fli>` explains this effect and removes it with the largest value over an orthonormal basis. Do the same with :math:`\overline{Y}`:

.. code-block:: python

    grid_size = 300
    grid_time = 1_000
    x_values = np.linspace(0.0, 1.0, grid_size)
    y_values = np.linspace(0.0, 1.0, grid_size)
    basis = np.eye(2)

    def mean_megno_of_each_vector(x, y):
        return [
            system.MEGNO([x, y], grid_time, deviation_vector=vector)[1]
            for vector in basis
        ]

    mean_megno_values = Parallel(n_jobs=-1)(
        delayed(mean_megno_of_each_vector)(x, y) for x in x_values for y in y_values
    )
    mean_megno_values = np.array(mean_megno_values).reshape(grid_size, grid_size, 2)

    single_vector = mean_megno_values[:, :, 0]
    largest_value = mean_megno_values.max(axis=2)

.. code-block:: python

    titles = [r"$\mathbf{v}(0)=(1,0)$", "Largest over the basis"]

    ps = PlotStyler()
    ps.apply_style()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)
    for i, values in enumerate([single_vector, largest_value]):
        mesh = ax[i].pcolormesh(
            x_values,
            y_values,
            values.T,
            cmap="nipy_spectral",
            vmin=0,
            vmax=4,
            shading="auto",
        )
        ax[i].set_title(titles[i])
        ax[i].set_xlabel("$x$")
    ax[0].set_ylabel("$y$")
    fig.colorbar(mesh, ax=ax, label=r"$\overline{Y}$")
    plt.show()

.. figure:: images/standard_map_megno_grid.png
    :align: center
    :width: 100%

    Time average of MEGNO after 1000 iterations of the standard map with :math:`k=0.9`, with a single initial deviation vector (left) and with the largest value over an orthonormal basis (right). The color scale stops at 4, so the chaotic trajectories have the last color.

Most regular trajectories have :math:`\overline{Y}\approx2`. The line of low values across the main island disappears with the largest value over the basis. Values below 2 remain at the centers of the islands and in the rotational region. Most of them come from slow convergence and approach 2 with more iterations.

Numerical options
^^^^^^^^^^^^^^^^^

``deviation_vector``
    Initial deviation vector, with one component per coordinate of the map. It cannot be zero, and its length has no effect. When it is given, ``seed`` is not used.

``norm``
    Norm of the deviation vector: ``"euclidean"`` (default), ``"manhattan"``, or ``"supremum"``. The limits above do not depend on it. ``"supremum"`` takes the largest component of the vector at each time, not the largest value over time.

``transient_time``
    Iterations discarded before the deviation vector starts to evolve. The sums start at the end of the transient.

``sample_times``
    With ``return_history=True``, stores the values only at the requested iterations, counted from the initial condition. The time average still uses every iteration.

``seed``
    Initializes the random deviation vector. It defaults to ``13121989``.

The deviation vector is renormalized at every iteration, so long chaotic trajectories do not overflow. In dissipative maps it can shrink: on an attracting periodic orbit both values decrease linearly with time, and on a superstable orbit they are ``-inf``.

References
^^^^^^^^^^

.. container:: references-list

    - P\. M\. Cincotta and C\. Simó, `Simple tools to study global dynamics in non-axisymmetric galactic potentials - I <https://doi.org/10.1051/aas:2000108>`_, Astronomy and Astrophysics Supplement Series 147, 205-228 (2000).
    - P\. M\. Cincotta, C\. M\. Giordano, and C\. Simó, `Phase space structure of multi-dimensional systems by means of the mean exponential growth factor of nearby orbits <https://doi.org/10.1016/S0167-2789%2803%2900103-9>`_, Physica D 182, 151-178 (2003).
