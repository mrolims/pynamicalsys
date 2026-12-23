Fast Lyapunov Indicator
~~~~~~~~~~~~~~~~~~~~~~~

The Fast Lyapunov Indicator (FLI), introduced by `Froeschlé et al. (1997) <https://doi.org/10.1023/A:1008276418601>`_, detects chaos from the growth of a deviation vector over times that are too short for the largest Lyapunov exponent to converge. Let :math:`\mathbf{v}(n)` be a deviation vector that evolves under the Jacobian matrix of the map, :math:`\mathbf{v}(n+1)=\mathbf{J}(\mathbf{x}_n)\mathbf{v}(n)`. We use the definition of `Froeschlé and Lega (2000) <https://doi.org/10.1023/A:1011141018230>`_,

.. math::

    \mathrm{FLI}(n)=\ln\frac{\left\|\mathbf{v}(n)\right\|}{\left\|\mathbf{v}(0)\right\|}.

Dividing the FLI by :math:`n` gives the finite-time estimate of the largest Lyapunov exponent :math:`\lambda_1`. Without the division, the two kinds of motion separate as :math:`n` increases. On a chaotic trajectory the vector grows exponentially and :math:`\mathrm{FLI}(n)\approx\lambda_1n`. On a regular trajectory of a conservative map it grows linearly, apart from oscillations, and :math:`\mathrm{FLI}(n)` increases as :math:`\ln n`.

Chaotic and regular trajectories
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Compute the FLI of three trajectories of the standard map with :py:meth:`FLI <pynamicalsys.core.discrete_dynamical_systems.DiscreteDynamicalSystem.FLI>`. For :math:`k=0.9`, the first initial condition is in the chaotic layer around the origin, the second is in the main island, and the third is on a rotational circle:

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    from joblib import Parallel, delayed
    from pynamicalsys import DiscreteDynamicalSystem as dds, PlotStyler

    system = dds(model="standard map")
    system.set_parameters([0.9])

    initial_states = np.array([[0.05, 0.05], [0.5, 0.1], [0.5, 0.62]])
    total_time = 10_000

    fli_histories = np.array(
        [
            system.FLI(initial_state, total_time, return_history=True)
            for initial_state in initial_states
        ]
    )

With ``return_history=True``, entry ``i`` of each history is the FLI after ``i + 1`` iterations. The default returns only the final value, as a scalar.

.. code-block:: python

    colors = ["red", "blue", "green"]
    labels = ["Chaotic", "Island", "Rotational circle"]
    times = np.arange(1, total_time + 1)

    ps = PlotStyler()
    ps.apply_style()
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, history in enumerate(fli_histories):
        ax.semilogx(times, history, color=colors[i], label=labels[i])
    ax.set_xlim(1, total_time)
    ax.set_ylim(-1, 20)
    ax.set_xlabel("$n$")
    ax.set_ylabel(r"$\mathrm{FLI}$")
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()

.. figure:: images/standard_map_fli.png
    :align: center
    :width: 80%

    FLI of a chaotic trajectory and of two regular trajectories of the standard map with :math:`k=0.9`.

The chaotic trajectory leaves the plotted range after about one hundred iterations. At :math:`n=10^4` its FLI is above 1000, while both regular trajectories are still below 10. Because the regular value increases with time, there is no fixed threshold between regular and chaotic motion: compare FLI values computed with the same ``total_time``.

The oscillations come from the shape of the invariant curves. `Lega et al. (2016) <https://doi.org/10.1007/978-3-662-48410-4_2>`_ reduce them with the supremum of the FLI over time, which can be computed from the full history:

.. code-block:: python

    fli_supremum = np.maximum.accumulate(fli_histories, axis=1)

Choosing the initial deviation vector
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The FLI depends on the direction of :math:`\mathbf{v}(0)`. By default, ``FLI`` draws a random direction from ``seed``, so every trajectory starts with the same one unless ``seed`` changes. Another direction can be set with ``deviation_vector``.

On a regular trajectory of the standard map, the FLI is lowest when :math:`\mathbf{v}(0)` is tangent to the invariant curve (`Froeschlé and Lega (2000) <https://doi.org/10.1023/A:1011141018230>`_). On a grid of initial conditions, using one vector for all the trajectories therefore creates patterns that are not in the dynamics: the FLI is low where the vector is tangent to the invariant curves. `Barrio et al. (2009) <https://doi.org/10.1016/j.chaos.2007.09.084>`_ describe the same effect in the pendulum.

To reduce the dependence on the initial vector, `Guzzo and Lega (2013) <https://doi.org/10.1063/1.4807097>`_ average the FLI over two initial vectors. `Lega et al. (2016) <https://doi.org/10.1007/978-3-662-48410-4_2>`_ suggest the average or the maximum over an orthonormal basis, and use the maximum for the standard map. Compare a single vector with the maximum:

.. code-block:: python

    grid_size = 300
    grid_time = 1_000
    x_values = np.linspace(0.0, 1.0, grid_size)
    y_values = np.linspace(0.0, 1.0, grid_size)
    basis = np.eye(2)

    def fli_of_each_vector(x, y):
        return [
            system.FLI([x, y], grid_time, deviation_vector=vector)
            for vector in basis
        ]

    fli_values = Parallel(n_jobs=-1)(
        delayed(fli_of_each_vector)(x, y) for x in x_values for y in y_values
    )
    fli_values = np.array(fli_values).reshape(grid_size, grid_size, 2)

    single_vector = fli_values[:, :, 0]
    largest_value = fli_values.max(axis=2)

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
            vmax=15,
            shading="auto",
        )
        ax[i].set_title(titles[i])
        ax[i].set_xlabel("$x$")
    ax[0].set_ylabel("$y$")
    fig.colorbar(mesh, ax=ax, label=r"$\mathrm{FLI}$")
    plt.show()

.. figure:: images/standard_map_fli_grid.png
    :align: center
    :width: 100%

    FLI after 1000 iterations of the standard map with :math:`k=0.9`, with a single initial deviation vector (left) and with the largest value over an orthonormal basis (right). The color scale stops at 15, so the chaotic trajectories have the last color.

With a single vector, a line of low values crosses the main island, although the invariant curves on both sides of it are the same. With the largest value over the basis, the line disappears and the FLI varies smoothly from the center of the island to its border.

Numerical options
^^^^^^^^^^^^^^^^^

``deviation_vector``
    Initial deviation vector, with one component per coordinate of the map. It cannot be zero, and its length has no effect. When it is given, ``seed`` is not used.

``norm``
    Norm of the deviation vector: ``"euclidean"`` (default), ``"manhattan"``, or ``"supremum"``. In dimension :math:`d`, changing the norm shifts the FLI by at most :math:`\ln d`, and its growth rate stays the same. ``"supremum"`` takes the largest component of the vector at each time; it is unrelated to the supremum over time defined above.

``log_base``
    Base of the logarithm. The default is the natural logarithm. Published values are sometimes given in base 10, so check the base before comparing.

``transient_time``
    Iterations discarded before the deviation vector starts to evolve. The FLI measures the growth from the end of the transient.

``sample_times``
    With ``return_history=True``, stores the FLI only at the requested iterations, counted from the initial condition.

``seed``
    Initializes the random deviation vector. It defaults to ``13121989``.

The deviation vector is renormalized at every iteration, so long chaotic trajectories do not overflow. If it becomes exactly zero, as on a superstable orbit, the FLI is ``-inf``.

References
^^^^^^^^^^

.. container:: references-list

    - C\. Froeschlé, E\. Lega, and R\. Gonczi, `Fast Lyapunov indicators. Application to asteroidal motion <https://doi.org/10.1023/A:1008276418601>`_, Celestial Mechanics and Dynamical Astronomy 67, 41-62 (1997).
    - C\. Froeschlé and E\. Lega, `On the structure of symplectic mappings. The fast Lyapunov indicator: a very sensitive tool <https://doi.org/10.1023/A:1011141018230>`_, Celestial Mechanics and Dynamical Astronomy 78, 167-195 (2000).
    - R\. Barrio, W\. Borczyk, and S\. Breiter, `Spurious structures in chaos indicators maps <https://doi.org/10.1016/j.chaos.2007.09.084>`_, Chaos, Solitons and Fractals 40, 1697-1714 (2009).
    - M\. Guzzo and E\. Lega, `The numerical detection of the Arnold web and its use for long-term diffusion studies in conservative and weakly dissipative systems <https://doi.org/10.1063/1.4807097>`_, Chaos 23, 023124 (2013).
    - E\. Lega, M\. Guzzo, and C\. Froeschlé, `Theory and applications of the Fast Lyapunov Indicator (FLI) method <https://doi.org/10.1007/978-3-662-48410-4_2>`_, in Chaos Detection and Predictability, Lecture Notes in Physics 915, 35-54 (2016).
