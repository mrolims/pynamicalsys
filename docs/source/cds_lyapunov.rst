Lyapunov exponents
------------------

Lyapunov exponents quantify the average exponential growth or contraction of infinitesimal perturbations along a trajectory. For a continuous dynamical system :math:`\dot{\mathbf{x}}=\mathbf{f}(t,\mathbf{x})`, a deviation vector :math:`\mathbf{v}` evolves according to the variational equation

.. math::

    \dot{\mathbf{v}}=\mathbf{J}(t,\mathbf{x})\mathbf{v},

where :math:`\mathbf{J}` is the Jacobian of the vector field. A positive largest exponent indicates sensitive dependence on initial conditions, a negative exponent indicates contraction along its associated direction, and an exponent equal to zero corresponds to neutral evolution. A typical chaotic autonomous flow has one positive exponent, one zero exponent along the flow direction, and at least one negative exponent.

The :py:meth:`lyapunov <pynamicalsys.core.continuous_dynamical_systems.ContinuousDynamicalSystem.lyapunov>` method integrates the state and its deviation vectors together. The vectors are repeatedly orthonormalized, and the logarithmic growth factors are accumulated to estimate

.. math::

    \lambda_i=\lim_{t\rightarrow\infty}\frac{1}{t}\sum_j\log\left|R_{ii}^{(j)}\right|,

where :math:`R_{ii}^{(j)}` is a diagonal element of the triangular factor obtained at the :math:`j`-th QR decomposition. This is the standard algorithm introduced for numerical Lyapunov-spectrum calculations by Shimada and Nagashima and by Benettin et al.

The calculation requires the Jacobian. The built-in systems used here already provide one. A custom system must be created with a Jacobian whose signature is ``jacobian(time, state, parameters)``, as described in :doc:`cds_creating_ds`.

The Lyapunov spectrum of the Rössler system
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Consider the Rössler system

.. math::

    \begin{aligned}
        \dot{x} &= -y-z,\\
        \dot{y} &= x+ay,\\
        \dot{z} &= b+z(x-c).
    \end{aligned}

Use :math:`a=0.15`, :math:`b=0.2`, and :math:`c=10`, which produce a chaotic attractor:

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    from pynamicalsys import ContinuousDynamicalSystem as cds, PlotStyler

    system = cds(model="rossler system")
    system.set_parameters([0.15, 0.2, 10.0])
    system.integrator("rk45", atol=1e-12, rtol=1e-10)

    initial_state = [0.1, 0.1, 0.1]
    transient_time = 1_000.0
    total_time = 10_000.0

Request the full three-dimensional spectrum and retain its convergence history:

.. code-block:: python

    lyapunov_history = system.lyapunov(
        initial_state,
        total_time,
        transient_time=transient_time,
        num_exponents=3,
        return_history=True,
    )

With ``return_history=True``, the first column contains time and the remaining columns contain :math:`\lambda_1`, :math:`\lambda_2`, and :math:`\lambda_3`. The averages begin after ``transient_time``. The ``total_time`` argument remains the final integration time, so the exponents in this example are accumulated from :math:`t=1000` to :math:`t=10000`.

The magnitude of :math:`\lambda_3` is much larger than the magnitudes of :math:`\lambda_1` and :math:`\lambda_2`, so plotting the three raw values on one linear axis would compress the two exponents near zero. The ``rescale`` array leaves :math:`\lambda_1` and :math:`\lambda_2` unchanged and multiplies :math:`\lambda_3` by :math:`0.05` only for visualization. This places the convergence of all three curves on a readable scale without modifying ``lyapunov_history`` or the reported numerical values:

.. code-block:: python

    time = lyapunov_history[:, 0]
    exponents = lyapunov_history[:, 1:]
    colors = ["darkgreen", "darkorange", "navy"]

    ps = PlotStyler()
    ps.apply_style()
    fig, ax = plt.subplots(figsize=(10, 4), sharex=True)
    rescale = np.array([1, 1, 0.05])
    for index, color in enumerate(colors):
        ax.plot(
            time,
            rescale[index] * exponents[:, index],
            color=color,
            label=rf"$\lambda_{index + 1}$",
        )

    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Lyapunov exponents")
    ax.set_xlim(transient_time, total_time)
    ax.set_ylim(-0.7, 0.2)
    ax.legend(loc="center right", frameon=False)
    fig.tight_layout()
    plt.show()

.. figure:: images/continuous_rossler_lyapunov.png
    :align: center
    :width: 100%

    Convergence of the three Lyapunov exponents of the chaotic Rössler system, with :math:`\lambda_3` multiplied by :math:`0.05` in the plot.

Final values and the largest exponent
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The final row of ``lyapunov_history`` provides the spectrum at the end of the calculation:

.. code-block:: python

    lyapunov_exponents = lyapunov_history[-1, 1:]
    lyapunov_exponents

.. code-block:: text

    array([ 8.81624702e-02,  1.24379573e-04, -9.79973791e+00])

When only the largest exponent is needed, set ``num_exponents=1`` and leave ``return_history=False``. This uses the dedicated single-vector calculation and returns a scalar:

.. code-block:: python

    largest_exponent = system.lyapunov(
        initial_state,
        total_time,
        transient_time=transient_time,
        num_exponents=1,
    )
    largest_exponent

.. code-block:: text

    np.float64(0.0884644776190304)

Set ``num_exponents`` between one and the dimension of the system. If it is omitted, the complete spectrum is calculated. Without a stored history, a request for more than one exponent returns a one-dimensional array.

Parameter continuation
~~~~~~~~~~~~~~~~~~~~~~

With ``return_last_state=True``, ``lyapunov`` also returns the state of the system at the end of the integration. When the largest exponent is computed along a range of parameter values, each calculation can then start from the final state of the previous one. Only the first parameter value requires a long transient. The following ones require only a short relaxation after each small parameter change, and the calculation follows the attractor continuously as the parameter varies.

The example below computes the largest exponent of the Rössler system with :math:`a = b = 0.2` as :math:`c` increases from 2 to 6, along the period-doubling route to chaos:

.. code-block:: python

    continuation_system = cds(model="rossler system")
    continuation_system.integrator("rk45", atol=1e-10, rtol=1e-8)

    c_values = np.linspace(2.0, 6.0, 161)
    largest_exponents = np.empty_like(c_values)

    state = [0.1, 0.1, 0.1]
    for index, c in enumerate(c_values):
        if index == 0:
            transient, accumulation = 1_000.0, 1_000.0
        else:
            transient, accumulation = 100.0, 1_000.0
        largest_exponents[index], state = continuation_system.lyapunov(
            state,
            transient + accumulation,
            parameters=[0.2, 0.2, c],
            transient_time=transient,
            num_exponents=1,
            return_last_state=True,
        )

.. code-block:: python

    ps = PlotStyler()
    ps.apply_style()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(c_values, largest_exponents, "o-", color="navy", markersize=3)
    ax.axhline(0.0, color="gray", linewidth=0.8)
    ax.set_xlabel("$c$")
    ax.set_ylabel(r"$\lambda_1$")
    ax.set_xlim(c_values[0], c_values[-1])
    fig.tight_layout()
    plt.show()

.. figure:: images/continuous_rossler_lyapunov_continuation.png
    :align: center
    :width: 100%

    Largest Lyapunov exponent of the Rössler system with :math:`a = b = 0.2` as a function of :math:`c`, computed by parameter continuation.

On periodic orbits the largest exponent is the zero exponent associated with the flow direction, and it becomes positive where the attractor is chaotic.

Sampling the history
~~~~~~~~~~~~~~~~~~~~

By default, ``return_history=True`` stores one row per reorthonormalization, which for long integrations with small steps produces large arrays. The ``sample_times`` argument stores the history only at the requested times, which must lie in the interval :math:`(t_{\mathrm{transient}}, t_{\mathrm{total}}]`. With an adaptive integrator, as in the example below, the integration is adjusted to land exactly on each of them, so the first column of the result reproduces ``sample_times``. With a fixed-step integrator, each time is rounded to the nearest integration step, so that the step size stays constant, and the first column contains the times actually stored.

Logarithmically spaced sample times are convenient for following the convergence of the exponents over several decades of accumulation time. The figure below compares the full history, drawn as lines, with the values stored at the sample times, drawn as points:

.. code-block:: python

    sample_times = transient_time + np.geomspace(1.0, total_time - transient_time, 75)

    sampled_history = system.lyapunov(
        initial_state,
        total_time,
        transient_time=transient_time,
        num_exponents=3,
        return_history=True,
        sample_times=sample_times,
    )
    lyapunov_history.shape, sampled_history.shape

.. code-block:: text

    ((3657755, 4), (75, 4))

.. code-block:: python

    ps = PlotStyler()
    ps.apply_style()
    fig, ax = plt.subplots(figsize=(10, 4))
    for index, color in enumerate(colors):
        ax.plot(
            lyapunov_history[:, 0] - transient_time,
            rescale[index] * lyapunov_history[:, index + 1],
            color=color,
            label=rf"$\lambda_{index + 1}$",
        )
        ax.plot(
            sampled_history[:, 0] - transient_time,
            rescale[index] * sampled_history[:, index + 1],
            "o",
            color=color,
            markersize=4,
        )
    ax.plot([], [], "o", color="gray", markersize=4, label="Sampled")

    ax.set_xscale("log")
    ax.set_xlabel(r"Accumulation time $t - t_{\mathrm{transient}}$")
    ax.set_ylabel("Lyapunov exponents")
    ax.set_xlim(1.0, total_time - transient_time)
    ax.set_ylim(-1.1, 0.45)
    ax.legend(loc="center right", ncols=4, frameon=False)
    fig.tight_layout()
    plt.show()

.. figure:: images/continuous_rossler_lyapunov_sampled.png
    :align: center
    :width: 100%

    Convergence of the three Lyapunov exponents of the chaotic Rössler system. Lines show the full history and points show the values stored at 75 logarithmically spaced sample times. :math:`\lambda_3` is multiplied by :math:`0.05` in the plot.

Numerical options
~~~~~~~~~~~~~~~~~

``method``
    ``"QR"`` uses the package's modified Gram-Schmidt implementation and is the default. ``"QR_HH"`` uses ``numpy.linalg.qr`` with Householder reflections. This option applies when more than one exponent is calculated.

``log_base``
    The default value is :math:`e`, so the exponents are measured using natural logarithms. Set ``log_base=2`` to express the rates in bits per unit time. Changing the base rescales the numerical values but does not change their signs.

``seed``
    The seed initializes the deviation vectors. For a sufficiently converged calculation, the estimated exponents should not depend materially on this initial orientation.

``deviation_vectors``
    Initial deviation vectors, one per row, with shape ``(num_exponents, d)``. They must be linearly independent, and they are orthonormalized starting from the first one. With ``num_exponents=1`` a single vector is enough. When they are given, ``seed`` is not used.

``qr_interval``
    The number of accepted integration steps between successive reorthonormalizations of the deviation vectors. The default ``1`` reorthonormalizes after every step. Larger values reduce the cost of the QR decompositions, which is relevant for high-dimensional systems. Values greater than ``1`` require a fixed-step integrator, because the step-size control of an adaptive integrator loses accuracy on deviation vectors that are not reorthonormalized at every step.

Reliable estimates require a sufficiently long accumulation interval and appropriate integrator settings. Compare results obtained with longer integration times, smaller fixed steps, or tighter adaptive tolerances before drawing conclusions from small exponents.

References
~~~~~~~~~~

.. container:: references-list

    - I\. Shimada and T\. Nagashima, `A Numerical Approach to Ergodic Problem of Dissipative Dynamical Systems <https://doi.org/10.1143/PTP.61.1605>`_, Progress of Theoretical Physics 61, 1605-1616 (1979).
    - G\. Benettin, L\. Galgani, A\. Giorgilli, and J\.-M\. Strelcyn, `Lyapunov Characteristic Exponents for Smooth Dynamical Systems and for Hamiltonian Systems, Part 1: Theory <https://doi.org/10.1007/BF02128236>`_, Meccanica 15, 9-20 (1980).
