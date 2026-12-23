Mean Exponential Growth factor of Nearby Orbits
-----------------------------------------------

The Mean Exponential Growth factor of Nearby Orbits (MEGNO), introduced by `Cincotta and Simó (2000) <https://doi.org/10.1051/aas:2000108>`_, averages the growth of a deviation vector and gives more weight to later times. Let :math:`\mathbf{v}(t)` be a deviation vector that evolves under the variational equations. MEGNO and its time average are (`Cincotta et al. (2003) <https://doi.org/10.1016/S0167-2789%2803%2900103-9>`_)

.. math::

    Y(t)=\frac{2}{t}\int_0^t\frac{\dot{v}(s)}{v(s)}\,s\,ds,
    \qquad
    \overline{Y}(t)=\frac{1}{t}\int_0^tY(s)\,ds,

where :math:`v(s)=\left\|\mathbf{v}(s)\right\|`.

Their behavior depends on the trajectory:

- On a quasiperiodic trajectory of a conservative flow, :math:`Y` oscillates around 2 and :math:`\overline{Y}` tends to 2. The :doc:`MEGNO page for Hamiltonian systems <hs_megno>` shows this case.
- On a chaotic trajectory with largest Lyapunov exponent :math:`\lambda_1`, :math:`Y\approx\lambda_1t` and :math:`\overline{Y}\approx\lambda_1t/2`.
- On a stable limit cycle the vector stays bounded, and :math:`\overline{Y}` tends to 0.
- Near a stable fixed point the vector shrinks exponentially, and both values decrease linearly.

Periodic and chaotic trajectories
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Compute MEGNO for a periodic and for a chaotic trajectory of the Rössler system with :py:meth:`MEGNO <pynamicalsys.core.continuous_dynamical_systems.ContinuousDynamicalSystem.MEGNO>`:

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    from pynamicalsys import ContinuousDynamicalSystem as cds, PlotStyler

    system = cds(model="rossler system")
    system.integrator("rk4", time_step=0.01)

    initial_state = [0.0, 0.1, 0.0]
    parameters = [[0.2, 0.2, 2.5], [0.2, 0.2, 5.7]]
    transient_time = 1_000.0
    total_time = 3_000.0

    megno_histories = [
        system.MEGNO(
            initial_state,
            total_time,
            parameters=values,
            transient_time=transient_time,
            return_history=True,
        )
        for values in parameters
    ]

The deviation vector starts at the end of the transient, and :math:`t` in the definitions is counted from there. With ``return_history=True``, the columns contain the time measured from the initial condition, :math:`Y`, and :math:`\overline{Y}`. The default returns only the final ``[time, Y, mean_Y]``.

.. code-block:: python

    titles = ["Periodic, $c=2.5$", "Chaotic, $c=5.7$"]

    ps = PlotStyler()
    ps.apply_style()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for i, history in enumerate(megno_histories):
        time, megno, mean_megno = history.T
        ax[i].plot(time, megno, color="red", lw=0.5, label="$Y$")
        ax[i].plot(time, mean_megno, color="black", label=r"$\overline{Y}$")
        ax[i].set_title(titles[i])
        ax[i].set_xlabel("Time $t$")
    ax[0].set_xlim(transient_time, total_time)
    ax[0].set_ylim(-2, 2)
    ax[1].legend(frameon=False)
    fig.tight_layout()
    plt.show()

.. figure:: images/rossler_megno.png
    :align: center
    :width: 100%

    MEGNO and its time average for a periodic and for a chaotic trajectory of the Rössler system with :math:`a=b=0.2`.

On the limit cycle :math:`Y` oscillates around 0 and :math:`\overline{Y}` tends to 0. On the chaotic attractor :math:`\overline{Y}` grows at half the rate of :math:`Y`.

Largest Lyapunov exponent
~~~~~~~~~~~~~~~~~~~~~~~~~

`Cincotta and Simó (2000) <https://doi.org/10.1051/aas:2000108>`_ estimate :math:`\lambda_1` as twice the slope of a linear fit of :math:`\overline{Y}`, without the beginning of the series. They fit the last 85% of it:

.. code-block:: python

    time, _, mean_megno = megno_histories[1].T
    fit_start = transient_time + 0.15 * (total_time - transient_time)
    fitted = time >= fit_start
    slope, _ = np.polyfit(time[fitted], mean_megno[fitted], 1)

    exponent = system.lyapunov(
        initial_state,
        total_time,
        parameters=parameters[1],
        transient_time=transient_time,
        num_exponents=1,
    )
    print(2 * slope, exponent)

Both estimates are close to 0.08.

Choosing the initial deviation vector
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

MEGNO depends on the direction of :math:`\mathbf{v}(0)`. By default, ``MEGNO`` draws a random direction from ``seed``, so every trajectory starts with the same one unless ``seed`` changes. On a grid of initial conditions, a single vector can create patterns that are not in the dynamics. The largest :math:`\overline{Y}` over an orthonormal basis reduces them, as shown for the :doc:`Fast Lyapunov Indicator <cds_fli>`.

Numerical options
~~~~~~~~~~~~~~~~~

``deviation_vector``
    Initial deviation vector, with one component per variable of the system. It cannot be zero, and its length has no effect. When it is given, ``seed`` is not used.

``norm``
    Norm of the deviation vector: ``"euclidean"`` (default), ``"manhattan"``, or ``"supremum"``. The limits above do not depend on it. ``"supremum"`` takes the largest component of the vector at each time, not the largest value over time.

``transient_time``
    Integration time discarded before the deviation vector starts to evolve.

``sample_times`` and ``return_last_state``
    With ``return_history=True``, ``sample_times`` stores the history only at the requested times, and ``return_last_state`` returns the state at ``total_time``. Both behave as in ``lyapunov``, described on the :doc:`Lyapunov exponents <cds_lyapunov>` page.

``seed``
    Initializes the random deviation vector. It defaults to ``13121989``.

``time_step``, ``atol``, and ``rtol``
    Set with ``integrator``. The integrals use the trapezoidal rule on the integration steps. If an adaptive integrator takes very long steps, ``sample_times`` forces it to stop at the requested times and shortens them.

References
~~~~~~~~~~

.. container:: references-list

    - P\. M\. Cincotta and C\. Simó, `Simple tools to study global dynamics in non-axisymmetric galactic potentials - I <https://doi.org/10.1051/aas:2000108>`_, Astronomy and Astrophysics Supplement Series 147, 205-228 (2000).
    - P\. M\. Cincotta, C\. M\. Giordano, and C\. Simó, `Phase space structure of multi-dimensional systems by means of the mean exponential growth factor of nearby orbits <https://doi.org/10.1016/S0167-2789%2803%2900103-9>`_, Physica D 182, 151-178 (2003).
