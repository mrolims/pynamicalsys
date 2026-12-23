Fast Lyapunov Indicator
-----------------------

The Fast Lyapunov Indicator (FLI), introduced by `Froeschlé et al. (1997) <https://doi.org/10.1023/A:1008276418601>`_, detects chaos from the growth of a deviation vector over times that are too short for the largest Lyapunov exponent to converge. Let :math:`\mathbf{v}(t)` be a deviation vector that evolves under the variational equations, :math:`\dot{\mathbf{v}}=\mathbf{J}(\mathbf{x}(t))\mathbf{v}`. We use the definition of `Froeschlé and Lega (2000) <https://doi.org/10.1023/A:1011141018230>`_,

.. math::

    \mathrm{FLI}(t)=\ln\frac{\left\|\mathbf{v}(t)\right\|}{\left\|\mathbf{v}(0)\right\|}.

Dividing the FLI by :math:`t` gives the finite-time estimate of the largest Lyapunov exponent :math:`\lambda_1`, so :math:`\mathrm{FLI}(t)\approx\lambda_1t` on a chaotic trajectory. The value on a regular trajectory depends on the attractor:

- On a stable limit cycle the vector stays bounded, and so does the FLI.
- Near a stable fixed point the vector shrinks exponentially, and the FLI decreases linearly.
- On an invariant torus of a conservative flow the vector grows linearly, and the FLI increases as :math:`\ln t`. The :doc:`FLI page for Hamiltonian systems <hs_fli>` shows this case.

Periodic and chaotic trajectories
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Compute the FLI of a periodic and of a chaotic trajectory of the Rössler system with :py:meth:`FLI <pynamicalsys.core.continuous_dynamical_systems.ContinuousDynamicalSystem.FLI>`:

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    from pynamicalsys import ContinuousDynamicalSystem as cds, PlotStyler

    system = cds(model="rossler system")
    system.integrator("rk4", time_step=0.01)

    initial_state = [0.0, 0.1, 0.0]
    parameters = [[0.2, 0.2, 2.5], [0.2, 0.2, 5.7]]
    transient_time = 1_000.0
    total_time = 2_000.0

    fli_histories = [
        system.FLI(
            initial_state,
            total_time,
            parameters=values,
            transient_time=transient_time,
            return_history=True,
        )
        for values in parameters
    ]

The deviation vector starts at the end of the transient, when the trajectory is already on the attractor. With ``return_history=True``, the first column contains time, measured from the initial condition, and the second contains the FLI. The default returns only the final time and value.

.. code-block:: python

    colors = ["blue", "red"]
    labels = ["Periodic, $c=2.5$", "Chaotic, $c=5.7$"]

    ps = PlotStyler()
    ps.apply_style()
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, history in enumerate(fli_histories):
        ax.plot(history[:, 0], history[:, 1], color=colors[i], label=labels[i])
    ax.set_xlim(transient_time, total_time)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel(r"$\mathrm{FLI}$")
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()

.. figure:: images/rossler_fli.png
    :align: center
    :width: 80%

    FLI of a periodic and of a chaotic trajectory of the Rössler system with :math:`a=b=0.2`.

The periodic value oscillates near zero. The chaotic value grows with slope :math:`\lambda_1\approx0.08` and reaches about 80 after 1000 time units.

Choosing the initial deviation vector
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The FLI depends on the direction of :math:`\mathbf{v}(0)`. By default, ``FLI`` draws a random direction from ``seed``, so every trajectory starts with the same one unless ``seed`` changes. On a grid of initial conditions this can create patterns that are not in the dynamics. To reduce the dependence on the initial vector, `Lega et al. (2016) <https://doi.org/10.1007/978-3-662-48410-4_2>`_ suggest the average or the maximum of the FLI over an orthonormal basis. Compute the maximum by passing each vector as ``deviation_vector``:

.. code-block:: python

    largest_fli = max(
        system.FLI(
            initial_state,
            total_time,
            parameters=parameters[1],
            transient_time=transient_time,
            deviation_vector=vector,
        )[1]
        for vector in np.eye(3)
    )

They also define the FLI with the supremum over time, which reduces its oscillations. Compute it from the full history with ``np.maximum.accumulate(history[:, 1])``.

Numerical options
~~~~~~~~~~~~~~~~~

``deviation_vector``
    Initial deviation vector, with one component per variable of the system. It cannot be zero, and its length has no effect. When it is given, ``seed`` is not used.

``norm``
    Norm of the deviation vector: ``"euclidean"`` (default), ``"manhattan"``, or ``"supremum"``. In dimension :math:`d`, changing the norm shifts the FLI by at most :math:`\ln d`, and its growth rate stays the same. ``"supremum"`` takes the largest component of the vector at each time; it is unrelated to the supremum over time defined above.

``log_base``
    Base of the logarithm. The default is the natural logarithm. Published values are sometimes given in base 10, so check the base before comparing.

``transient_time``
    Integration time discarded before the deviation vector starts to evolve.

``sample_times`` and ``return_last_state``
    With ``return_history=True``, ``sample_times`` stores the history only at the requested times, and ``return_last_state`` returns the state at ``total_time``. Both behave as in ``lyapunov``, described on the :doc:`Lyapunov exponents <cds_lyapunov>` page.

``seed``
    Initializes the random deviation vector. It defaults to ``13121989``.

``time_step``, ``atol``, and ``rtol``
    Set with ``integrator``. The deviation vector is renormalized after every accepted step, so long chaotic trajectories do not overflow.

References
~~~~~~~~~~

.. container:: references-list

    - C\. Froeschlé, E\. Lega, and R\. Gonczi, `Fast Lyapunov indicators. Application to asteroidal motion <https://doi.org/10.1023/A:1008276418601>`_, Celestial Mechanics and Dynamical Astronomy 67, 41-62 (1997).
    - C\. Froeschlé and E\. Lega, `On the structure of symplectic mappings. The fast Lyapunov indicator: a very sensitive tool <https://doi.org/10.1023/A:1011141018230>`_, Celestial Mechanics and Dynamical Astronomy 78, 167-195 (2000).
    - E\. Lega, M\. Guzzo, and C\. Froeschlé, `Theory and applications of the Fast Lyapunov Indicator (FLI) method <https://doi.org/10.1007/978-3-662-48410-4_2>`_, in Chaos Detection and Predictability, Lecture Notes in Physics 915, 35-54 (2016).
