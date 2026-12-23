Alignment indices
~~~~~~~~~~~~~~~~~

The Smaller Alignment Index (SALI), Generalized Alignment Index (GALI), and Linear Dependence Index (LDI) follow the evolution of normalized deviation vectors under the tangent dynamics. They measure how these vectors become aligned and provide closely related ways to distinguish regular and chaotic motion. SALI was introduced by `Skokos (2001) <https://doi.org/10.1088/0305-4470/34/47/309>`_, GALI by `Skokos et al. (2007) <https://doi.org/10.1016/j.physd.2007.04.004>`_, and LDI by `Antonopoulos and Bountis (2006) <https://arxiv.org/abs/0711.0360>`_.

Smaller Alignment Index
^^^^^^^^^^^^^^^^^^^^^^^

Let :math:`\hat{\mathbf{v}}_1(n)` and :math:`\hat{\mathbf{v}}_2(n)` be two normalized deviation vectors at iteration :math:`n`. SALI is defined as

.. math::

    \mathrm{SALI}(n)=\min\left\{\left\|\hat{\mathbf{v}}_1(n)+\hat{\mathbf{v}}_2(n)\right\|,\left\|\hat{\mathbf{v}}_1(n)-\hat{\mathbf{v}}_2(n)\right\|\right\}.

The two norms detect alignment in the same or opposite directions. Along a chaotic trajectory, both vectors approach the most unstable tangent direction and SALI decays exponentially. For a discrete system with Lyapunov exponents :math:`\lambda_1\geq\lambda_2\geq\cdots`, the asymptotic decay is

.. math::

    \mathrm{SALI}(n)\propto\exp\left[-(\lambda_1-\lambda_2)n\right].

The second exponent must be included whether it is positive, zero, or negative. This discrete-time result and its relation to the continuous-time expression are derived by `Sales et al. (2026) <https://doi.org/10.1016/j.chaos.2026.117884>`_. For regular trajectories, SALI generally remains bounded away from zero when the tangent space of the invariant object has at least two independent directions. In two-dimensional maps it can also approach zero for regular trajectories, but algebraically rather than exponentially, so the decay law must be considered.

Compute SALI for two trajectories of the four-dimensional symplectic map with :py:meth:`SALI <pynamicalsys.core.discrete_dynamical_systems.DiscreteDynamicalSystem.SALI>`:

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    from pynamicalsys import DiscreteDynamicalSystem as dds, PlotStyler

    system = dds(model="4d symplectic map")
    system.set_parameters([0.5, 0.1, 0.001])

    initial_states = np.array(
        [
            [0.5, 0.0, 0.5, 0.0],
            [3.0, 0.0, 0.5, 0.0],
        ]
    )
    total_time = 1_000_000
    sample_times = np.unique(np.logspace(0, np.log10(total_time), 1_000).astype(int))
    threshold = 1e-16

    sali_histories = []
    for initial_state in initial_states:
        sali_histories.append(
            system.SALI(
                u=initial_state,
                total_time=total_time,
                return_history=True,
                sample_times=sample_times,
                threshold=threshold,
            )
        )

The computation stops when SALI falls below ``threshold``, and the returned history then ends at the last sample time before the stop, so it can be shorter than ``sample_times``. Each history is therefore kept in a list and plotted against the sample times it covers:

.. code-block:: python

    colors = ["blue", "red"]

    ps = PlotStyler()
    ps.apply_style()
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, history in enumerate(sali_histories):
        ax.loglog(
            sample_times[: len(history)],
            history,
            color=colors[i],
            label=f"Initial state {i + 1}",
        )
    ax.set_xlim(1, total_time)
    ax.set_xlabel("$n$")
    ax.set_ylabel(r"$\mathrm{SALI}$")
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()

.. figure:: images/4d_symplectic_map_sali.png
    :align: center
    :width: 100%

    Evolution of SALI for two trajectories of the four-dimensional symplectic map.

Generalized Alignment Index
^^^^^^^^^^^^^^^^^^^^^^^^^^^

GALI extends the alignment idea to :math:`k` normalized deviation vectors. If :math:`\mathbf{V}_n\in\mathbb{R}^{d\times k}` contains these vectors as columns, the index is the volume of the :math:`k`-dimensional parallelepiped that they span:

.. math::

    \mathrm{GALI}_k(n)=\left\|\hat{\mathbf{v}}_1(n)\wedge\hat{\mathbf{v}}_2(n)\wedge\cdots\wedge\hat{\mathbf{v}}_k(n)\right\|,

where :math:`2\leq k\leq d`. For a chaotic trajectory, its decay is governed by the first :math:`k` Lyapunov exponents:

.. math::

    \mathrm{GALI}_k(n)\propto\exp\left\{-\left[(k-1)\lambda_1-\sum_{i=2}^{k}\lambda_i\right]n\right\}.

For regular trajectories, whether :math:`\mathrm{GALI}_k` remains nonzero or decays algebraically depends on :math:`k` and the dimension of the invariant torus. This geometric behavior and the decay laws were established in the original GALI paper by `Skokos et al. (2007) <https://doi.org/10.1016/j.physd.2007.04.004>`_.

The :py:meth:`GALI <pynamicalsys.core.discrete_dynamical_systems.DiscreteDynamicalSystem.GALI>` method provides three equivalent ways to compute the spanned volume:

``method="DET"``
    Forms the Gram matrix :math:`\mathbf{G}_n=\mathbf{V}_n^T\mathbf{V}_n` and computes :math:`\mathrm{GALI}_k=\sqrt{\det(\mathbf{G}_n)}`. This is the most direct expression, but the determinant becomes sensitive to rounding when the vectors are nearly aligned.

``method="QR"``
    Uses the project's modified Gram-Schmidt decomposition :math:`\mathbf{V}_n=\mathbf{Q}_n\mathbf{R}_n` and computes :math:`\mathrm{GALI}_k=\prod_i|R_{ii}|`. This is the default method.

``method="QR_HH"``
    Uses a Householder QR decomposition and the same product :math:`\prod_i|R_{ii}|`. It is generally the most numerically stable GALI option, with a higher computational cost.

Compare all three methods for :math:`k=2` using identical initial deviation vectors:

.. code-block:: python

    colors = ["blue", "orange", "green"]
    gali_methods = ["QR", "QR_HH", "DET"]
    k = 2
    gali_method_histories = []
    for method in gali_methods:
        gali_method_histories.append(
            system.GALI(
                u=initial_states[1],
                total_time=total_time,
                k=k,
                return_history=True,
                sample_times=sample_times,
                method=method,
                threshold=threshold,
            )
        )

    ps = PlotStyler()
    ps.apply_style()
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, method in enumerate(gali_methods):
        history = gali_method_histories[i]
        ax.loglog(
            sample_times[: len(history)],
            history,
            label=method,
            color=colors[i],
        )
    ax.set_xlim(1, total_time)
    ax.set_xlabel("$n$")
    ax.set_ylabel(fr"$\mathrm{{GALI}}_{k}$")
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()

.. figure:: images/4d_symplectic_map_gali_methods.png
    :align: center
    :width: 100%

    Comparison of the modified Gram-Schmidt QR, Householder QR, and Gram determinant formulations of :math:`\mathrm{GALI}_2`.

The three curves initially overlap, but the determinant formulation ends abruptly when :math:`\mathrm{GALI}_2` is approximately :math:`10^{-8}`. At that point, :math:`\det(\mathbf{V}_n^T\mathbf{V}_n)=\mathrm{GALI}_2^2` is approximately :math:`10^{-16}`, so rounding errors dominate the Gram determinant, which collapses below the threshold and stops the computation. The QR formulations operate directly on the volume through the diagonal entries of :math:`\mathbf{R}_n` and continue resolving the decay for substantially longer. This illustrates why ``DET`` is the least reliable option when the deviation vectors become strongly aligned.

GALI for different values of k
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Compute GALI for :math:`k=2`, :math:`k=3`, and :math:`k=4` for the same two initial states:

.. code-block:: python

    k_values = np.array([2, 3, 4])
    gali_histories = []
    for initial_state in initial_states:
        histories = []
        for k in k_values:
            histories.append(
                system.GALI(
                    u=initial_state,
                    total_time=total_time,
                    k=k,
                    return_history=True,
                    sample_times=sample_times,
                    method="QR_HH",
                    threshold=threshold,
                )
            )
        gali_histories.append(histories)

    colors = ["blue", "orange", "green"]

    ps = PlotStyler()
    ps.apply_style()
    fig, ax = plt.subplots(2, 1, figsize=(7, 6), sharex=True, sharey=True)
    for i in range(len(initial_states)):
        for j, k in enumerate(k_values):
            history = gali_histories[i][j]
            ax[i].loglog(
                sample_times[: len(history)],
                history,
                color=colors[j],
                label=rf"$\mathrm{{GALI}}_{k}$",
            )
        ax[i].set_ylabel(r"$\mathrm{GALI}_k$")
        ax[i].text(0.03, 0.08, f"Initial state {i + 1}", transform=ax[i].transAxes)
    ax[0].legend(frameon=False, ncol=1)
    ax[1].set_xlim(1, total_time)
    ax[1].set_xlabel("$n$")
    fig.tight_layout()
    plt.show()

.. figure:: images/4d_symplectic_map_gali.png
    :align: center
    :width: 100%

    Evolution of :math:`\mathrm{GALI}_2`, :math:`\mathrm{GALI}_3`, and :math:`\mathrm{GALI}_4` for two trajectories of the four-dimensional symplectic map.

Linear Dependence Index
^^^^^^^^^^^^^^^^^^^^^^^

LDI computes the same volume from the singular values of the normalized deviation matrix. If

.. math::

    \mathbf{V}_n=\mathbf{U}_n\mathbf{\Sigma}_n\mathbf{W}_n^T,

then the definition introduced by `Antonopoulos and Bountis (2006) <https://arxiv.org/abs/0711.0360>`_ is

.. math::

    \mathrm{LDI}_k(n)=\prod_{i=1}^{k}\sigma_i(n).

Compute :math:`\mathrm{LDI}_2`, :math:`\mathrm{LDI}_3`, and :math:`\mathrm{LDI}_4` with :py:meth:`LDI <pynamicalsys.core.discrete_dynamical_systems.DiscreteDynamicalSystem.LDI>` for the same two initial states:

.. code-block:: python

    k_values = np.array([2, 3, 4])
    ldi_histories = []
    for initial_state in initial_states:
        histories = []
        for k in k_values:
            histories.append(
                system.LDI(
                    u=initial_state,
                    total_time=total_time,
                    k=k,
                    return_history=True,
                    sample_times=sample_times,
                    threshold=threshold,
                )
            )
        ldi_histories.append(histories)

    colors = ["blue", "orange", "green"]

    ps = PlotStyler()
    ps.apply_style()
    fig, ax = plt.subplots(2, 1, figsize=(7, 6), sharex=True, sharey=True)
    for i in range(len(initial_states)):
        for j, k in enumerate(k_values):
            history = ldi_histories[i][j]
            ax[i].loglog(
                sample_times[: len(history)],
                history,
                color=colors[j],
                label=rf"$\mathrm{{LDI}}_{k}$",
            )
        ax[i].set_ylabel(r"$\mathrm{LDI}_k$")
        ax[i].text(0.03, 0.08, f"Initial state {i + 1}", transform=ax[i].transAxes)
    ax[0].legend(frameon=False, ncol=1)
    ax[1].set_xlim(1, total_time)
    ax[1].set_xlabel("$n$")
    fig.tight_layout()
    plt.show()

.. figure:: images/4d_symplectic_map_ldi.png
    :align: center
    :width: 100%

    Evolution of :math:`\mathrm{LDI}_2`, :math:`\mathrm{LDI}_3`, and :math:`\mathrm{LDI}_4` for two trajectories of the four-dimensional symplectic map.

Correspondence between GALI and LDI
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The two figures show the same behavior because GALI and LDI measure the same volume. The Gram matrix provides the direct correspondence. Since

.. math::

    \mathbf{V}_n^T\mathbf{V}_n=\mathbf{W}_n\mathbf{\Sigma}_n^T\mathbf{\Sigma}_n\mathbf{W}_n^T,

its determinant is :math:`\prod_{i=1}^{k}\sigma_i^2`. Therefore

.. math::

    \mathrm{GALI}_k(n)=\sqrt{\det\left(\mathbf{V}_n^T\mathbf{V}_n\right)}=\prod_{i=1}^{k}\sigma_i(n)=\mathrm{LDI}_k(n).

This exact identity and the common decay rate for discrete and continuous chaotic systems are derived in `Sales et al. (2026) <https://doi.org/10.1016/j.chaos.2026.117884>`_. GALI and LDI are mathematically identical for the same normalized deviation vectors, while their numerical implementations differ. GALI uses a determinant or QR factorization, and LDI uses a singular value decomposition.

Choosing the initial deviation vectors
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

By default, the indicators draw random deviation vectors from ``seed``, so every trajectory starts with the same ones unless ``seed`` changes. In two-dimensional maps this creates patterns that are not in the dynamics. On a regular trajectory SALI decays as :math:`n^{-2}`, but only as :math:`n^{-1}` if one of the initial vectors is tangent to the invariant curve (`Skokos et al. (2007) <https://doi.org/10.1016/j.physd.2007.04.004>`_). On a grid of initial conditions, SALI is therefore too large along the lines where this happens.

Set the vectors with ``deviation_vectors``, one per row. Two pairs without a common direction cannot both have a vector tangent to the same invariant curve, so the smaller of their two values does not have this problem. Compare it with a single pair in the standard map:

.. code-block:: python

    from joblib import Parallel, delayed

    standard_map = dds(model="standard map")
    standard_map.set_parameters([0.9])

    grid_size = 300
    grid_time = 1_000
    x_values = np.linspace(0.0, 1.0, grid_size)
    y_values = np.linspace(0.0, 1.0, grid_size)
    pairs = np.array(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0, 1.0], [-1.0, 1.0]],
        ]
    )

    def sali_of_each_pair(x, y):
        return [
            standard_map.SALI([x, y], grid_time, deviation_vectors=pair)
            for pair in pairs
        ]

    sali_values = Parallel(n_jobs=-1)(
        delayed(sali_of_each_pair)(x, y) for x in x_values for y in y_values
    )
    sali_values = np.array(sali_values).reshape(grid_size, grid_size, 2)

    single_pair = sali_values[:, :, 0]
    smallest_value = sali_values.min(axis=2)

.. code-block:: python

    titles = ["One pair", "Smallest of two pairs"]

    ps = PlotStyler()
    ps.apply_style()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)
    for i, values in enumerate([single_pair, smallest_value]):
        mesh = ax[i].pcolormesh(
            x_values,
            y_values,
            np.log10(np.maximum(values, 1e-16)).T,
            cmap="nipy_spectral",
            vmin=-8,
            vmax=0,
            shading="auto",
        )
        ax[i].set_title(titles[i])
        ax[i].set_xlabel("$x$")
    ax[0].set_ylabel("$y$")
    fig.colorbar(mesh, ax=ax, label=r"$\log_{10}\mathrm{SALI}$")
    plt.show()

.. figure:: images/standard_map_sali_grid.png
    :align: center
    :width: 100%

    SALI after 1000 iterations of the standard map with :math:`k=0.9`, with one pair of initial deviation vectors (left) and with the smallest value of two pairs (right). The color scale stops at :math:`10^{-8}`, so the chaotic trajectories have the first color.

With one pair, two lines of large values cross the main island, one for each vector. They disappear with the second pair. ``GALI`` and ``LDI`` with ``k=2`` behave in the same way.

Benchmarking the formulations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The most useful benchmark compares SALI, the three formulations of :math:`\mathrm{GALI}_2`, and :math:`\mathrm{LDI}_2` along a regular trajectory over the same fixed number of iterations. The regular orbit avoids terminating the comparison through rapid chaotic alignment, and setting ``threshold=0.0`` disables early stopping so every formulation performs the complete workload. A short preliminary call excludes just-in-time compilation from the measurements. Absolute times depend on the processor and software environment, so the benchmark should be run on the machine where the methods will be used:

.. code-block:: python

    from time import perf_counter

    benchmark_time = 100_000
    benchmark_repeats = 100
    benchmark_state = initial_states[0]
    benchmark_labels = ["SALI"] + [f"GALI {method.replace('_', '-')}" for method in gali_methods] + ["LDI SVD"]
    benchmark_times = np.empty((len(benchmark_labels), benchmark_repeats))

    system.SALI(u=benchmark_state, total_time=1, threshold=0.0)
    for method in gali_methods:
        system.GALI(u=benchmark_state, total_time=1, k=2, method=method, threshold=0.0)
    system.LDI(u=benchmark_state, total_time=1, k=2, threshold=0.0)

    for repeat in range(benchmark_repeats):
        start = perf_counter()
        system.SALI(
            u=benchmark_state,
            total_time=benchmark_time,
            threshold=0.0,
        )
        benchmark_times[0, repeat] = perf_counter() - start

        for i, method in enumerate(gali_methods):
            start = perf_counter()
            system.GALI(
                u=benchmark_state,
                total_time=benchmark_time,
                k=2,
                method=method,
                threshold=0.0,
            )
            benchmark_times[i + 1, repeat] = perf_counter() - start

        start = perf_counter()
        system.LDI(
            u=benchmark_state,
            total_time=benchmark_time,
            k=2,
            threshold=0.0,
        )
        benchmark_times[-1, repeat] = perf_counter() - start

    mean_times = np.mean(benchmark_times, axis=1)
    std_times = np.std(benchmark_times, axis=1, ddof=1)

    ps = PlotStyler()
    ps.apply_style()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(
        benchmark_labels,
        mean_times,
        yerr=std_times,
        color="darkviolet",
        edgecolor="black",
        linewidth=1.0,
        capsize=4,
    )
    ax.set_ylabel("Wall time (s)")
    ax.tick_params(axis="x", labelrotation=15)
    fig.tight_layout()
    plt.show()

.. figure:: images/4d_symplectic_map_alignment_benchmark.png
    :align: center
    :width: 100%

    Wall times for SALI, the three formulations of :math:`\mathrm{GALI}_2`, and SVD-based :math:`\mathrm{LDI}_2` along a regular trajectory. Bars show the mean of one hundred fixed-workload runs and error bars show one standard deviation.

All three public methods return a scalar by default and a one-dimensional array with ``return_history=True``. The ``sample_times``, ``threshold``, ``transient_time``, ``seed``, and ``return_last_state`` arguments follow the same pattern for SALI, GALI, and LDI.

Numerical options
^^^^^^^^^^^^^^^^^

``k``
    Number of deviation vectors used by ``GALI`` and ``LDI``, between 2 and the dimension of the map. SALI always uses two vectors. Along a chaotic orbit the indicator decays faster for larger ``k``, while on a regular orbit of a symplectic map of dimension :math:`2N`, :math:`\mathrm{GALI}_k` remains bounded away from zero only for :math:`k\leq N`.

``method``
    The formulation of ``GALI``: ``"QR"`` (default), ``"QR_HH"``, or ``"DET"``, as compared above.

``threshold``
    The calculation stops when the indicator falls below this value. The default ``1e-16`` is close to the smallest value the indicators can resolve in double precision. With ``return_history=True``, the history ends at the stop. Set ``threshold=0.0`` to iterate up to ``total_time`` regardless of the indicator.

``transient_time`` and ``seed``
    The number of iterations discarded before the deviation vectors are evolved, which defaults to zero, and the seed of the random deviation vectors, which defaults to ``13121989``.

``deviation_vectors``
    Initial deviation vectors, one per row, with shape ``(2, d)`` for ``SALI`` and ``(k, d)`` for ``GALI`` and ``LDI``, where ``d`` is the dimension of the map. They must be linearly independent. The methods normalize them but do not make them orthogonal. When they are given, ``seed`` is not used.

``sample_times`` and ``return_last_state``
    With ``return_history=True``, ``sample_times`` stores the history only at the requested iterations, as in the examples above, and ``return_last_state=True`` also returns the state at the iteration where the calculation stopped. Both behave as in ``lyapunov``, described on the :doc:`Lyapunov exponents <dds_lyapunov>` page.

References
^^^^^^^^^^

.. container:: references-list

    - C\. Skokos, `Alignment indices: a new, simple method for determining the ordered or chaotic nature of orbits <https://doi.org/10.1088/0305-4470/34/47/309>`_, Journal of Physics A: Mathematical and General 34, 10029-10043 (2001).
    - C\. Skokos, T\. C\. Bountis, and C\. Antonopoulos, `Geometrical properties of local dynamics in Hamiltonian systems: The Generalized Alignment Index (GALI) method <https://doi.org/10.1016/j.physd.2007.04.004>`_, Physica D 231, 30-54 (2007).
    - C\. Antonopoulos and T\. Bountis, `Detecting order and chaos by the Linear Dependence Index (LDI) method <https://arxiv.org/abs/0711.0360>`_, ROMAI Journal 2, 1-13 (2006).
    - M\. R\. Sales, E\. D\. Leonel, and C\. G\. Antonopoulos, `On the behavior of Linear Dependence, Smaller, and Generalized Alignment Indices in discrete and continuous chaotic systems <https://doi.org/10.1016/j.chaos.2026.117884>`_, Chaos, Solitons and Fractals 205, 117884 (2026).
