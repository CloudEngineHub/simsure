"""The rollout runner and the three rollout primitives, split by role:

* :mod:`.monitor`: :func:`run`, :class:`FatalMonitor`, :class:`Rollout`.
* :mod:`.primitives`: :func:`settle`, :func:`drive` (the A6/A6b/A8/A8b rollout),
  :func:`tilt_ramp`, :class:`JointWatch`.
* :mod:`.protocol`: :func:`open_and_return`, :func:`k_sweep`, :func:`sweep_fields`,
  :func:`drive_reading`, :func:`g1_reading`, A5 :func:`isolation_reading`.
* :mod:`.battery`: :func:`floor_battery`.

Checks are *readings* of the metrics (e.g. :func:`g1_reading`), never new rollouts. The
swept-drive verdicts (`A6B_*`) and ``i2_verdict`` live in `core` (mujoco-free).
"""
