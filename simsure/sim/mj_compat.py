"""MuJoCo API differences the gates must survive (3.5 and 3.15).

MuJoCo 3.15 dropped `MjData.qM`, the legacy packed mass matrix the drive servo read
its P gain from (`qM[dof_Madr[d]]`). `mj_mulM` with a unit vector reads the same
diagonal entry in every version. The implementation lives in `simsure.core.mjproto`
(it also serves a Newton-native model); this name is kept for its callers.
"""
from __future__ import annotations

from simsure.core.mjproto import mass_diag  # noqa: F401
