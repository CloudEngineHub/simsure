"""Engine-agnostic sim helpers: records, rollouts, probe scenes, rest pose, settle.

Model access goes through `core.mjproto`. MuJoCo is imported lazily, never at load.
"""
