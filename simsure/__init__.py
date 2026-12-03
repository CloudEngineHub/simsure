"""SimSure: verify and refine interactive 3D assets for simulation.

No eager imports here: `import simsure` must stay cheap and must not load MuJoCo
(the Newton verifier imports this package with MuJoCo blocked). The version is in
`simsure._version`.
"""
