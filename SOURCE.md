# Provenance

Snapshot of FRS + openpi code from:

- Upstream base: [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi)
- FRS development tip: `thewindsofwinter/openpi` branch `release-candidate` @ `c495a05`
  (“Highlight FRS with abstract SteeringHarness and paper Gemini/Cosmos examples.”)
- Vendored LIBERO: [Lifelong-Robot-Learning/LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) @ `f78abd6`

This release repo is intended as a self-contained paper code drop: swap harnesses under
`libero_evals_openpi/src/steerable_rl/steer/harnesses/`, or subclass `SteeringHarness`, and
reproduce LIBERO results via `libero_evals_openpi/EXPERIMENTS.md`.
