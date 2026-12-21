#!/usr/bin/env python3
"""
Online DSRL with VLM cold-start steering (same CLI as ``examples/launch_train_sim_variable.py``).

Runs ``python -m dsrl_pi0.examples.launch_train_sim_variable`` in a subprocess with
``PYTHONPATH`` set to the repo root and ``cwd`` set to ``dsrl_pi0/`` (matches shell scripts),
so no in-process ``sys.path`` hacks.
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys


def main() -> None:
    here = pathlib.Path(__file__).resolve()
    dsr_pi0 = here.parents[3]
    repo_root = dsr_pi0.parent
    env = os.environ.copy()
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{prev}" if prev else str(repo_root)
    cmd = [sys.executable, "-m", "dsrl_pi0.examples.launch_train_sim_variable", *sys.argv[1:]]
    raise SystemExit(subprocess.call(cmd, cwd=str(dsr_pi0), env=env))


if __name__ == "__main__":
    main()
