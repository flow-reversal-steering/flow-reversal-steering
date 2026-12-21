"""Environment defaults for in-process policy serving."""

from __future__ import annotations

import os

DEFAULT_XLA_MEM_FRACTION = "0.9"


def configure_serve_env() -> None:
    """Apply JAX GPU memory defaults for policy serving (respects existing env)."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", DEFAULT_XLA_MEM_FRACTION)
