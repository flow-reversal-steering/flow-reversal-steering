"""VLM steering package: re-exports :mod:`examples.vlm_steering.core`."""

from examples.vlm_steering.core import *  # noqa: F401,F403

# ``import *`` does not re-export names starting with ``_``; keep prompt hook for Gemini.
from examples.vlm_steering.core import _build_vlm_prompt  # noqa: F401
