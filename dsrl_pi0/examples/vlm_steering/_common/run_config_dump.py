"""Print resolved argparse + YAML defaults as a single YAML document (for run logs)."""
from __future__ import annotations

import pathlib
import sys
from argparse import Namespace
from typing import Any, TextIO


def _yaml_friendly(x: Any) -> Any:
    if isinstance(x, pathlib.Path):
        return str(x)
    if isinstance(x, Namespace):
        return {k: _yaml_friendly(v) for k, v in sorted(vars(x).items())}
    if hasattr(x, "item") and callable(getattr(x, "item")):
        try:
            v = x.item()
            if isinstance(v, (float, int, bool)) or v is None:
                return v
        except Exception:
            pass
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if isinstance(x, (list, tuple)):
        return [_yaml_friendly(i) for i in x]
    if isinstance(x, dict):
        return {str(k): _yaml_friendly(v) for k, v in sorted(x.items())}
    return str(x)


def print_final_merged_run_config_yaml(
    args: Namespace,
    *,
    program: str,
    stream: TextIO | None = None,
) -> None:
    """Dump ``vars(args)`` (merged YAML defaults + CLI) as readable YAML to ``stream`` (default: stdout)."""
    out: TextIO = stream if stream is not None else sys.stdout
    try:
        import yaml
    except ImportError:
        out.write(
            f"# ({program}) final merged run config: install PyYAML to print as YAML; showing repr instead.\n"
            f"{_yaml_friendly(dict(sorted(vars(args).items())))!r}\n"
        )
        return

    body = {k: _yaml_friendly(v) for k, v in sorted(vars(args).items())}
    doc = {program: {"config_path": str(getattr(args, "config", "") or ""), "merged": body}}
    out.write(f"# vlm_steering: final merged config (YAML file defaults + CLI) for {program}\n")
    out.write(
        yaml.safe_dump(
            doc,
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True,
        )
    )
    out.write("\n")
