#!/usr/bin/env python3
"""Interactive menu to pick a conf/ experiment and run ``run_eval.py``."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_MODES: dict[str, tuple[str, str]] = {
    "1": ("base", "Base policy eval (conf/base/)"),
    "2": ("vlm", "VLM + FRS steering eval (conf/vlm/)"),
}


def _pkg_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _list_confs(subdir: str) -> list[Path]:
    conf_dir = _pkg_root() / "conf" / subdir
    if not conf_dir.is_dir():
        return []
    return sorted(
        p
        for p in conf_dir.glob("*.yaml")
        if p.is_file() and not p.name.startswith("_")
    )


def _prompt_choice(prompt: str, valid: set[str]) -> str:
    while True:
        choice = input(prompt).strip()
        if choice in valid:
            return choice
        print(f"  Enter one of: {', '.join(sorted(valid, key=lambda x: (len(x), x)))}")


def _prompt_conf(paths: list[Path]) -> Path:
    if not paths:
        raise SystemExit("No configs found in that folder.")

    print()
    for i, path in enumerate(paths, start=1):
        rel = path.relative_to(_pkg_root())
        print(f"  {i:2d}. {rel}")
    print(f"   0. Cancel")
    print()

    valid = {str(i) for i in range(len(paths) + 1)}

    while True:
        choice = _prompt_choice("Select config number: ", valid)
        if choice == "0":
            raise SystemExit(0)
        return paths[int(choice) - 1]


def main() -> None:
    print("libero_evals_openpi — experiment launcher")
    print()
    for key, (_, label) in _MODES.items():
        print(f"  {key}. {label}")
    print("  0. Exit")
    print()

    mode_key = _prompt_choice("Mode: ", set(_MODES) | {"0"})
    if mode_key == "0":
        return

    subdir, _ = _MODES[mode_key]
    conf_path = _prompt_conf(_list_confs(subdir))

    rel_conf = conf_path.relative_to(_repo_root())
    print(f"\nRunning: {rel_conf}\n", flush=True)

    launcher = _pkg_root() / "launcher" / "run_eval.py"
    cmd = [sys.executable, str(launcher), "--conf", str(rel_conf)]

    extra = input("Extra args for run_eval.py (or Enter): ").strip()
    if extra:
        cmd.extend(extra.split())

    raise SystemExit(subprocess.call(cmd, cwd=str(_repo_root())))


if __name__ == "__main__":
    main()
