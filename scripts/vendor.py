#!/usr/bin/env python3
"""Fetch pinned upstream sources and apply the reviewable SGC patch idempotently."""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(folder: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    """Run git without shell interpolation."""
    return subprocess.run(["git", "-C", str(folder), *args], check=check, text=True, capture_output=True)


def main() -> None:
    """Never overwrite an existing checkout's changes or silently use another revision."""
    lock = json.loads((ROOT / "third_party.lock.json").read_text())
    for name, item in lock.items():
        folder = ROOT / "third_party" / name
        if not folder.exists():
            folder.mkdir(parents=True)
            git(folder, "init")
            git(folder, "remote", "add", "origin", item["url"])
            git(folder, "fetch", "--depth", "1", "origin", item["commit"])
            git(folder, "checkout", "--detach", "FETCH_HEAD")
        current = git(folder, "rev-parse", "HEAD").stdout.strip()
        if current != item["commit"]:
            raise RuntimeError(f"{folder}: expected {item['commit']}, found {current}. Use a clean checkout.")
        if item.get("patch"):
            patch = ROOT / item["patch"]
            if git(folder, "apply", "--reverse", "--check", str(patch), check=False).returncode == 0:
                print(f"{name}: patch already applied")
            else:
                git(folder, "apply", "--check", str(patch))
                git(folder, "apply", str(patch))
                print(f"{name}: applied {patch.name}")
        print(f"{name}: {current}")


if __name__ == "__main__":
    main()
