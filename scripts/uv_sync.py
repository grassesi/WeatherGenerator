#!/usr/bin/env python3
"""
Sync the virtual environment with `uv sync`, in the uv link mode of the HPC.

The link mode is taken from, in order of precedence:
1. a --link-mode argument,
2. UV_LINK_MODE in the environment,
3. uv_link_mode in WeatherGenerator-private's hpc/<hpc>/config/paths.yml,
4. pyproject.toml.

Packages that the venv holds as symlinks are reinstalled in the chosen link mode.
When the link mode comes from the HPC config, a successful sync installs the git hooks
of scripts/git-hooks/sync-venv.py. They re-sync the venv after a pull, rebase or branch
switch that changed the dependencies, so that `uv run` doesn't sync with symlinks.

All arguments are passed through to uv sync.
"""

import logging
import os
import platform
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
PRIVATE_REPO_PATH = Path(
    os.environ.get("WEATHERGEN_PRIVATE_REPO_PATH", REPO_ROOT.parent / "WeatherGenerator-private")
)
# Above this many packages, relinking is slower than syncing into a fresh venv.
MANY_PACKAGES = 50


def hpc_uv_link_mode() -> str | None:
    """uv_link_mode from the HPC config of the private repository, if set.

    Warns if platform-env.py fails, e.g. on JUPITER without `jutil env`.
    """
    platform_env = PRIVATE_REPO_PATH / "hpc/platform-env.py"
    if not os.access(platform_env, os.X_OK):
        return None
    result = subprocess.run([platform_env, "uv-link-mode"], capture_output=True, text=True)
    if result.returncode != 0:
        reason = (result.stderr.strip().splitlines() or ["no error message"])[-1]
        logger.warning(f"Could not read the HPC's uv link mode ({reason}); using pyproject.toml's.")
        return None
    return result.stdout.strip() or None


def link_mode_argument(uv_args: list[str]) -> str | None:
    """Value of a --link-mode argument for uv sync, if given."""
    for i, arg in enumerate(uv_args):
        if arg.startswith("--link-mode="):
            return arg.split("=", 1)[1]
        if arg == "--link-mode" and i + 1 < len(uv_args):
            return uv_args[i + 1]
    return None


def symlinked_packages() -> list[str]:
    """Venv packages installed as symlinks."""
    return [
        metadata.parent.name.split("-", 1)[0]
        for metadata in sorted(
            REPO_ROOT.glob(".venv/lib/python3*/site-packages/*.dist-info/METADATA")
        )
        if metadata.is_symlink()
    ]


def install_sync_hooks() -> None:
    """Git hooks that re-sync the venv when dependencies change. Needs the venv's Python."""
    subprocess.run(
        [REPO_ROOT / ".venv/bin/python", "-I", "scripts/git-hooks/sync-venv.py", "install"],
        cwd=REPO_ROOT,
    )


def main(uv_args: list[str]) -> int:
    env = os.environ.copy()
    install_hooks = False
    link_mode = link_mode_argument(uv_args)
    if link_mode is None and env.get("UV_LINK_MODE"):
        link_mode = env["UV_LINK_MODE"]
        logger.info(f"uv link mode from UV_LINK_MODE in your environment: {link_mode}")
    elif link_mode is None:
        link_mode = hpc_uv_link_mode()
        if link_mode:
            logger.info(f"uv link mode from the HPC config: {link_mode}")
            env["UV_LINK_MODE"] = link_mode
            install_hooks = True

    relink = []
    if link_mode and link_mode != "symlink":
        packages = symlinked_packages()
        if packages:
            logger.info(f"Relinking {len(packages)} symlinked packages as {link_mode}")
        if len(packages) > MANY_PACKAGES:
            logger.info(
                "On a shared filesystem this can take half an hour. Faster: interrupt "
                "(Ctrl-C), move the venv aside (mv .venv .venv.old) and sync again."
            )
        relink = [arg for package in packages for arg in ("--reinstall-package", package)]

    # Use the cpu extra on a mac, the gpu extra otherwise.
    extra = "cpu" if platform.system() == "Darwin" else "gpu"
    command = ["uv", "sync", "--all-packages", "--extra", extra, *relink, *uv_args]
    returncode = subprocess.run(command, cwd=REPO_ROOT, env=env).returncode
    if returncode == 0 and install_hooks:
        install_sync_hooks()
    return returncode


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(main(sys.argv[1:]))
