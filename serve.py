from pathlib import Path

REPO = Path(__file__).resolve().parent


def _require_local_illm() -> None:
    """Refuse to serve a tree other than the one this script sits in.

    A stale ``pip install -e`` from another checkout registers an import finder
    that can answer for this package from that tree, so this server would
    silently serve that engine instead of the checkout it was launched from.
    """
    import illm

    resolved = Path(illm.__file__).resolve()
    if not resolved.is_relative_to(REPO):
        raise SystemExit(
            f"FATAL: illm imports from {resolved.parent}, not {REPO / 'illm'}.\n"
            "A pip-installed copy is shadowing this checkout. Run:\n"
            "    python -m pip uninstall illm\n"
            "and rerun from the repository root."
        )


_require_local_illm()

from illm.serve.api_server import main  # noqa: E402  -- must follow the guard

if __name__ == "__main__":
    main()
