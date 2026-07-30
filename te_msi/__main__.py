"""Allow ``python -m te_msi`` to run the production inference CLI."""

from te_msi.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
