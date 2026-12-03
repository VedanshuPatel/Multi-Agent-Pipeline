"""Entry point for ``python -m underwriting``; the command line itself is in ``cli.py``."""

import sys

from underwriting.cli import main

sys.exit(main())
