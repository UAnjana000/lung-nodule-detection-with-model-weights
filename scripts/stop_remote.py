"""Retired. This script used to stop a JarvisLabs instance.

Google Colab is the only remote compute. Stopping a VM is
``python scripts/colab_guard.py stop-all``.
"""

from __future__ import annotations

import sys


def main() -> int:
    print(
        "JarvisLabs is retired. stop_remote did not call jl. "
        "Use python scripts/colab_guard.py stop-all."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
