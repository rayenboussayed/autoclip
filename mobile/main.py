"""Entry point of the mobile deployment tools.

``pyside6-android-deploy`` deploys a file named exactly ``main.py``; ``pyside6-ios-deploy`` runs
whatever entry point it is given at launch. This one starts the thin client.
"""

from __future__ import annotations

from autoclip_mobile.app import main

if __name__ == "__main__":
    raise SystemExit(main())
