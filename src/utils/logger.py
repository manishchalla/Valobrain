"""Lightweight logger shim with optional loguru support.

If loguru is installed, use it. Otherwise fall back to the standard
library logging module so the repository can import cleanly even when
optional dependencies are missing.
"""

try:
    from loguru import logger
except ImportError:
    import logging

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger = logging.getLogger("valobrain")
