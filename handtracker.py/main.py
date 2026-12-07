"""Application entry point for AirCanvas Studio — AI Hand Tracking & Air Drawing."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import List, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from config import APP_NAME, APP_VERSION
from ui.main_window import MainWindow


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog=APP_NAME,
        description="Real-time AI hand tracking and virtual air-drawing desktop application.",
    )
    parser.add_argument(
        "--no-camera",
        action="store_true",
        help="Launch the GUI without automatically opening the webcam.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Initialize Qt, create the main studio window, and run the event loop."""
    args = _parse_args(argv)
    _configure_logging(verbose=args.verbose)

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setStyle("Fusion")

    window = MainWindow(auto_start_camera=not args.no_camera)
    window.show()

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
