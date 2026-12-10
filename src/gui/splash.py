"""The start of the app: QApplication and a splash screen shown before the heavy modules (PyTorch, the models) are
imported, which takes 10-20 s in the installed app. Only PyQt5 is imported here."""
import sys
import time
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QFont, QPainter, QPixmap
from PyQt5.QtWidgets import QApplication, QSplashScreen

SPLASH_EVENTS_S = 0.3  # how long the splash screen handles events before the imports


_app = None  # the QApplication is kept here: without a reference it is freed, with all its windows (the splash screen)


def create_app():
    """The QApplication of TarMass (created once)"""
    global _app
    app = QApplication.instance()
    if app is None:
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)  # sharp at the scaling of the screen
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)
        # the help window (QtWebEngine) needs it when it is imported after the QApplication is created
        QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
        app = QApplication(sys.argv)
        app.setApplicationName("TarMass")  # the class of the window, by which Linux desktops find its icon
    _app = app
    return app


def icon_path():
    """The logo next to the installed executable (icons/), or in the repository"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent / "icons" / "tarmass_icon.png"
    return Path(__file__).resolve().parent / "icons" / "tarmass_icon.png"


def show_splash(app, version=""):
    """A splash screen with the logo, the name and "Starting..." until the main window is shown"""
    pixmap = QPixmap(420, 160)
    pixmap.fill(QColor("#FFFFFF"))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setRenderHint(QPainter.SmoothPixmapTransform)
    logo = QPixmap(str(icon_path()))
    if not logo.isNull():
        painter.drawPixmap(24, 32, logo.scaled(96, 96, Qt.KeepAspectRatio, Qt.SmoothTransformation))
    painter.setPen(QColor("#1F2933"))
    painter.setFont(QFont("Segoe UI", 20, QFont.Bold))
    painter.drawText(140, 72, "TarMass")
    painter.setFont(QFont("Segoe UI", 10))
    painter.setPen(QColor("#52606D"))
    painter.drawText(140, 98, f"Tardigrade biomass estimation {version}".strip())
    painter.drawText(140, 122, "Starting...")
    painter.setPen(QColor("#0F766E"))
    painter.drawRect(0, 0, pixmap.width() - 1, pixmap.height() - 1)
    painter.end()
    splash = QSplashScreen(pixmap, Qt.WindowStaysOnTopHint)
    splash.show()
    # one processEvents() is not enough on Windows: the window is drawn only after a few rounds of events, and the
    # imports that follow block the event loop for 10-20 s
    deadline = time.monotonic() + SPLASH_EVENTS_S
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    return splash
