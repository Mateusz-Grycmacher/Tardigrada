"""Look of the application: the same on every system (Fusion style, light colours, style.qss), icons of Tabler
Icons (tabler/, MIT License) drawn in a given colour."""
from pathlib import Path

from PyQt5.QtCore import QByteArray, Qt
from PyQt5.QtGui import QColor, QIcon, QPainter, QPalette, QPixmap
from PyQt5.QtSvg import QSvgRenderer

ACCENT = "#0F766E"
TEXT = "#1F2933"
DISABLED = "#9AA7B4"
DANGER = "#B42318"
SUCCESS = "#15803D"
# objects of the correction tool, by the label of the object
CLASS_COLOURS = {"eutar_bla": "#2979FF", "heter_ech": "#E6002E", "eutar_tra": "#00897B",
                 "heter_aquatic": "#C000E0", "heter_other": "#E65100", "eutar": "#5E35B1", "heter": "#C2185B",
                 "scale": "#4C9A2A"}


def svg_pixmap(path, colour, size=64):
    svg = Path(path).read_text(encoding="utf-8").replace("currentColor", colour)
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    QSvgRenderer(QByteArray(svg.encode("utf-8"))).render(painter)
    painter.end()
    return pixmap


def svg_icon(path, colour=TEXT):
    icon = QIcon(svg_pixmap(path, colour))
    icon.addPixmap(svg_pixmap(path, DISABLED), QIcon.Disabled)
    return icon


def apply_theme(app, qss_path, icons_dir):
    app.setStyle("Fusion")
    palette = QPalette()  # also for the windows not described in style.qss, and when the system uses a dark theme
    for role, colour in ((QPalette.Window, "#F5F7F8"), (QPalette.Base, "#FFFFFF"), (QPalette.AlternateBase, "#F5F7F8"),
                         (QPalette.Button, "#FFFFFF"), (QPalette.ToolTipBase, "#FFFFFF"), (QPalette.Text, TEXT),
                         (QPalette.WindowText, TEXT), (QPalette.ButtonText, TEXT), (QPalette.ToolTipText, TEXT),
                         (QPalette.Highlight, ACCENT), (QPalette.HighlightedText, "#FFFFFF")):
        palette.setColor(role, QColor(colour))
    for role in (QPalette.Text, QPalette.WindowText, QPalette.ButtonText):
        palette.setColor(QPalette.Disabled, role, QColor(DISABLED))
    app.setPalette(palette)
    qss = Path(qss_path).read_text(encoding="utf-8")
    app.setStyleSheet(qss.replace("@ICONS@", Path(icons_dir).as_posix()))
