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
# colours of the objects of the correction tool, by the label of the object. Each object is drawn in its colour and in
# black or white (halo_colour) in turn, so it is seen on any photo; the palette can be changed if the colours of the
# photo are close to it.
# No yellow: it disappears on the light, translucent tardigrades.
PALETTES = {
    "Bright": {"eutar_bla": "#2979FF", "heter_ech": "#00E5FF", "eutar_tra": "#FF00FF", "heter_aquatic": "#00E676",
               "heter_other": "#FF9100", "eutar": "#D500F9", "heter": "#00B8D4", "scale": "#FF1744"},
    "Neon": {"eutar_bla": "#FF1744", "heter_ech": "#76FF03", "eutar_tra": "#00E5FF", "heter_aquatic": "#FF00FF",
             "heter_other": "#FFFFFF", "eutar": "#2979FF", "heter": "#64DD17", "scale": "#FF9100"},
    "Deep": {"eutar_bla": "#0039CB", "heter_ech": "#C51162", "eutar_tra": "#6200EA", "heter_aquatic": "#00838F",
             "heter_other": "#E65100", "eutar": "#AA00FF", "heter": "#B71C1C", "scale": "#1B5E20"},
}
CLASS_COLOURS = PALETTES["Bright"]


def palette_icon(palette, classes=("eutar", "heter", "eutar_tra", "heter_ech"), size=12):
    """Squares of the colours of the main classes of a palette, side by side"""
    pixmap = QPixmap(size * len(classes) * 3 // 4, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    step = size * 3 // 4
    for i, name in enumerate(classes):
        painter.setPen(QColor(Qt.black))
        painter.setBrush(QColor(palette[name]))
        painter.drawRect(i * step, 0, step - 2, size - 1)
    painter.end()
    return QIcon(pixmap)


def halo_colour(colour):
    """Black around a light colour, white around a dark one"""
    return QColor(Qt.black) if QColor(colour).lightnessF() >= 0.45 else QColor(Qt.white)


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
