from PyQt5 import uic
from PyQt5.QtCore import QLocale, QPointF, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFontMetricsF, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import (QDialog, QDoubleSpinBox, QGraphicsEllipseItem, QGraphicsRectItem, QGraphicsTextItem,
                             QGraphicsWidget)

from gui.theme import halo_colour


class MsgWorker(QThread):
    """Worker for sending messages to the message queue (presented in UI.textbox)"""
    msg_signal = pyqtSignal(str)

    def __init__(self, queue):
        super().__init__()
        self.queue = queue

    def run(self):
        while True:
            msg = self.queue.get()
            self.msg_signal.emit(msg)


class NumberSpinBox(QDoubleSpinBox):
    """Decimal numbers without trailing zeros, typed with a point or a comma in every language of the system"""
    def __init__(self, parent=None):
        super().__init__(parent)
        locale = QLocale.c()
        locale.setNumberOptions(QLocale.OmitGroupSeparator | QLocale.RejectGroupSeparator)
        self.setLocale(locale)

    def textFromValue(self, value):
        text = f"{value:.{self.decimals()}f}"
        return text.rstrip("0").rstrip(".") if "." in text else text

    def valueFromText(self, text):
        return super().valueFromText(text.replace(",", "."))

    def validate(self, text, pos):
        return super().validate(text.replace(",", "."), pos)


class InstanceWindow(QDialog):
    """Window for screen object selection (scale, tardigrade black,...)"""
    def __init__(self, file_dir):
        super(InstanceWindow, self).__init__()
        uic.loadUi(file_dir, self)


def two_colour_pens(pen, selected=False):
    """A solid pen of the outline colour (black or white) and a dashed pen of the colour of the object over it: the
    line is made of both colours in turn, seen on any photo. Wider when the object is selected."""
    width = pen.widthF() + (2 if selected else 0)
    under = QPen(halo_colour(pen.color()), width)
    over = QPen(pen.color(), width)
    for p in (under, over):
        p.setCosmetic(True)  # the same on the screen at every zoom
        p.setCapStyle(Qt.FlatCap)
    over.setDashPattern([3, 2])  # in widths of the pen
    return under, over


class HaloRectItem(QGraphicsRectItem):
    """A box drawn in the colour of its class and black or white in turn"""
    def paint(self, painter, option, widget=None):
        painter.setBrush(Qt.NoBrush)
        for pen in two_colour_pens(self.pen(), self.isSelected()):
            painter.setPen(pen)
            painter.drawRect(self.rect())


class HaloEllipseItem(QGraphicsEllipseItem):
    """A keypoint filled with the colour of its class, with a black or white ring"""
    def paint(self, painter, option, widget=None):
        colour = self.brush().color()
        ring = QPen(halo_colour(colour), 2 if self.isSelected() or self.parentItem() and self.parentItem().isSelected()
                    else 1)
        ring.setCosmetic(True)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(ring)
        painter.setBrush(colour)
        painter.drawEllipse(self.rect())


class OutlinedTextItem(QGraphicsTextItem):
    """Text in its colour (the default text colour) with a black or white outline: the numbers of the keypoints"""
    def paint(self, painter, option, widget=None):
        path = QPainterPath()
        font = self.font()
        margin = self.document().documentMargin()  # where QGraphicsTextItem puts the text
        path.addText(QPointF(margin, margin + QFontMetricsF(font).ascent()), font, self.toPlainText())
        colour = self.defaultTextColor()
        outline = QPen(halo_colour(colour), 3)
        outline.setCosmetic(True)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.strokePath(path, outline)
        painter.fillPath(path, colour)


class LabelItem(QGraphicsTextItem):
    """The class name on the colour of the class (the default text colour), in black or white, with an outline of
    that colour: readable on light and dark photos and on every colour of the palettes"""
    def paint(self, painter, option, widget=None):
        colour = self.defaultTextColor()
        painter.setPen(QPen(halo_colour(colour), 1.5))
        painter.setBrush(colour)
        painter.drawRoundedRect(self.boundingRect(), 3, 3)
        painter.setPen(halo_colour(colour))
        painter.setFont(self.font())
        painter.drawText(self.boundingRect(), Qt.AlignCenter, self.toPlainText())


class TardigradeItem(QGraphicsWidget):
    """Widget representing single tardigrade"""
    def __init__(self, label, rectangle, keypoints):
        super().__init__()
        self.label = label
        self.rectangle = rectangle
        self.keypoints = keypoints
        self.set_data()

    def set_data(self):
        for kpt in self.keypoints:
            kpt.setData(1, self)

        self.label.setData(1, self)
        self.rectangle.setData(1, self)

    def get_label(self):
        return self.label

    def get_rectangle(self):
        return self.rectangle

    def get_keypoints(self):
        return self.keypoints

    def set_z_value(self, z_value):
        for kpt in self.keypoints:
            kpt.setZValue(z_value)

        self.label.setZValue(z_value)
        self.rectangle.setZValue(z_value)
