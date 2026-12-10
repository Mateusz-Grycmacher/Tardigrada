import re
import sys
import zipfile
from collections import OrderedDict
from pathlib import Path
from queue import Queue
from threading import Thread

from PyQt5 import QtGui, uic
from PyQt5.QtCore import QSize, QStandardPaths, Qt, pyqtSignal
from PyQt5.QtWidgets import (QApplication, QComboBox, QFileDialog, QLabel, QMessageBox, QProgressBar, QShortcut,
                             QTextEdit)
from gui import theme
from gui.correction_tool import CorrectionTool
from gui.help_window import HelpWindow
from gui.utils import MsgWorker
from version import VERSION


class UI(CorrectionTool):
    """Application functionality base class"""
    work_finished = pyqtSignal()  # emitted by the worker threads

    def __init__(self):
        super().__init__()
        icons_dir = self.find_file_dir("src/gui/icons")
        if not icons_dir.is_dir() and (icons_dir.parent / "icons.zip").is_file():  # kept zipped in the repository
            with zipfile.ZipFile(icons_dir.parent / "icons.zip") as icons:
                icons.extractall(icons_dir.parent)
        uic.loadUi(str(self.find_file_dir("src/gui/app_window.ui")), self)
        self.tabler_dir = self.find_file_dir("src/gui/tabler")
        theme.apply_theme(QApplication.instance(), self.find_file_dir("src/gui/style.qss"), self.tabler_dir)
        self.initialize_scene()
        self.textbox = self.findChild(QTextEdit, "textEdit")
        self.cursor = self.textbox.textCursor()
        self.graphicsView.viewport().installEventFilter(self)
        self.help_window = HelpWindow(Path.cwd().parent)
        self.icon_path = Path(self.find_file_dir("src/gui/icons").parent / "icons/tarmass_icon.png")
        self.auto_save = False
        self.stop_flag = True
        self.stop_proc_threads_flag = False
        self._folder_path_in = None
        self._folder_path_out = None
        self.inference_thread = None
        self.mass_calc_thread = None
        self.report_thread = None
        self.correction_tool_thread = None
        self.msg_queue = Queue()
        self.start_msg_thread()
        self.spline_interpolation_algorithm = None
        self.inference_model_name = None
        self.structured_decoding = True  # YOLO26 + HRNet / DINOv2: the skeleton prior (structuredBox)
        self.scale_method = None

        self.category_names = OrderedDict({
            'Eutardigrada black': 'eutar_bla',
            'Heterotardigrada Echiniscus': 'heter_ech',
            'Eutardigrada translucent': 'eutar_tra',
            'Heterotardigrada aquatic': 'heter_aquatic',
            'Heterotardigrada other': 'heter_other',
            'Eutardigrada': 'eutar',  # the classes of the models trained on 2 classes
            'Heterotardigrada': 'heter',
            'Scale': 'scale'
        })
        self.models_names = {
            'YOLO26m pose': 'yolo',
            'YOLO26 + HRNet': 'yolo_hrnet',
            'YOLO26 + DINOv2': 'yolo_dinov2'
        }
        self.scale_methods = {
            'Scale bar classifier': 'classifier',
            'Contours + rules (older)': 'contours'
        }
        self.interpolation_methods = {
            'Quadratic': 'quadratic',
            'Cubic': 'cubic',
            'Linear': 'slinear'
        }

        self.tabWidget.tabBar().setDrawBase(False)
        self.set_icons()
        self.create_status_bar()
        self.connect_widgets()
        self.set_variables()

    @staticmethod
    def find_file_dir(file_dir):
        if getattr(sys, 'frozen', False):
            return Path(sys.executable).parent / Path(file_dir).name
        else:
            return Path.cwd().parent / file_dir

    def set_icons(self):
        for widget, name, colour in (
                (self.photosButton, "folder", theme.TEXT), (self.resultsButton, "folder", theme.TEXT),
                (self.inferenceButton, "search", "#FFFFFF"), (self.calculateButton, "ruler-2", theme.TEXT),
                (self.reportButton, "file-analytics", theme.TEXT), (self.stopButton, "player-stop", theme.DANGER),
                (self.previousButton, "arrow-left", theme.TEXT), (self.nextButton, "arrow-right", theme.TEXT),
                (self.instanceButton, "plus", theme.TEXT), (self.deleteButton, "trash", theme.TEXT),
                (self.saveButton, "device-floppy", theme.TEXT), (self.actionOpen_Dir, "folder", theme.TEXT),
                (self.actionChange_Save_Dir, "folder", theme.TEXT), (self.actionSave, "device-floppy", theme.TEXT),
                (self.actionHelp, "help-circle", theme.TEXT), (self.actionAbout, "info-circle", theme.TEXT)):
            widget.setIcon(theme.svg_icon(self.tabler_dir / f"{name}.svg", colour))
            if hasattr(widget, "setIconSize"):
                widget.setIconSize(QSize(18, 18))

    def create_status_bar(self):
        """What is running and its progress; in the correction tab also the colours of the classes"""
        self.status_label = QLabel("Ready")
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedWidth(260)
        self.progress_label = QLabel()
        self.progress_label.setMinimumWidth(140)
        for widget in (self.status_label, self.progress_bar, self.progress_label):
            self.statusbar.addWidget(widget)
        self.statusbar.setContentsMargins(12, 0, 12, 0)
        self.legend = QLabel()
        self.palette_shown("Bright")
        self.statusbar.addPermanentWidget(self.legend)
        self.legend.setVisible(False)
        self.tabWidget.currentChanged.connect(
            lambda: self.legend.setVisible(self.tabWidget.currentWidget() is self.correctionToolTab))

    def palette_shown(self, name):
        """The legend shows the colours of the classes, by the names on the labels of the objects (short, so the window
        fits a small screen); the full names in its tool tip"""
        self.legend.setText("&nbsp;&nbsp;".join(f'<span style="color:{theme.PALETTES[name][label]}">&#9632;</span> {label}'
                                                for label in self.category_names.values()))
        self.legend.setToolTip("<br>".join(f'<span style="color:{theme.PALETTES[name][label]}">&#9632;</span> {label}: '
                                           f'{category}' for category, label in self.category_names.items()))

    def add_logo(self):
        """The logo at the left end of the menu bar: some desktops (GNOME) draw no window icon in the title bar"""
        self.logo = QLabel()
        self.logo.setPixmap(QtGui.QIcon(str(self.icon_path)).pixmap(QSize(24, 24)))
        self.logo.setContentsMargins(8, 2, 4, 2)
        self.menuBar().setCornerWidget(self.logo, Qt.TopLeftCorner)

    def set_running(self, status):
        self.stop_flag = False
        self.status_label.setText(status)
        self.progress_bar.setRange(0, 0)  # busy, until the first count in the messages
        self.progress_label.clear()
        self.update_buttons()

    def set_finished(self):
        """Connected to the work_finished signal"""
        self.status_label.setText("Ready")
        self.progress_label.clear()
        self.update_buttons()

    def update_buttons(self):
        for button in (self.inferenceButton, self.calculateButton, self.reportButton):
            button.setEnabled(self.stop_flag)
        self.stopButton.setEnabled(not self.stop_flag)
        self.progress_bar.setVisible(not self.stop_flag)

    def connect_widgets(self):
        """Connect buttons and menu actions to the functions"""
        # menu
        self.actionOpen_Dir.triggered.connect(self.select_folder_in)
        self.actionChange_Save_Dir.triggered.connect(self.select_folder_out)
        self.actionSave.setShortcut(QtGui.QKeySequence("Ctrl+s"))
        self.actionSave.triggered.connect(self.save_points)
        self.actionHelp.triggered.connect(self.open_help)
        QShortcut(QtGui.QKeySequence("F1"), self, self.open_context_help)
        self.actionAbout.triggered.connect(self.show_about)
        self.work_finished.connect(self.set_finished)

        # control tab
        self.photosButton.clicked.connect(self.select_folder_in)
        self.resultsButton.clicked.connect(self.select_folder_out)
        self.inferenceButton.clicked.connect(self.start_inference)
        self.stopButton.pressed.connect(self.stop_processing)
        self.calculateButton.pressed.connect(self.start_calc_mass)
        self.reportButton.pressed.connect(self.start_report)
        self.clearButton.pressed.connect(self.clear_info)
        self.interpolationComboBox.currentTextChanged.connect(self.curve_algorithm_change)
        self.detectionComboBox.currentTextChanged.connect(self.detection_algorithm_change)
        self.structuredBox.toggled.connect(self.structured_decoding_change)
        self.scaleComboBox.currentTextChanged.connect(self.scale_method_change)
        # correction tool tab
        self.imagesListWidget.itemDoubleClicked.connect(self.open_image)
        self.deleteButton.clicked.connect(self.delete_selected)
        self.saveButton.clicked.connect(self.save_points)
        self.nextButton.pressed.connect(self.next_image)
        self.previousButton.pressed.connect(self.previous_image)
        self.instanceButton.pressed.connect(self.create_instance)
        self.scaleSpinBox.valueChanged.connect(self.scale_value_change)
        self.scaleUnitComboBox.currentTextChanged.connect(self.scale_value_change)
        self.scalePixelsSpinBox.valueChanged.connect(self.scale_pixels_change)
        self.autosaveBox.stateChanged.connect(self.auto_save_change)
        self.colourComboBox.currentTextChanged.connect(self.palette_change)

    def set_variables(self):
        self.setWindowIcon(QtGui.QIcon(str(self.icon_path)))
        self.add_logo()
        self.setMouseTracking(True)
        self.curve_algorithm_change(self.interpolationComboBox.currentText())
        self.detection_algorithm_change(self.detectionComboBox.currentText())
        self.scale_method_change(self.scaleComboBox.currentText())
        self.autosaveBox.setChecked(True)
        for name, palette in theme.PALETTES.items():  # with a sample of the colours of the main classes
            self.colourComboBox.addItem(theme.palette_icon(palette), name)
        self.colourComboBox.setIconSize(QSize(36, 12))
        # closed: only the colours (the window fits a small screen); the names in the list
        self.colourComboBox.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.colourComboBox.setMinimumContentsLength(1)
        self.colourComboBox.setFixedWidth(68)
        self.colourComboBox.view().setMinimumWidth(self.colourComboBox.view().sizeHintForColumn(0) + 24)
        self.update_buttons()

    def textbox_print_msg(self, msg):
        """Add message to the textbox of the application's 'Analysis' tab"""
        text_format = QtGui.QTextCharFormat()
        if "error" in msg.lower() or "traceback" in msg.lower():
            text_format.setForeground(QtGui.QColor(theme.DANGER))
        elif msg.rstrip().endswith(("finished.", "generated.")):
            text_format.setForeground(QtGui.QColor(theme.SUCCESS))
        self.cursor.movePosition(QtGui.QTextCursor.End)
        self.cursor.insertText(msg.strip("\n") + "\n", text_format)
        self.textbox.setTextCursor(self.cursor)

        count = re.match(r"\[(\d+)/(\d+)\]", msg)
        if count and not self.stop_flag:
            self.progress_bar.setRange(0, int(count[2]))
            self.progress_bar.setValue(int(count[1]))
            self.progress_label.setText(f"{count[1]} of {count[2]} photos")

    def start_msg_thread(self):
        """Run message printing worker thread"""
        self.msg_thread = MsgWorker(self.msg_queue)
        self.msg_thread.msg_signal.connect(self.textbox_print_msg)
        self.msg_thread.start()

    @staticmethod
    def dialog_dir(*folders):
        """Where a folder dialog opens: the first chosen folder of this session, else the user's Pictures folder (or
        home), never the current directory (the folder of the program, when the app is installed)"""
        for folder in folders:
            if folder is not None and Path(folder).is_dir():
                return str(folder)
        pictures = QStandardPaths.writableLocation(QStandardPaths.PicturesLocation)
        return pictures if pictures and Path(pictures).is_dir() else str(Path.home())

    def select_folder_in(self):
        """Add images paths to the list and the application widget, show selected image"""
        path = self.dialog_dir(self._folder_path_in, self._folder_path_out)
        folder = QFileDialog.getExistingDirectory(self, "Choose input directory", path, QFileDialog.ShowDirsOnly)
        if not folder:  # cancelled: keep the previous directory
            return
        if self.auto_save:
            self.save_points()  # the image opened in the previous directory
        self.images_paths = []
        self.imagesListWidget.clear()
        self._folder_path_in = Path(folder)
        self.first_image = True
        images_extensions = ("png", "tif", "jpg", "jpeg")
        for ext in images_extensions:
            ext_paths = sorted(self._folder_path_in.glob(f"*.{ext}"))
            self.images_paths.extend(ext_paths)
            for pth in ext_paths:
                self.imagesListWidget.addItem(pth.name)
                self.imagesListWidget.item(self.imagesListWidget.count() - 1).setToolTip(str(pth))
        self.photosEdit.setText(str(self._folder_path_in))
        self.photosEdit.setToolTip(str(self._folder_path_in))
        self.update_photos_count()

    def select_folder_out(self):
        """Set output folder for the 'Inference' and 'Calculate statistics' processes"""
        path = self.dialog_dir(self._folder_path_out, self._folder_path_in)
        folder = QFileDialog.getExistingDirectory(self, "Choose output directory", path, QFileDialog.ShowDirsOnly)
        if folder:  # cancelled: keep the previous directory
            self._folder_path_out = Path(folder)
            self.resultsEdit.setText(str(self._folder_path_out))
            self.resultsEdit.setToolTip(str(self._folder_path_out))

    def update_photos_count(self):
        n = len(self.images_paths)
        self.photosCountLabel.setText(str(n) if self.first_image else f"{self.current_image + 1} / {n}")

    def check_folders(self):
        """
        Check if both, input and output folders has been selected. Print message otherwise
        :return: bool
        """
        if self._folder_path_in is None:
            msg = "Input folder not defined.\n"
            self.msg_queue.put(msg)
            return False
        if self._folder_path_out is None:
            msg = "Output folder not defined.\n"
            self.msg_queue.put(msg)
            return False
        return True

    def auto_save_change(self):
        self.auto_save = not self.auto_save

    def open_help(self):
        self.help_window.open()

    def open_context_help(self):
        """F1: the page of the manual about the current bookmark"""
        self.help_window.open("correcting" if self.tabWidget.currentWidget() is self.correctionToolTab else "quick-start")

    def show_about(self):
        QMessageBox.about(self, "About TarMass", (
            f"<h3>TarMass {VERSION}</h3><p>Tardigrade biomass estimation from microscope images.</p>"
            "<p>License: GNU Affero General Public License v3.0 (AGPL-3.0), without warranty of any kind.<br>"
            "Icons: Tabler Icons (MIT License).</p>"
            '<p><a href="https://github.com/Mateusz-Grycmacher/Tardigrada">Source code</a></p>'))

    def inference_worker(self, stop):
        """Override this method - detect tardigrades and scales in images"""
        pass

    def calc_mass_worker(self, stop):
        """Override this method - calculate tardigrades masses based on inference output"""
        pass

    def report_worker(self, stop):
        """Override this method - generate final report"""
        pass

    def start_inference(self):
        """Connected to the 'Detect tardigrades' button - runs inference thread"""
        if self.stop_flag and self.check_folders():
            self.set_running("Detecting tardigrades")
            self.msg_queue.put("Inference started.\n")
            self.inference_thread = Thread(target=self.inference_worker, daemon=True, args=(lambda: self.stop_proc_threads_flag,))
            self.inference_thread.start()

    def start_calc_mass(self):
        """Connected to the 'Measure' button - runs calc mass thread"""
        if self.stop_flag and self.check_folders():
            self.set_running("Measuring")
            self.msg_queue.put("Calculating biomass started.\n")
            self.mass_calc_thread = Thread(target=self.calc_mass_worker, daemon=True, args=(lambda: self.stop_proc_threads_flag,))
            self.mass_calc_thread.start()

    def start_report(self):
        """Connected to the 'Create report' button - runs report thread"""
        if self.stop_flag and self.check_folders():
            self.set_running("Creating the report")
            self.msg_queue.put("Report generation started.\n")
            self.report_thread = Thread(target=self.report_worker, daemon=True, args=(lambda: self.stop_proc_threads_flag,))
            self.report_thread.start()

    def clear_info(self):
        self.textbox.clear()
        self.cursor.movePosition(QtGui.QTextCursor.End)
        self.textbox.setTextCursor(self.cursor)

    def curve_algorithm_change(self, method):
        """Connected to the 'Body curve fit' combo box - changes spline interpolation algorithm"""
        self.spline_interpolation_algorithm = self.interpolation_methods[method]

    def detection_algorithm_change(self, method):
        self.inference_model_name = self.models_names[method]
        # only the top-down models decode heatmaps
        self.structuredBox.setVisible(self.inference_model_name in ("yolo_hrnet", "yolo_dinov2"))

    def structured_decoding_change(self, checked):
        """Connected to the skeleton prior check box"""
        self.structured_decoding = checked

    def scale_method_change(self, method):
        """Connected to the scale detection combo box"""
        self.scale_method = self.scale_methods[method]

    def stop_processing(self):
        """Sends flag to stop processing for inference and mass calc threads"""
        if not self.stop_flag:
            self.stop_proc_threads_flag = True
            self.status_label.setText("Stopping…")
            self.stopButton.setEnabled(False)
        else:
            msg = "Processing not started.\n"
            self.msg_queue.put(msg)

    def open_image(self):
        """Connected to the double click on the list of photos - opens the photo selected in it"""
        if len(self.images_paths) > 0:
            img_path = self.imagesListWidget.currentItem()
            if img_path is not None:
                if self.auto_save and not self.first_image:
                    self.save_points()
                img_num = self.imagesListWidget.currentRow()
                self.current_image = img_num
                self.set_scene(self.images_paths[img_num])
                self.first_image = False
                self.update_photos_count()
            else:
                msg = "Image not selected.\n"
                self.msg_queue.put(msg)

    def update_img(self, i):
        if self.first_image:  # no photo opened yet: start with the first one
            self.current_image, i = 0, 0
        self.current_image += i
        self.set_scene(self.images_paths[self.current_image])
        self.first_image = False
        self.imagesListWidget.setCurrentRow(self.current_image)
        self.update_photos_count()

    def next_image(self):
        """Connected to the 'Next' button in 'Correction' tab"""
        if self.auto_save:
            self.save_points()

        if self.images_paths and (self.first_image or self.current_image + 1 <= len(self.images_paths) - 1):
            self.update_img(1)

    def previous_image(self):
        """Connected to the 'Previous' button in 'Correction' tab"""
        if self.auto_save:
            self.save_points()

        if self.current_image - 1 >= 0:
            self.update_img(-1)
