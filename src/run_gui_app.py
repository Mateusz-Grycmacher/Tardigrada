#!/usr/bin/env python3
import logging
import os
import sys
from collections import namedtuple

from PyQt5.QtWidgets import QApplication

from estimate_biomass import run_inference, run_calc_mass
from gui.main_window import UI
from report.report import generate_report

# opencv-python points Qt at its own plugins, which do not work with PyQt5 (the window would not open)
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)

logging.basicConfig(level=logging.DEBUG, filename="logging.log", encoding="utf-8")


class MainWindow(UI):
    def __init__(self):
        super().__init__()

    def run_worker(self, name, function, *args):
        """Runs a worker function; an error is shown in the logs, and the buttons work again afterwards"""
        try:
            function(*args)
        except Exception as e:
            logging.exception(f"{name} failed")
            self.msg_queue.put(f"[Error!] {name} failed: {e}\n")
        finally:
            self.stop_flag = True
            self.stop_proc_threads_flag = False

    def inference_worker(self, stop):
        """Runs in self.inference_thread"""
        args = namedtuple("args", ["input_dir", "output_dir"])
        args_parsed = args(self._folder_path_in, self._folder_path_out)
        self.run_worker("Inference", run_inference, args_parsed, self.msg_queue, stop, self.inference_model_name,
                        None, self.scale_method)

    def calc_mass_worker(self, stop):
        """Runs in self.mass_calc_thread"""
        args = namedtuple("args", ["output_dir"])
        args_parsed = args(self._folder_path_out)
        self.run_worker("Mass calculation", run_calc_mass, args_parsed, self.msg_queue, stop,
                        self.spline_interpolation_algorithm)

    def report_worker(self, stop):
        """Runs in self.report_thread"""
        args = namedtuple("args", ["input_dir", "output_dir"])
        args_parsed = args(self._folder_path_in, self._folder_path_out)
        self.run_worker("Report generation", generate_report, args_parsed, self.icon_path, self.msg_queue, stop)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    app.exec_()
