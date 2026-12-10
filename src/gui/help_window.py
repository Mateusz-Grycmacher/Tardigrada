"""The user manual (mkdocs.yml: docs/manual built into build/manual), shown in a window of the app."""
import sys
from pathlib import Path

from PyQt5.QtCore import QUrl
from PyQt5.QtWebEngineWidgets import QWebEngineView
from PyQt5.QtWidgets import QMainWindow

ONLINE = "https://github.com/Mateusz-Grycmacher/Tardigrada/blob/main/docs/manual/"


def manual_dirs(repo_root):
    """Where the built manual is looked for: next to the executable, in the repository (mkdocs build), in the Docker
    image"""
    if getattr(sys, "frozen", False):
        return [Path(sys.executable).parent / "manual"]
    return [Path(repo_root) / "build/manual", Path("/opt/manual")]


def manual_url(page="index", anchor="", dirs=()):
    """The page of the built manual, or its Markdown source on GitHub when the manual was not built"""
    for folder in dirs:
        if (folder / f"{page}.html").is_file():
            url = QUrl.fromLocalFile(str(folder / f"{page}.html"))
            break
    else:
        url = QUrl(ONLINE + f"{page}.md")
    if anchor:
        url.setFragment(anchor)
    return url


class HelpWindow(QMainWindow):
    def __init__(self, repo_root):
        super().__init__()
        self.dirs = manual_dirs(repo_root)
        self.setWindowTitle("TarMass User Manual")
        self.resize(1240, 820)  # wide enough for the navigation of the manual on the left
        self.webView = QWebEngineView()
        self.webView.titleChanged.connect(lambda title: self.setWindowTitle(title or "TarMass User Manual"))
        self.setCentralWidget(self.webView)

    def open(self, page="index", anchor=""):
        """Shows a page of the manual (a file of docs/manual without .md), at the heading anchor if given"""
        self.webView.setUrl(manual_url(page, anchor, self.dirs))
        self.show()
        self.raise_()
        self.activateWindow()
