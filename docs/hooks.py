"""MkDocs hook (mkdocs.yml): the version of the app (src/version.py) in the title of the manual."""
import re
from pathlib import Path


def on_config(config):
    version = re.search(r'VERSION = "([^"]+)"', (Path(__file__).parents[1] / "src/version.py").read_text()).group(1)
    config["site_name"] = f"{config['site_name']} {version}"
    return config
