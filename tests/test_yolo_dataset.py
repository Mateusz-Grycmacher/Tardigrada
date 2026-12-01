from collections import Counter
from pathlib import Path

import pytest
import yaml

import keypoints_detector.config as cfg

pytestmark = pytest.mark.skipif(not Path(cfg.IMAGES_PATH).is_dir(), reason="needs the dataset")


def test_dataset_yaml(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    from keypoints_detector.yolo.train import dataset_yaml
    data = yaml.safe_load(Path(dataset_yaml()).read_text())
    assert data["kpt_shape"] == [7, 3] and data["flip_idx"] == [0, 1, 2, 3, 4, 6, 5]
    for split in ("train", "val", "test"):
        lines = Path(data[split]).read_text().splitlines()
        names = [n for n in (Path(cfg.SPLITS_DIR) / f"{split}.txt").read_text().splitlines() if n]
        assert set(lines) == {str(Path(cfg.IMAGES_PATH) / n) for n in names}
        assert all(Path(line).is_file() for line in lines)
        repeats = Counter(lines)
        if split == "train" and cfg.REPEAT_THRESH > 0:
            assert max(repeats.values()) > 1  # the photos with the rare class are repeated
        else:
            assert max(repeats.values()) == 1
