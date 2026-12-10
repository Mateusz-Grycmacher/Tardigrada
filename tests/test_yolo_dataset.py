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


def test_synthetic_scenes_only_in_train(tmp_path, monkeypatch):
    import keypoints_detector.yolo.train as train
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    monkeypatch.setattr(train, "yolo_images", lambda n: [tmp_path / f"scene_{i}.jpg" for i in range(n)])
    real = {s: Path(p).read_text() for s, p in yaml.safe_load(Path(train.dataset_yaml()).read_text()).items()
            if s in ("train", "val", "test")}
    mixed = yaml.safe_load(Path(train.dataset_yaml(synthetic=3)).read_text())
    added = Path(mixed["train"]).read_text()
    assert added.startswith(real["train"]) and added[len(real["train"]):].count("scene_") == 3
    assert all(Path(mixed[s]).read_text() == real[s] for s in ("val", "test"))
