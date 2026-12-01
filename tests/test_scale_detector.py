from pathlib import Path

import pytest

from scale_detector.scale_detector import calc_overlap_perc, change_to_um

IMAGES = Path(__file__).resolve().parents[1] / "src/keypoints_detector/datasets/dataset_270/images"


@pytest.mark.parametrize("text, um", [("200um", 200), ("200 um", 200), ("1000 µm", 1000), ("0.5mm", 500),
                                      ("0,5 mm", 500), ("2 mm", 2000), ("1cm", 10000),
                                      ("100m", 100)])  # "µ" not read by the OCR
def test_scale_value_in_um(text, um):
    assert change_to_um(text) == pytest.approx(um)


@pytest.mark.parametrize("text", ["um", "12", "5.mm", "mm200", "", "abc"])
def test_not_a_scale(text):
    assert change_to_um(text) is None


def test_overlap():
    assert calc_overlap_perc([0, 10, 0, 10], [0, 10, 0, 10]) == 1
    assert calc_overlap_perc([0, 10, 0, 10], [20, 30, 20, 30]) == 0


@pytest.mark.parametrize("name, um, width", [("1.jpg", 200, 267), ("OBE_21_01_2.jpg", 500, 276),
                                             ("Krio_7_FOR_20_04_p5.tif", 1000, 73)])
def test_read_scale(name, um, width):
    """The whole scale reading (EasyOCR and the bar), checked by hand on these photos."""
    easyocr = pytest.importorskip("easyocr")
    if getattr(easyocr, "Reader", None) is None or not (IMAGES / name).is_file():
        pytest.skip("needs EasyOCR and the dataset")
    import cv2
    from scale_detector.scale_detector import read_scale
    scale, _ = read_scale(cv2.imread(str(IMAGES / name)))
    assert scale["um"] == um
    assert scale["bbox"][2] - scale["bbox"][0] == width
