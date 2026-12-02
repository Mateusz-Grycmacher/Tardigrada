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


@pytest.mark.parametrize("name, um, length", [("1.jpg", 200, 264), ("OBE_21_01_2.jpg", 500, 272),
                                              ("Krio_7_FOR_20_04_p5.tif", 1000, 70), ("Black_001.jpg", 0, 0)])
def test_read_scale_classifier(name, um, length):
    """The bar found by the classifier (bar_detector) and its value read by EasyOCR next to it"""
    easyocr = pytest.importorskip("easyocr")
    if getattr(easyocr, "Reader", None) is None or not (IMAGES / name).is_file():
        pytest.skip("needs EasyOCR and the dataset")
    import cv2
    from scale_detector.scale_detector import read_scale
    scale, _ = read_scale(cv2.imread(str(IMAGES / name)), method="classifier")
    assert scale["um"] == um
    if um:
        x1, y1, x2, y2 = scale["bbox"]
        assert max(x2 - x1, y2 - y1) == pytest.approx(length, abs=2)
    else:
        assert scale["bbox"] == []


def test_bar_classifier_on_synthetic_bar():
    """A drawn black bar with its value on a plain background is a scale bar for the classifier"""
    import cv2
    import numpy as np
    from scale_detector.bar_detector import classify_bars
    img = np.full((800, 1200, 3), 170, np.uint8)
    cv2.rectangle(img, (900, 700), (1100, 707), (0, 0, 0), -1)
    cv2.putText(img, "100 um", (945, 685), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    bars = classify_bars(img)
    assert bars and abs(bars[0]["length"] - 201) <= 3
