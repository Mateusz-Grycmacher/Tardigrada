import json
import queue
from argparse import Namespace

import numpy as np
import pandas as pd
import pytest

import estimate_biomass as eb
from keypoints_detector.morphometry import biomass

# a straight tardigrade 200 px long and 40 px wide; the scale bar is 100 px = 50 um, so 1 px = 0.5 um
AXIS = [[100 + 50 * i, 100] for i in range(5)]
KPTS = AXIS + [[220, 80], [220, 120]]
SCALE = {"um": 50.0, "bbox": [0, 0, 100, 10]}


def predicted(label):
    return {"bboxes": np.array([[90, 70, 310, 130]], dtype=float), "keypoints": np.array([KPTS], dtype=float),
            "labels": np.array([label])}


@pytest.mark.parametrize("label, heter", [(1, False), (2, True), (3, False), (4, True), (5, True)])
def test_calculate_mass(label, heter):
    df, _ = eb.calculate_mass(predicted(label), SCALE, "x.jpg")
    assert df["length"].iloc[0] == pytest.approx(100) and df["width"].iloc[0] == pytest.approx(20)
    assert df["biomass"].iloc[0] == pytest.approx(float(biomass(100.0, 20.0, heter)))


def test_calculate_mass_without_scale():
    q = queue.Queue()
    df, _ = eb.calculate_mass(predicted(1), {"um": 0.0, "bbox": []}, "x.jpg", queue=q)
    assert df.empty and "Empty scale bbox" in q.get()


def test_object_without_width_is_skipped():
    p = predicted(1)
    p["keypoints"][0, 6] = p["keypoints"][0, 5]
    df, _ = eb.calculate_mass(p, SCALE, "x.jpg")
    assert df.empty


def test_fit_spline_falls_back_to_the_box():
    q = queue.Queue()
    pts = eb.fit_spline([0, 0, 10, 20], np.zeros((7, 2)), 7, q)  # all keypoints at one place: no spline
    assert pts.tolist() == [[0, 0], [10, 20]] and "Bspline error" in q.get()


def test_run_calc_mass(tmp_path):
    ok = {"path": "/x/a.jpg", "scale_value": 50.0, "scale_bbox": [0, 0, 100, 10],
          "annotations": [{"label": 1, "bbox": [90, 70, 310, 130], "keypoints": KPTS}]}
    (tmp_path / "a.json").write_text(json.dumps(ok))
    (tmp_path / "b.json").write_text(json.dumps({"path": "/x/b.jpg", "annotations": ok["annotations"]}))  # no scale
    (tmp_path / "c.json").write_text("{broken")
    q = queue.Queue()
    eb.run_calc_mass(Namespace(output_dir=tmp_path), q, lambda: False)
    messages = [q.get() for _ in range(q.qsize())]
    results = pd.read_csv(tmp_path / "results.csv")
    assert list(results["img_path"]) == ["/x/a.jpg"] and results["length"].iloc[0] == pytest.approx(100)
    assert any("Skipping" in m for m in messages) and messages[-1].startswith("Mass calculation finished")
