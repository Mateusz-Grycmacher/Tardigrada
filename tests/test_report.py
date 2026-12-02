"""PDF report: generate_report on synthetic results (results.csv, per-image json and images)."""
import queue
from collections import namedtuple

import cv2
import numpy as np
import pandas as pd
import pytest
import ujson

pytest.importorskip("fpdf")
from report.report import draw_bbox_with_label, generate_report  # noqa: E402

Args = namedtuple("args", ["input_dir", "output_dir"])


def drain(q):
    out = []
    while not q.empty():
        out.append(q.get())
    return "".join(out)


@pytest.fixture
def icon(tmp_path):
    path = tmp_path / "icon.png"
    cv2.imwrite(str(path), np.full((32, 32, 3), 200, np.uint8))
    return path


def make_dataset(tmp_path, with_json=True):
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    rows = []
    rng = np.random.default_rng(0)
    for k in range(2):
        img_path = in_dir / f"img{k}.jpg"
        cv2.imwrite(str(img_path), np.full((400, 600, 3), 128, np.uint8))
        annotations = []
        for i in range(3):
            x = 50 + 150 * i
            pts = [[x + 10 * j, 100 + 5 * j] for j in range(5)] + [[x + 20, 95], [x + 20, 115]]
            annotations.append({"bbox": [x - 5, 90, x + 55, 130], "label": 1 + i % 3, "keypoints": pts})
            rows.append({"img_path": str(img_path), "id": i, "class": ["eutar_bla", "heter_ech", "eutar_tra"][i],
                         "length": 200 + rng.normal(0, 20), "width": 50 + rng.normal(0, 5),
                         "biomass": 0.3 + rng.normal(0, 0.05), "fitted_points": str(pts[:5])})
        if with_json:
            with (out_dir / f"img{k}.json").open("w") as f:
                ujson.dump({"scale_value": 100, "scale_bbox": [500, 350, 590, 390] if k == 0 else [],
                            "annotations": annotations}, f)
    pd.DataFrame(rows).to_csv(out_dir / "results.csv", index=False)
    return Args(in_dir, out_dir)


def test_report_generated(tmp_path, icon):
    args = make_dataset(tmp_path)
    q = queue.Queue()
    generate_report(args, icon, q, lambda: False)
    report = args.output_dir / "report"
    pdf = report / "BiomassReport.pdf"
    assert pdf.is_file() and pdf.read_bytes().startswith(b"%PDF")
    assert sorted(p.name for p in (report / "images").iterdir()) == ["img0_results.jpg", "img1_results.jpg"]
    assert len(list((report / "plots").glob("*.png"))) == 4
    assert "Report generated" in drain(q)


def test_report_regenerated_over_old_one(tmp_path, icon):
    args = make_dataset(tmp_path)
    generate_report(args, icon, queue.Queue(), lambda: False)
    (args.output_dir / "report" / "stale.txt").write_text("x")
    generate_report(args, icon, queue.Queue(), lambda: False)
    assert not (args.output_dir / "report" / "stale.txt").exists()


def test_missing_json_is_skipped(tmp_path, icon):
    args = make_dataset(tmp_path, with_json=False)
    q = queue.Queue()
    generate_report(args, icon, q, lambda: False)
    msgs = drain(q)
    assert "Report generated" in msgs and msgs.count("Skipping") == 2


@pytest.mark.parametrize("content", [None, "", "img_path,id,class,length,width,biomass,fitted_points\n"])
def test_no_results(tmp_path, icon, content):
    args = Args(tmp_path / "in", tmp_path / "out")
    args.input_dir.mkdir()
    args.output_dir.mkdir()
    if content is not None:
        (args.output_dir / "results.csv").write_text(content)
    q = queue.Queue()
    generate_report(args, icon, q, lambda: False)
    assert "No measurements" in drain(q)
    assert not (args.output_dir / "report" / "BiomassReport.pdf").exists()


def test_stop_flag(tmp_path, icon):
    args = make_dataset(tmp_path)
    q = queue.Queue()
    generate_report(args, icon, q, lambda: True)
    assert "Processing stopped" in drain(q)
    assert not list((args.output_dir / "report" / "images").iterdir())


def test_bbox_outside_image():
    img = np.zeros((50, 50, 3), np.uint8)
    out = draw_bbox_with_label(img, [-10.6, -3.2, 30.4, 60.9], "x")
    assert out.shape == img.shape and out.any() and not img.any()


def test_report_of_a_folder_with_polish_letters(tmp_path, icon):
    folder = tmp_path / "zdjęcia łódź"
    folder.mkdir()
    args = make_dataset(folder)
    q = queue.Queue()
    generate_report(args, icon, q, lambda: False)
    assert (args.output_dir / "report/BiomassReport.pdf").stat().st_size > 1000
    assert "[Error!]" not in drain(q)
