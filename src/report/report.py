"""The report of a folder: the annotated photos (report/images), a table per photo (summary_per_photo.csv) and the PDF
(report/pdf.py), from results.csv and the json of each photo."""
import ast
import io
import shutil
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import ujson
from PIL import Image, ImageDraw, ImageFont

import keypoints_detector.config as cfg
from estimate_biomass import prepare_paths
from report.pdf import ReportPDF

FONTS = Path(matplotlib.get_data_path()) / "fonts/ttf"  # DejaVu: also µ and the letters of other languages
GROUP_COLOURS = {"eutar": "#257de0", "heter": "#f47230"}  # the same in the charts of the PDF
GROUP_NAMES = {"eutar": "Eutardigrada", "heter": "Heterotardigrada"}
SCALE_COLOUR = "#00b894"
MODEL_NAMES = {"yolo": "YOLO26-pose", "yolo_hrnet": "YOLO26 + HRNet", "yolo_dinov2": "YOLO26 + DINOv2"}
PDF_PHOTO_WIDTH = 1400  # px of the photos in the PDF (the full size ones are in report/images)


def group_of(label):
    """eutar / heter of a label of the json (an index of cfg.ANNOTATION_CLASSES); None for a class not measured"""
    name = cfg.ANNOTATION_CLASSES[int(label)]
    return cfg.training_class(name) if name in cfg.ANNOTATION_CLASSES[1:] else None


def load_results(results_path):
    """The measured tardigrades of results.csv; None if there are none"""
    try:
        df = pd.read_csv(results_path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return None
    if df.empty or "biomass" not in df:
        return None
    df["fitted_points"] = df["fitted_points"].apply(lambda x: np.array(ast.literal_eval(x), dtype=float))
    if "group" not in df:  # results.csv of an older version
        df["group"] = df["class"].map(cfg.training_class)
    for column, default in (("suspect", False), ("score", np.nan), ("um_per_px", np.nan), ("spline", "quadratic")):
        if column not in df:
            df[column] = default
    return df


def photo_summary(img_path, js, objects):
    """One row of summary_per_photo.csv"""
    scale_bbox = js.get("scale_bbox") or []
    scale_um = js.get("scale_value") or np.nan
    bar = max(abs(scale_bbox[0] - scale_bbox[2]), abs(scale_bbox[1] - scale_bbox[3])) if len(scale_bbox) == 4 else 0
    return {"photo": img_path.name,
            "scale_um": scale_um if bar else np.nan,
            "um_per_px": scale_um / bar if bar and np.isfinite(scale_um) else np.nan,
            "detected": len(js["annotations"]),
            "measured": len(objects),
            "eutar": int((objects["group"] == "eutar").sum()),
            "heter": int((objects["group"] == "heter").sum()),
            "biomass_ug": objects["biomass"].sum() if len(objects) else np.nan,
            "biomass_median_ug": objects["biomass"].median() if len(objects) else np.nan,
            "length_median_um": objects["length"].median() if len(objects) else np.nan,
            "suspect": int(sum(a.get("suspect", False) for a in js["annotations"]))}


def free_corner(size, boxes, panel):
    """The corner of the photo where the panel covers the least of the boxes (tardigrades and the scale bar)"""
    width, height = size
    pw, ph = panel
    best, best_cover = (0, 0), None
    for x, y in ((0, 0), (width - pw, 0), (0, height - ph), (width - pw, height - ph)):
        cover = sum(max(0, min(x + pw, b[2]) - max(x, b[0])) * max(0, min(y + ph, b[3]) - max(y, b[1])) for b in boxes)
        if best_cover is None or cover < best_cover:
            best, best_cover = (x, y), cover
    return best


def draw_photo(img_path, js, objects, summary):
    """The photo with each tardigrade (its number in results.csv, spline, width and biomass), the scale bar and a
    panel with the totals. Every mark is drawn in its colour over a dark or light edge, so it is seen on any photo."""
    img = Image.open(img_path).convert("RGB")
    k = max(img.size) / 2560  # the sizes below are for a 2560 px photo
    line = max(2, round(4 * k))
    font = ImageFont.truetype(str(FONTS / "DejaVuSans-Bold.ttf"), max(14, round(40 * k)))
    panel_font = ImageFont.truetype(str(FONTS / "DejaVuSans.ttf"), max(14, round(44 * k)))
    draw = ImageDraw.Draw(img)

    def edged_line(points, colour):
        draw.line(points, fill="white", width=line + 2 * max(1, line // 2), joint="curve")
        draw.line(points, fill=colour, width=line, joint="curve")

    boxes = []
    for i, ann in enumerate(js["annotations"]):
        colour = GROUP_COLOURS.get(group_of(ann["label"]), "#9c9c9c")
        x0, y0, x1, y1 = ann["bbox"]
        boxes.append((x0, y0, x1, y1))
        draw.rectangle((x0 - 1, y0 - 1, x1 + 1, y1 + 1), outline="black", width=line + 2)
        draw.rectangle((x0, y0, x1, y1), outline=colour, width=line)
        measured = objects[objects["id"] == i]
        if len(measured):
            edged_line([tuple(p) for p in measured.iloc[0]["fitted_points"]], colour)
            right, left = np.asarray(ann["keypoints"][-2:], dtype=float)[:, :2]
            edged_line([tuple(right), tuple(left)], colour)
            label = f"{i + 1}  {measured.iloc[0]['biomass']:.2f} µg"
        else:
            label = f"{i + 1}  not measured"
        if ann.get("suspect"):
            label += "  (check)"
        draw.text((x0, y0 - font.size - line), label, fill=colour, font=font, stroke_width=max(2, line // 2 + 1),
                  stroke_fill="black")

    scale_bbox = js.get("scale_bbox") or []
    if len(scale_bbox) == 4:
        x0, y0, x1, y1 = scale_bbox
        boxes.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
        draw.rectangle(boxes[-1], outline="black", width=line + 2)
        draw.rectangle(boxes[-1], outline=SCALE_COLOUR, width=line)

    lines = [(img_path.name, "#1F2933")]
    if np.isfinite(summary["scale_um"]):
        lines.append((f"scale: {summary['scale_um']:g} µm", "#1F2933"))
        lines.append((f"tardigrades: {summary['measured']} measured of {summary['detected']} "
                      f"(Eu {summary['eutar']}, Het {summary['heter']})", "#1F2933"))
        lines.append((f"biomass: {summary['biomass_ug']:.2f} µg" if summary["measured"] else "biomass: –",
                      "#1F2933"))
    else:
        lines.append(("scale not found: not measured", "#B42318"))
        lines.append((f"tardigrades detected: {summary['detected']}", "#1F2933"))
    pad = round(18 * k)
    step = panel_font.size + pad // 2
    panel = (max(draw.textlength(text, font=panel_font) for text, _ in lines) + 2 * pad, len(lines) * step + pad)
    x, y = free_corner(img.size, boxes, (panel[0] + 2 * pad, panel[1] + 2 * pad))
    x, y = x + pad, y + pad
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(overlay).rounded_rectangle((x, y, x + panel[0], y + panel[1]), radius=pad,
                                              fill=(255, 255, 255, 220))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(img)
    for n, (text, colour) in enumerate(lines):
        draw.text((x + pad, y + pad // 2 + n * step), text, fill=colour, font=panel_font)
    return img


def generate_report(args, icon_path, queue, stop):
    report_path = args.output_dir / "report"
    if report_path.is_dir():
        shutil.rmtree(str(report_path))
    (report_path / "images").mkdir(parents=True)

    results_path = args.output_dir / "results.csv"
    df = load_results(results_path)
    if df is None:
        queue.put(f"[Error!] No measurements in {results_path}, run 'Measure' first.\n")
        return

    summaries, pdf_photos, settings = [], [], {}
    for img_path in sorted(prepare_paths(args)):
        if stop():
            queue.put("Processing stopped.\n")
            return
        json_path = args.output_dir / f"{img_path.stem}.json"
        if not json_path.is_file():  # not processed by the inference
            queue.put(f"[Error!] Skipping {str(img_path)}: no {json_path.name}.\n")
            continue
        try:
            with json_path.open("r") as f:
                js = ujson.load(f)
            settings = settings or js.get("inference", {})
            objects = df[df["img_path"] == str(img_path)]
            summary = photo_summary(img_path, js, objects)
            img = draw_photo(img_path, js, objects, summary)
        except Exception as e:  # a broken photo or json: the others still go to the report
            queue.put(f"[Error!] Skipping {str(img_path)}: {e}\n")
            continue
        img.save(report_path / "images" / f"{img_path.stem}_results.jpg", quality=90)
        small = img.copy()
        small.thumbnail((PDF_PHOTO_WIDTH, PDF_PHOTO_WIDTH))
        jpeg = io.BytesIO()  # as a JPEG: fpdf2 would keep a PIL image lossless, about 2 MB per photo
        small.save(jpeg, format="JPEG", quality=80)
        pdf_photos.append((jpeg, small.size))
        summaries.append(summary)
        queue.put(f"Image processed: {str(img_path)}\n")

    photos = pd.DataFrame(summaries)
    if len(photos):
        photos.to_csv(report_path / "summary_per_photo.csv", index=False)
    settings = {"version": settings.get("version"),
                "model": MODEL_NAMES.get(settings.get("model"), settings.get("model")),
                "skeleton_prior": settings.get("skeleton_prior"), "scale_method": settings.get("scale_method"),
                "spline": df["spline"].iloc[0]}
    pdf = ReportPDF(df, photos, pdf_photos, settings, Path(args.input_dir), icon_path)
    pdf.generate()
    pdf.output(str(report_path / "BiomassReport.pdf"))
    queue.put("Report generated.\n")
