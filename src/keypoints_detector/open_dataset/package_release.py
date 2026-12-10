"""The annotated internet photos (datasets/annotate_heter, annotate_eutar) as a zip for a release: per folder the
photos that have annotations, annotations.json (COCO keypoints, with the author, licence and source page of each photo),
the splits, and ATTRIBUTION.md / attribution.csv with the author and licence of every photo.

The photos keep their own licences (CC BY 4.0, CC BY-SA 4.0, CC0 1.0, as published on iNaturalist); the annotations are
licensed under CC BY 4.0. The mosaics (dataset_537) are not part of it.

    python package_release.py -o ../../../build/web_photos.zip
"""
import csv
import io
import json
import zipfile
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from keypoints_detector.open_dataset.training import DATASETS_DIR, WEB_DATASETS

FIELDS = ("photo", "taxon", "author", "license", "license_url", "source_page")
README = """# Annotated internet photos of tardigrades

Photos of tardigrades from iNaturalist, under open licences, annotated for TarMass with the same 7 keypoints and
classes as `dataset_270` (COCO keypoints, `annotations.json` in each folder):

- `annotate_heter`: mostly Heterotardigrada (*Echiniscus* and other Echiniscidae);
- `annotate_eutar`: Eutardigrada.

`splits/` holds the train / val / test split of each folder (by observation, so the photos of one observation stay in
one split). Unzip into `src/keypoints_detector/datasets/`.

## Licences

The **photos keep the licences of their authors**: {licences}. The author, licence and source page of every photo are
in `ATTRIBUTION.md` and `attribution.csv` of each folder, and in the `images` entries of `annotations.json`. Photos under
CC BY-SA 4.0 must be shared under the same licence when changed.

The **annotations** (boxes, keypoints, classes) are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (TarMass project).
"""


def attribution_md(folder, rows):
    lines = [f"# Photos of {folder}", "", "| photo | taxon | author | licence | source |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['photo']} | *{r['taxon']}* | {r['author']} | [{r['license']}]({r['license_url']}) "
                     f"| [{r['source_page'].rsplit('/', 1)[-1]}]({r['source_page']}) |")
    return "\n".join(lines) + "\n"


def package(out_path, folders=WEB_DATASETS):
    licences = Counter()
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in folders:
            folder = DATASETS_DIR / name
            coco = json.loads((folder / "annotations.json").read_text())
            rows = []
            for image in coco["images"]:
                missing = [k for k in FIELDS[1:] if not image.get(k)]
                if missing:
                    raise ValueError(f"{name}/{image['file_name']}: no {', '.join(missing)}")
                rows.append({"photo": image["file_name"], **{k: image[k] for k in FIELDS[1:]}})
                licences[image["license"]] += 1
                zf.write(folder / image["file_name"], f"{name}/{image['file_name']}", zipfile.ZIP_STORED)
            zf.write(folder / "annotations.json", f"{name}/annotations.json")
            for split in sorted((folder / "splits").glob("*.txt")):
                zf.write(split, f"{name}/splits/{split.name}")
            buffer = io.StringIO()
            writer = csv.DictWriter(buffer, FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            zf.writestr(f"{name}/attribution.csv", buffer.getvalue())
            zf.writestr(f"{name}/ATTRIBUTION.md", attribution_md(name, rows))
        text = ", ".join(f"{k} ({v} photos)" for k, v in licences.most_common())
        zf.writestr("README.md", README.format(licences=text))
    return licences


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-o", "--out", type=Path, default=Path("web_photos.zip"))
    args = parser.parse_args()
    counts = package(args.out)
    print(f"{args.out} ({args.out.stat().st_size / 2 ** 20:.1f} MB): {dict(counts)}")
