"""Download openly licensed tardigrade photos (iNaturalist, Wikimedia Commons) with the license and the author of each
file, for a dataset that can be redistributed with an open-source project.

Only licenses that allow redistribution and derivatives, also commercially, are kept: CC0, CC BY and CC BY-SA (the
last ones in a separate folder, because their derivatives must stay CC BY-SA). Everything else is skipped: NC, ND,
GFDL-only, all rights reserved, and the public domain marks of Wikimedia Commons, which would need a check of each file
("public domain" there may mean the US only, e.g. published before 1930, not the EU).

    python download.py                       # metadata and images into datasets/open_web
    python download.py --metadata_only       # only manifest.csv (to count the files first)
    python download.py --sources inat        # one source

Output: images/<license group>/<source>_<id>.<ext>, manifest.csv (one row per file), ATTRIBUTION.md and README.md.
Runs again without downloading files it already has.
"""
import csv
import hashlib
import html
import re
import time
from argparse import ArgumentParser
from datetime import date
from pathlib import Path

import requests

import keypoints_detector.config as cfg

OUT_DIR = Path(cfg.REPO_ROOT) / "src/keypoints_detector/datasets/open_web"
USER_AGENT = "tardigrade-open-dataset/0.1 (python-requests)"
INAT_API = "https://api.inaturalist.org/v1"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
TARDIGRADA_TAXON = 124337  # iNaturalist taxon ids
CLASS_TAXA = {152097: "Eutardigrada"}  # Heterotardigrada is looked up by name
INAT_LICENSES = {"cc0": ("cc0", "CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/"),
                 "cc-by": ("cc-by", "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/"),
                 "cc-by-sa": ("cc-by-sa", "CC BY-SA 4.0", "https://creativecommons.org/licenses/by-sa/4.0/")}
COMMONS_CATEGORIES = ["Category:Tardigrada"]
COMMONS_CLASS_CATEGORIES = {"Category:Eutardigrada": "Eutardigrada", "Category:Heterotardigrada": "Heterotardigrada"}
COMMONS_SKIP_CATEGORY = re.compile(r"(?i)\b(art|stamps?|logos?|fiction|culture|toys?|plush|sculptures?|cartoons?|"
                                   r"icons?|in space|video games?|memes?)\b")
IMAGE_MIMES = {"image/jpeg": "jpg", "image/png": "png", "image/tiff": "tif", "image/webp": "webp"}
FIELDS = ["file", "source", "license_group", "license", "license_url", "author", "attribution", "source_page",
          "download_url", "title", "taxon", "taxon_rank", "tardigrade_class", "quality_grade", "width", "height",
          "sha1", "retrieved"]


class Client:
    """requests session with a minimum delay between the calls of one host (the API rules of both sites)."""

    def __init__(self, delays):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.delays, self.last = delays, {}

    def get(self, url, **kwargs):
        host = url.split("/")[2]
        wait = self.delays.get(host, 0.5) - (time.monotonic() - self.last.get(host, 0))
        if wait > 0:
            time.sleep(wait)
        for attempt in range(4):
            self.last[host] = time.monotonic()
            response = self.session.get(url, timeout=60, **kwargs)
            if response.status_code in (429, 500, 502, 503, 504):
                time.sleep(10 * (attempt + 1))
                continue
            response.raise_for_status()
            return response
        response.raise_for_status()


def tardigrade_class(ancestor_ids, class_taxa):
    return next((name for taxon_id, name in class_taxa.items() if taxon_id in ancestor_ids), "unknown")


def inat_rows(client):
    """One row per openly licensed photo of the iNaturalist observations of Tardigrada (the license is checked per
    photo: an observation may have photos under different licenses). Locations are not stored."""
    class_taxa = dict(CLASS_TAXA)
    taxa = client.get(f"{INAT_API}/taxa", params={"q": "Heterotardigrada", "rank": "class"}).json()["results"]
    class_taxa.update({t["id"]: t["name"] for t in taxa if t["name"] == "Heterotardigrada"})
    rows, id_above = [], 0
    while True:
        # id_above instead of pages: stable when observations are added during the download
        page = client.get(f"{INAT_API}/observations", params={
            "taxon_id": TARDIGRADA_TAXON, "photo_license": ",".join(INAT_LICENSES), "per_page": 200,
            "order_by": "id", "order": "asc", "id_above": id_above}).json()["results"]
        if not page:
            break
        for obs in page:
            taxon = obs.get("taxon") or {}
            user = obs.get("user") or {}
            for photo in obs.get("photos", []):
                license_code = photo.get("license_code")
                if license_code not in INAT_LICENSES or photo.get("hidden") or photo.get("flags"):
                    continue
                group, name, url = INAT_LICENSES[license_code]
                dims = photo.get("original_dimensions") or {}
                rows.append({
                    "file": f"images/{group}/inat_{photo['id']}.jpg", "source": "iNaturalist",
                    "license_group": group, "license": name, "license_url": url,
                    "author": user.get("name") or user.get("login", ""),
                    "attribution": photo.get("attribution", ""),
                    "source_page": obs.get("uri") or f"https://www.inaturalist.org/observations/{obs['id']}",
                    "download_url": photo["url"].replace("/square.", "/original."),
                    "title": f"iNaturalist observation {obs['id']}, photo {photo['id']}",
                    "taxon": taxon.get("name", ""), "taxon_rank": taxon.get("rank", ""),
                    "tardigrade_class": tardigrade_class(set(taxon.get("ancestor_ids", [])) | {taxon.get("id")},
                                                         class_taxa),
                    "quality_grade": obs.get("quality_grade", ""),
                    "width": dims.get("width", ""), "height": dims.get("height", "")})
        id_above = page[-1]["id"]
        print(f"iNaturalist: {len(rows)} photos (observations up to id {id_above})", flush=True)
    return rows


def commons_files(client, max_depth=4):
    """Titles of the files in the categories and their subcategories (up to max_depth), without the categories of
    art, stamps, toys etc., with the category they were found in and the class (from the Eutardigrada or
    Heterotardigrada category above it). Prints the visited categories, to check that they are about the animals."""
    files, seen, queue = {}, set(), [(category, 0, "unknown") for category in COMMONS_CATEGORIES]
    while queue:
        category, depth, tardi_class = queue.pop(0)
        if category in seen:
            continue
        seen.add(category)
        tardi_class = COMMONS_CLASS_CATEGORIES.get(category, tardi_class)
        params = {"action": "query", "list": "categorymembers", "cmtitle": category, "cmtype": "file|subcat",
                  "cmlimit": 500, "format": "json"}
        while True:
            data = client.get(COMMONS_API, params=params).json()
            for member in data["query"]["categorymembers"]:
                title = member["title"]
                if title.startswith("Category:"):
                    if depth < max_depth and not COMMONS_SKIP_CATEGORY.search(title):
                        queue.append((title, depth + 1, tardi_class))
                else:
                    files.setdefault(title, (category, tardi_class))
            if "continue" not in data:
                break
            params.update(data["continue"])
    print(f"Wikimedia Commons: {len(seen)} categories, {len(files)} files:", *sorted(seen), sep="\n  ", flush=True)
    return files


def plain(text):
    return html.unescape(re.sub(r"<[^>]+>", "", text or "")).strip()


def commons_license_group(license_value, short_name):
    value = (license_value or short_name or "").lower()
    if value.startswith("cc0"):
        return "cc0"
    if re.match(r"cc-by-sa-\d", value):
        return "cc-by-sa"
    if re.match(r"cc-by-\d", value):
        return "cc-by"
    return None  # also public domain marks: they would need a check of each file


def commons_rows(client):
    """One row per openly licensed image of the Commons categories (license from the file's extmetadata)."""
    files = commons_files(client)
    titles, rows = sorted(files), []
    for start in range(0, len(titles), 50):
        data = client.get(COMMONS_API, params={
            "action": "query", "titles": "|".join(titles[start:start + 50]), "prop": "imageinfo",
            "iiprop": "url|extmetadata|mime|size", "iiurlwidth": 2048, "format": "json"}).json()
        for page in data["query"]["pages"].values():
            info = (page.get("imageinfo") or [{}])[0]
            meta = {key: value.get("value", "") for key, value in info.get("extmetadata", {}).items()}
            extension = IMAGE_MIMES.get(info.get("mime"))
            group = commons_license_group(meta.get("License"), meta.get("LicenseShortName"))
            if extension is None or group is None:
                continue
            author = plain(meta.get("Artist")) or plain(meta.get("Credit"))
            license_name = plain(meta.get("LicenseShortName"))
            rows.append({
                "file": f"images/{group}/commons_{page['pageid']}.{extension}", "source": "Wikimedia Commons",
                "license_group": group, "license": license_name, "license_url": meta.get("LicenseUrl", ""),
                "author": author, "attribution": f"{author}, {license_name}, via Wikimedia Commons",
                "source_page": info.get("descriptionurl", ""),
                "download_url": info.get("thumburl") or info.get("url", ""),
                "title": page["title"], "taxon": files[page["title"]][0].removeprefix("Category:"), "taxon_rank": "",
                "tardigrade_class": files[page["title"]][1], "quality_grade": "",
                "width": info.get("thumbwidth") or info.get("width", ""),
                "height": info.get("thumbheight") or info.get("height", "")})
    print(f"Wikimedia Commons: {len(rows)} openly licensed images", flush=True)
    return rows


def download(client, rows, out_dir):
    """Downloads the files that are not there yet; the same image (sha1) from another row is not saved twice."""
    by_hash = {}
    for i, row in enumerate(rows, 1):
        path = out_dir / row["file"]
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                content = client.get(row["download_url"]).content
            except requests.RequestException as error:
                print(f"skipped {row['download_url']}: {error}", flush=True)
                row["sha1"] = ""
                continue
            path.write_bytes(content)
            row["retrieved"] = date.today().isoformat()
        row["sha1"] = hashlib.sha1(path.read_bytes()).hexdigest()
        if row["sha1"] in by_hash and by_hash[row["sha1"]] != row["file"]:
            path.unlink()
            row["sha1"] = f"duplicate of {by_hash[row['sha1']]}"
        else:
            by_hash[row["sha1"]] = row["file"]
        if i % 100 == 0:
            print(f"downloaded {i} / {len(rows)}", flush=True)
    return [row for row in rows if row["sha1"] and not row["sha1"].startswith("duplicate")]


def write_manifest(rows, out_dir):
    old = {}
    manifest = out_dir / "manifest.csv"
    if manifest.exists():
        with manifest.open(newline="", encoding="utf-8") as file:
            old = {row["file"]: row for row in csv.DictReader(file)}
    with manifest.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        for row in rows:
            row.setdefault("retrieved", old.get(row["file"], {}).get("retrieved", ""))
            writer.writerow({key: row.get(key, "") for key in FIELDS})


def write_attribution(rows, out_dir):
    lines = ["# Attribution", "",
             "Each image keeps the license of its author, listed below and in `manifest.csv`. CC BY and CC BY-SA "
             "require this attribution in every copy; derivatives of CC BY-SA images (crops, resized copies, "
             "mosaics) must be licensed under CC BY-SA as well.", ""]
    for group in ("cc0", "cc-by", "cc-by-sa"):
        selected = [row for row in rows if row["license_group"] == group]
        if not selected:
            continue
        lines += [f"## {group} ({len(selected)} files)", "", "| file | author | license | source |", "|---|---|---|---|"]
        for row in selected:
            author = row["author"].replace("|", "/") or "unknown"
            lines.append(f"| `{row['file']}` | {author} | [{row['license']}]({row['license_url']}) | "
                         f"[{row['source']}]({row['source_page']}) |")
        lines.append("")
    (out_dir / "ATTRIBUTION.md").write_text("\n".join(lines), encoding="utf-8")


README = """# Open tardigrade images

Photos of tardigrades from iNaturalist and Wikimedia Commons, under licenses that allow redistribution and
derivatives, also commercially (files that would need a license check, e.g. public domain marks of Wikimedia
Commons, are left out). Downloaded by `src/keypoints_detector/open_dataset/download.py`.

## Licenses
The images are not licensed as a whole: **each file keeps the license of its author** (`manifest.csv`,
`ATTRIBUTION.md`):

- `images/cc0`: CC0 1.0, no conditions;
- `images/cc-by`: CC BY (4.0 on iNaturalist, the version in `manifest.csv` on Commons): credit the author, link the
  license and say if the image was changed;
- `images/cc-by-sa`: CC BY-SA: as CC BY, and changed copies (crops, resized images, mosaics) must be CC BY-SA too;
  kept apart so that this condition does not reach the other files;

The license is the one stated by the uploader on the source page at the date in `retrieved`. If an author asks to
remove a file, delete it and its row in `manifest.csv`.

The annotations made for these images are a separate work; their license is chosen by the dataset author (suggested:
CC BY 4.0).

## Fields of manifest.csv
`file`, `source`, `license_group`, `license`, `license_url`, `author`, `attribution` (as given by the source),
`source_page`, `download_url`, `title`, `taxon` and `taxon_rank` (iNaturalist identification; Commons: the category),
`tardigrade_class` (Eutardigrada / Heterotardigrada from the iNaturalist taxonomy, `unknown` if not identified that far),
`quality_grade` (iNaturalist), `width`, `height`, `sha1`, `retrieved`. Locations are not stored.
"""


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-o", "--out_dir", default=str(OUT_DIR))
    parser.add_argument("--sources", nargs="+", default=["inat", "commons"], choices=["inat", "commons"])
    parser.add_argument("--metadata_only", action="store_true", help="only manifest.csv, without the images")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # iNaturalist asks for at most ~1 API request per second; the images are on its open-data S3 bucket
    client = Client({"api.inaturalist.org": 1.0, "commons.wikimedia.org": 0.5,
                     "inaturalist-open-data.s3.amazonaws.com": 0.3, "upload.wikimedia.org": 0.5})
    rows = (inat_rows(client) if "inat" in args.sources else []) + \
           (commons_rows(client) if "commons" in args.sources else [])
    if not args.metadata_only:
        rows = download(client, rows, out)
    write_manifest(rows, out)
    write_attribution(rows, out)
    (out / "README.md").write_text(README, encoding="utf-8")
    groups = {g: sum(r["license_group"] == g for r in rows) for g in ("cc0", "cc-by", "cc-by-sa")}
    print(f"{len(rows)} files in {out}: {groups}")
