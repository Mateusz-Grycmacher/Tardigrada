"""Openly licensed microscope photos of other small organisms (rotifers, nematodes, ciliates, testate amoebae, desmids,
cyanobacteria...) from iNaturalist: backgrounds and look-alikes without tardigrades for the synthetic scenes, so that
the models learn not to detect them. One photo per observation; licences as in download.py (CC0, CC BY, CC BY-SA).

    python -m keypoints_detector.open_dataset.download_other --per_taxon 80
"""
from argparse import ArgumentParser
from pathlib import Path

import keypoints_detector.config as cfg
from keypoints_detector.open_dataset.download import (INAT_API, INAT_LICENSES, Client, download, write_attribution,
                                                      write_manifest)

OUT_DIR = Path(cfg.REPO_ROOT) / "src/keypoints_detector/datasets/open_web_other"
# organisms of the same samples (moss, soil, cryoconite, freshwater), photographed under a microscope
TAXA = {"Rotifera": 126917, "Nematoda": 54960, "Ciliophora": 118996, "Arcellinida": 245929,
        "Zygnematophyceae": 123848, "Cyanobacteria": 67334, "Euglenida": 142257, "Gastrotricha": 151829,
        "Ostracoda": 68764}


def taxon_rows(client, group, taxon_id, limit):
    rows, id_above = [], 0
    while len(rows) < limit:
        page = client.get(f"{INAT_API}/observations", params={
            "taxon_id": taxon_id, "photo_license": ",".join(INAT_LICENSES), "per_page": 200, "order_by": "id",
            "order": "asc", "id_above": id_above, "quality_grade": "research,needs_id"}).json()["results"]
        if not page:
            break
        for obs in page:
            photo = next((p for p in obs.get("photos", []) if p.get("license_code") in INAT_LICENSES
                          and not p.get("hidden") and not p.get("flags")), None)
            if photo is None:
                continue
            licence, name, url = INAT_LICENSES[photo["license_code"]]
            user, taxon, dims = obs.get("user") or {}, obs.get("taxon") or {}, photo.get("original_dimensions") or {}
            rows.append({"file": f"images/{licence}/inat_{photo['id']}.jpg", "source": "iNaturalist",
                         "license_group": licence, "license": name, "license_url": url,
                         "author": user.get("name") or user.get("login", ""),
                         "attribution": photo.get("attribution", ""),
                         "source_page": obs.get("uri") or f"https://www.inaturalist.org/observations/{obs['id']}",
                         "download_url": photo["url"].replace("/square.", "/original."),
                         "title": f"iNaturalist observation {obs['id']}, photo {photo['id']}",
                         "taxon": taxon.get("name", ""), "taxon_rank": taxon.get("rank", ""), "tardigrade_class": group,
                         "quality_grade": obs.get("quality_grade", ""), "width": dims.get("width", ""),
                         "height": dims.get("height", "")})
            if len(rows) >= limit:
                break
        id_above = page[-1]["id"]
    print(f"{group}: {len(rows)} photos", flush=True)
    return rows


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--per_taxon", type=int, default=80)
    parser.add_argument("-o", "--out_dir", default=str(OUT_DIR))
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    client = Client({"api.inaturalist.org": 1.0, "inaturalist-open-data.s3.amazonaws.com": 0.3})
    rows = [row for group, taxon_id in TAXA.items() for row in taxon_rows(client, group, taxon_id, args.per_taxon)]
    rows = download(client, rows, out)
    write_manifest(rows, out)
    write_attribution(rows, out)
    print(f"{len(rows)} files in {out}")
