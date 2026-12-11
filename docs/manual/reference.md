# Reference

## Analysis bookmark

| control | what it does |
|---|---|
| **Photos – Browse…** | The folder with the photos (`png`, `tif`, `jpg`, `jpeg`). |
| **Results – Browse…** | The folder of the results: the `json` files, `results.csv` and the `report` folder. |
| **Detection model** | YOLO26m pose, YOLO26 + HRNet or YOLO26 + DINOv2; see [Models and options](models.md). |
| **Skeleton prior** | YOLO26 + HRNet and YOLO26 + DINOv2 only: the most plausible skeleton; see [Skeleton prior](models.md#skeleton-prior). |
| **Scale detection** | Scale bar classifier or Contours + rules (older). |
| **Body curve fit** | Quadratic, Cubic or Linear. |
| **1. Detect tardigrades** | Finds the tardigrades and the scale in all photos of the folder; one `json` file per photo. |
| **2. Measure** | Length, width and biomass of every tardigrade: `results.csv`. |
| **3. Create report** | The `report` folder: `BiomassReport.pdf` and the photos with the results. |
| **Stop** | Stops the running step. |
| **Clear log** | Clears the log. |

## Correction bookmark

| control | what it does |
|---|---|
| **Previous**, **Next** | The previous or the next photo of the list. |
| **Add object** | A new tardigrade or scale: choose the class, then click two corners of its rectangle. |
| **Delete** | Deletes the selected tardigrade. |
| **Scale value** and its unit | The real length of the scale bar (nm, µm, mm, cm). |
| **Scale pixels** | The length of the scale bar in pixels; *none*: no scale. |
| colour samples | The palette of the classes: Bright, Neon or Deep. |
| **Autosave** | Saves the changes when another photo is opened. |
| **Save** | Saves the changes of the photo. |
| **Photos** list | Double-click a photo to open it. |

## Keyboard and mouse

| shortcut | action |
|---|---|
| **F1** | This manual, at the page of the current bookmark. |
| **Ctrl+S** | Save the changes of the photo. |
| **Delete** | Delete the selected tardigrade. |
| **Ctrl + mouse wheel** | Zoom in and out. |
| drag | Move a rectangle, a label or a keypoint. |
| double-click a rectangle | Resize it with the mouse; click to finish. |
| double-click a label | The next class. |

## Output files

All in the results folder.

### `<photo>.json`

The objects of one photo, written by *Detect tardigrades* and changed by the *Correction* bookmark.

| field | meaning |
|---|---|
| `path` | The photo. |
| `scale_value` | The real length of the scale bar, µm (0: no scale). |
| `scale_bbox` | The rectangle of the scale bar, `[x1, y1, x2, y2]` in pixels (empty: no scale). |
| `inference` | How the photo was processed: the TarMass version, the model, the skeleton prior and the scale reading (shown in the report). |
| `annotations` | The tardigrades, each with the fields below. |
| `label` | The class: 1 Eutardigrada black, 2 Heterotardigrada Echiniscus, 3 Eutardigrada translucent, 4 Heterotardigrada aquatic, 5 Heterotardigrada other, 6 Eutardigrada, 7 Heterotardigrada. |
| `bbox` | The rectangle, `[x1, y1, x2, y2]` in pixels. |
| `keypoints` | The 7 keypoints, `[x, y]` in pixels: 1–5 along the body, 6–7 the width. |
| `score` | The confidence of the model, 0–1 (detections only). |
| `suspect` | YOLO26 + HRNet or DINOv2 with *Skeleton prior*: `true` when the skeleton breaks the usual geometry of a tardigrade. |

### `results.csv`

One row per tardigrade, written by *Measure*.

| column | meaning |
|---|---|
| `img_path` | The photo. |
| `id` | The number of the tardigrade in the `json` file of the photo (from 0). |
| `class` | The class (`eutar…` or `heter…`). |
| `group` | `eutar` (Eutardigrada) or `heter` (Heterotardigrada): sets the biomass equation. |
| `length` | Length, µm. |
| `width` | Width, µm. |
| `biomass` | Biomass, µg. |
| `score` | The confidence of the model, 0–1 (empty for a tardigrade added in *Correction*). |
| `suspect` | `True` when the skeleton breaks the usual geometry (see the `json` file). |
| `um_per_px` | µm per pixel of the photo, from its scale bar. |
| `spline` | The curve fitted through the body keypoints (*quadratic*, *cubic* or *slinear*). |
| `fitted_points` | The points of the fitted body curve, in pixels. |

Tardigrades whose length or width cannot be calculated (e.g. both width points in one place) have no row; neither have
the tardigrades of a photo without a scale bar.

### `report/`

- `BiomassReport.pdf`:
  - the date, the TarMass version and the settings (model, skeleton prior, scale reading, body curve);
  - the number of photos and tardigrades, the total biomass and the median biomass of a tardigrade;
  - warnings: the photos without a scale bar (not measured, not in the totals), the detected tardigrades that could
    not be measured, the skeletons to check;
  - per group (Eutardigrada, Heterotardigrada): the number, the total biomass and the median and quartiles of the
    length, width and biomass, with their histograms;
  - per photo: the scale, µm per pixel, the measured and detected tardigrades, the biomass;
  - the photos with the results, and the method (equations and density).
- `images/<photo>_results.jpg`: every photo at full size, each tardigrade with its number (its `id` + 1 in
  `results.csv`), body curve, width and biomass, the scale bar and a panel with the totals of the photo.
- `summary_per_photo.csv`: the table per photo of the report.
