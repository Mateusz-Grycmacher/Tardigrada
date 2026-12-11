<p align="center"><img src="images/tarmass_logo.png" width="90"></p>

<h1 align="center">TarMass</h1>
<p align="center"><b>Fast and accurate tardigrade biomass estimation from microscope images</b></p>

<p align="center">
<img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white">
<img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white">
<img src="https://img.shields.io/badge/YOLO26--pose-Ultralytics-111F68">
<img src="https://img.shields.io/badge/HRNet-MMPose-0b7285">
<img src="https://img.shields.io/badge/DINOv2-ViT--S%2F14-0467DF">
<img src="https://img.shields.io/badge/ONNX_Runtime-005CED?logo=onnx&logoColor=white">
<img src="https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white">
<img src="https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white">
<img src="https://img.shields.io/github/v/release/Mateusz-Grycmacher/Tardigrada?label=version&color=blue">
<img src="https://img.shields.io/github/license/Mateusz-Grycmacher/Tardigrada">
</p>

TarMass is a desktop application that **detects, classifies and measures tardigrades** in stereomicroscope images and **estimates their biomass**. It replaces manual measurement of each specimen, lets the user correct any detection, and exports a PDF report with statistics.

It was developed in cooperation with **Adam Mickiewicz University in Poznań** and is used in glacial field research in Europe.

TarMass was presented as a poster at the [15th International Symposium on Tardigrada](https://tardigrada.uj.edu.pl/documents/149510060/0/Symposium+Book/d65a7235-deb1-47f4-b479-7fc69a532cb9) (Kraków, August 2022): *TarMass – a fast, accurate and easy to use tool for tardigrade biomass calculation* (Buda, Grycmacher & Zawierucha).

<p align="center">
<img src="images/tarmass_usage.gif" width="800">
</p>

## How it works

```
image ──► scale detection ──► species detection + anatomical keypoints ──► spline body fit ──► biomass ──► PDF report
          (bar + OCR)          (YOLO26-pose / YOLO26 + HRNet / YOLO26 + DINOv2)             (length & width)    (Hallas & Yeates)
```

1. **Scale detection:** finds the scale bar and reads its value with OCR (EasyOCR), so measurements are in µm. By default a classifier trained on synthetic scale bars chooses the bar; the older method (`cv2.findContours` [3] and a custom contour selector) can be selected in the app.
2. **Detection and keypoints:** a deep learning model detects each tardigrade, classifies it as *Eutardigrada* or *Heterotardigrada* (the 2 classes that set the biomass equation), and localises **7 anatomical keypoints**: 5 along the body axis and the 2 ends of the width behind the third pair of legs. Three approaches can be chosen in the app:

   | approach | how it works | initial weights |
   |---|---|---|
   | **YOLO26m-pose** [1] | one-stage detector and keypoints at 1280 px, the fastest | COCO-pose (Ultralytics) |
   | **YOLO26 + HRNet** [6] | top-down: YOLO26 finds the tardigrades, HRNet-W32 (MMPose [7]) places the keypoints in a 256×256 crop of each one, so also a small tardigrade is seen at the full input size; aimed at the highest keypoint accuracy | AP-10K animal keypoints [8] |
   | **YOLO26 + DINOv2** [9] | top-down as above, with a DINOv2 ViT-S/14 (with registers [10]) and a DPT-style neck [11] that joins the features of 4 blocks into heatmaps, in a 448×448 crop; more robust on photos of other microscopes | DINOv2 self-supervised weights (Meta AI) |

   The models are fine-tuned on a custom-annotated dataset of 270 stereomicroscope photos (5257 tardigrades), on 267 annotated, openly licensed photos of other microscopes from iNaturalist and on synthetic scenes made of the train tardigrades, with the same train / validation / test split for all of them. Keypoint R-CNN [2], the first approach of TarMass, is no longer part of the app since 1.1.0; its training code remains in `kpt_rcnn/`.
3. **Body geometry:** a spline (quadratic, cubic or slinear) is fitted through the body axis keypoints to measure the length, even for curved specimens; the width is the distance between the two width keypoints.
4. **Biomass:** mass is computed with the equations of Hallas & Yeates [4], [5]:

   - *Eutardigrada*: $$W = L \pi ({L \over 2R})^2 \times 1.04 \times 10^{-6}\ [\mu g]$$
   - *Heterotardigrada*: $$W = {1 \over 12} L \pi ({L \over R})^2 \times 1.04 \times 10^{-6}\ [\mu g]$$

   where *L* is the length in µm and *R* is the length-to-width ratio.

5. **Review and report:** a built-in correction and annotation tool lets the user fix detections or add new ones, then generates a PDF report.

<p align="center">
<img src="images/example_detection.jpg" width="49%">
<img src="images/tarmass_desktop.png" width="49%">
</p>

## Features

- Automatic detection, species classification and keypoint estimation, with three models to choose from
- Automatic scale reading, so no manual calibration is needed
- Interactive correction and annotation tool (PyQt5)
- PDF reports with biomass statistics
- Runs in Docker, or installed on Windows (PyInstaller + Inno Setup, the ONNX models on the CPU); without a GPU the models run with ONNX Runtime

## ML engineering

- **Keypoint approaches** trained on one shared split: YOLO26m-pose (zoom augmentation, oversampling of the rare class), a top-down YOLO26 + HRNet pipeline (MMPose; UDP heatmaps with DARK decoding, rotation ±180°, higher loss weight of the width points), and YOLO26 + DINOv2 (a ViT backbone and a DPT neck written for MMPose, frozen then layer-wise fine-tuning)
- **Synthetic training data**: tardigrades of the train split cut out with SAM 2.1, re-posed with their keypoints and pasted on procedural and real backgrounds through a simulated microscope, with the classes balanced (`src/synthetic/`)
- **Evaluation that follows the biomass**: detection without classes, classification, keypoint error, where the width is measured along the body, and the relative error of length, width and biomass computed exactly as in the app; all of it overall, per object size and per crowding (isolated / touching / overlapping tardigrades) (`src/keypoints_detector/metrics.py`)
- **Comparison and benchmark** of the approaches: accuracy on several photo sets (`evaluate_sets.py`, `compare_models.py`) and speed / memory on the GPU and the CPU (`benchmark.py`, `plot_tradeoff.py`)
- **Experiment tracking** with TensorBoard: losses, learning rate and val metrics of the YOLO, HRNet and DINOv2 runs
- **CPU inference with ONNX Runtime**: ONNX exports of all models; the top-down crops and heatmap decoding are reimplemented in NumPy, so the app runs HRNet and DINOv2 without MMPose
- **Datasets** published as GitHub releases: `dataset_270` under CC BY 4.0 (photos by Jakub Buda and Krzysztof Zawierucha, [v1.0.0](https://github.com/Mateusz-Grycmacher/Tardigrada/releases/tag/v1.0.0)) and the annotated internet photos, each photo with its author and licence (v1.1.0)
- **Releases** with semantic-release from Conventional Commits; the Windows installer is built and tested in GitHub Actions
- Exploratory data analysis notebook (`src/keypoints_detector/EDA.ipynb`)

## Results

Test photos never used for training or model selection: the test split of `dataset_270` (32 photos, 630 tardigrades) and, as photos of other microscopes, the test split of the annotated internet photos (74 tardigrades; released with the models). Errors are relative to the manual measurement of each tardigrade; the time is per photo on an RTX 3060 Laptop GPU and on 4 threads of a Ryzen 7 5800H CPU (ONNX Runtime).

<p align="center"><img src="images/biomass_error_vs_speed.png" width="95%"></p>

| | YOLO26-pose | YOLO26 + HRNet | YOLO26 + DINOv2 |
|---|---|---|---|
| detection recall / precision | 0.960 / 0.931 | 0.960 / 0.931 | 0.960 / 0.931 |
| class accuracy | 0.998 | 0.998 | 0.998 |
| length error, median | 2.7 % | 1.4 % | **1.3 %** |
| width error, median | 8.5 % | 5.0 % | **4.7 %** |
| biomass error, median | 17.2 % | 9.8 % | **9.4 %** |
| biomass error, median, small tardigrades | 22.9 % | 13.7 % | **12.4 %** |
| biomass bias | −3.5 % | **+1.2 %** | +3.8 % |
| internet photos: recall / precision | 0.743 / 0.611 | 0.743 / 0.611 | 0.743 / 0.611 |
| internet photos: class accuracy | 0.909 | 0.909 | 0.909 |
| internet photos: biomass error, median | 18.0 % | 10.4 % | **9.1 %** |
| time per photo with 20 tardigrades, GPU / CPU | **0.05 s / 1.1 s** | 0.33 s / 3.3 s | 0.92 s / 12.7 s |

YOLO26 + HRNet and YOLO26 + DINOv2 give the most accurate keypoints and biomass; DINOv2 is a little more accurate, but about 3–4 times slower, and YOLO26-pose is the fastest. The internet test set is small (74 tardigrades), so its differences are rough. On photos of other microscopes the detector still misses about a quarter of the tardigrades: check such photos in the correction tool.

The time of YOLO26-pose hardly depends on the number of tardigrades (one pass over the photo); the two top-down approaches run the keypoint model once per tardigrade, so their time grows with it:

**time per photo ≈ a + n × b**, with n the number of tardigrades in the photo; least-squares fit to the times of the 32 test photos (2 to 135 tardigrades found per photo):

| | a: per photo (GPU / CPU) | b: per tardigrade (GPU / CPU) |
|---|---|---|
| YOLO26-pose | 0.05 s / 1.1 s | – (the same pass) |
| YOLO26 + HRNet | 0.05 s / 1.1 s | 13 ms / 110 ms |
| YOLO26 + DINOv2 | 0.05 s / 1.0 s | 43 ms / 578 ms |

<p align="center"><img src="images/time_vs_tardigrades.png" width="95%"></p>

All metrics, per object size and per crowding, are in [docs/training.md](docs/training.md#comparison-and-benchmark).

See [docs/training.md](docs/training.md) for how to train a new [keypoint model](docs/training.md#a-new-keypoint-model-on-your-own-photos) or [scale bar classifier](docs/training.md#scale-bar-classifier), and the [user manual](docs/manual/index.md) for the application (built with `mkdocs build`, see `mkdocs.yml`; Help > User manual or F1 in the application).

## Getting started

### Model weights
The weights are not kept in the repository. `tarmass_weights.zip` in the [releases](https://github.com/Mateusz-Grycmacher/Tardigrada/releases) has all of them: unzip it in the repository root. The Windows installer already includes them. The models were trained on the train splits of `dataset_270` (190 photos; 48 for validation, 32 left out for the test; `src/keypoints_detector/splits`) and of the internet photos (`datasets/annotate_*/splits`), and on synthetic scenes, starting from the initial weights in the table above; [docs/training.md](docs/training.md) describes how to train them. The app looks for them at (`config.py`):

| model | weights | ONNX export (used without a GPU) |
|---|---|---|
| YOLO26m-pose (also the detector of YOLO26 + HRNet and YOLO26 + DINOv2) | `src/keypoints_detector/yolo/runs/pose/train/weights/best.pt` | `best.onnx` next to it |
| HRNet-W32 | `src/keypoints_detector/hrnet/checkpoints/hrnet_best.pth` with its config `hrnet_best.py` | `hrnet_best.onnx` next to it |
| DINOv2 ViT-S/14 | `src/keypoints_detector/dinov2/checkpoints/dinov2_best.pth` with its config `dinov2_best.py` | `dinov2_best.onnx` next to it |

### Compare the models
```bash
cd src/keypoints_detector
python compare_models.py --split test -o ../../results     # accuracy: one table per group of tardigrades
python benchmark.py --threads 4 -o ../../results           # time per photo and memory: GPU, CPU, ONNX
```

### Installation
Docker (Ubuntu 24.04, Python 3.12). There are two images, `cpu` (smaller) and `gpu` (torch with CUDA 12.1, needs the NVIDIA Container Toolkit):
```bash
docker compose build cpu   # or gpu
```

or a Python 3.10–3.12 environment (the comments in `requirements.txt` describe the CUDA and CPU builds of torch):
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Run the app
In Docker (Linux with X11 or XWayland), from the repository root:
```bash
docker compose run --rm cpu                               # or gpu
TARMASS_DATA=~/photos docker compose run --rm cpu         # a folder with photos, seen in the app as /data
docker compose run --rm cpu bash                          # a shell in the container
docker compose run --rm -w /tarmass cpu python -m pytest  # the tests
```
The repository is mounted at `/tarmass`, with the model weights and the results. Files are saved as user 1000; if `id -u` gives another number, set `TARMASS_UID` and `TARMASS_GID` (e.g. in a `.env` file).

In a Python environment:
```bash
cd src/
./run_gui_app.py
```

### Build the Windows installer
The installed app is a ready product: the ONNX exports of the models run on the CPU, without the training code. It is built with PyInstaller (`packaging/tarmass.spec`) and [Inno Setup 6](https://jrsoftware.org/isinfo.php) (`packaging/windows/tarmass.iss`, installs for the current user, without administrator rights). With [uv](https://docs.astral.sh/uv/) and Inno Setup installed and `tarmass_weights.zip` unzipped in the repository root, in PowerShell:
```powershell
powershell -ExecutionPolicy Bypass -File packaging\windows\build.ps1 -Test   # dist\TarMass-Setup-<version>.exe
```
The script builds the user manual, downloads the OCR models of the scale reading, builds `dist\TarMass` and the installer, and with `-Test` installs it, runs `tarmass-cli selftest` (models, scale reading, window, report, manual) and uninstalls it. `tarmass-cli selftest` also checks an installed copy.

### Releases
Releases are made by GitHub Actions from the commit messages ([Conventional Commits](https://www.conventionalcommits.org/), [python-semantic-release](https://python-semantic-release.readthedocs.io/), `pyproject.toml`). Every merge into `main` with a `feat:` commit releases a new minor version, with `fix:` or `perf:` a patch version, and with `feat!:` (or `BREAKING CHANGE:`) a major one; `docs:`, `test:`, `refactor:`, `build:`, `ci:`, `chore:` and `style:` release nothing. The workflow sets the version in `src/version.py`, writes `docs/CHANGELOG.md`, tags `vX.Y.Z`, makes the GitHub Release and attaches the Windows installer (built and tested at that tag), the model weights and the annotated internet photos. A pull request into `main` shows the version its merge would release and builds the installer at it. The model weights come from the GitHub Release named in `packaging/models_release.txt`; new models are published there first.

## Project structure

```
src/
├── gui/                 PyQt5 application and correction tool
├── keypoints_detector/
│   ├── yolo/            YOLO26-pose training, evaluation, ONNX export
│   ├── hrnet/           HRNet (MMPose) configs, training, top-down inference, ONNX export
│   ├── dinov2/          DINOv2 ViT backbone and DPT neck for MMPose (configs in hrnet/configs)
│   ├── open_dataset/    internet photos: download, pre-annotation, COCO, release package
│   ├── splits/          the shared train / val / test split
│   ├── metrics.py       evaluation shared by all models
│   ├── morphometry.py   length, width and biomass from the keypoints (app and evaluation)
│   ├── evaluate_sets.py   accuracy of the approaches on several photo sets
│   ├── compare_models.py  accuracy per group of tardigrades on one split
│   ├── benchmark.py     speed and memory of the approaches (GPU, CPU, ONNX)
│   └── EDA.ipynb        exploratory data analysis
├── synthetic/           synthetic training scenes and scale bars
├── scale_detector/      scale-bar detection and OCR
├── report/              PDF report generation
├── selftest.py          self-test of an installed copy (tarmass-cli selftest)
└── estimate_biomass.py  geometry and biomass calculation
tests/                   unit tests (pytest)
packaging/               PyInstaller spec and the Windows installer (Inno Setup)
.github/workflows/       releases and the installer build (GitHub Actions)
docs/                    user manual (mkdocs), training, changelog
```

## License
TarMass is licensed under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0), because it uses Ultralytics YOLO, which is AGPL-3.0 (or an Ultralytics Enterprise license); according to Ultralytics, models trained with it are AGPL-3.0 as well. A distributed copy of the app (executable, Docker image), or a service built on it, must come with its complete source code under the same license.

The dataset (`dataset_270`: the photos and their annotations) is licensed separately under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0): it may be used, shared and adapted for any purpose, also commercially, with credit to the authors of the photos, **Jakub Buda** and **Krzysztof Zawierucha**, and a link to the license. See [docs/training.md](docs/training.md#dataset).

The annotated internet photos (`annotate_heter`, `annotate_eutar`) keep the licences of their authors on iNaturalist: CC BY 4.0 (215 photos), CC BY-SA 4.0 (27) and CC0 1.0 (25). The author, licence and source of every photo are in `ATTRIBUTION.md` and `attribution.csv` of the dataset in the release and in its `annotations.json`; the annotations are licensed under CC BY 4.0.

The DINOv2 weights the DINOv2 model started from are by Meta AI ([facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)), licensed under the Apache License 2.0; the HRNet AP-10K weights are by OpenMMLab (Apache-2.0).

## References

[1] Ultralytics YOLO26: https://github.com/ultralytics/ultralytics

[2] He, K., Gkioxari, G., Dollár, P., & Girshick, R. (2017). Mask R-CNN. *ICCV*, pp. 2961–2969.

[3] Suzuki, S. (1985). Topological structural analysis of digitized binary images by border following. *Computer Vision, Graphics, and Image Processing*, 30(1), 32–46.

[4] Hallas, T. E., & Yeates, G. W. (1972). Tardigrada of the soil and litter of a Danish beech forest. *Pedobiologia*.

[5] Jennings, P. G. (1976). The Tardigrada of Signy Island, South Orkney Islands, with a note on the Rotifera. *British Antarctic Survey Bulletin*, 44, 1–25.

[6] Sun, K., Xiao, B., Liu, D., & Wang, J. (2019). Deep high-resolution representation learning for human pose estimation. *CVPR*, pp. 5693–5703.

[7] MMPose Contributors (2020). OpenMMLab pose estimation toolbox and benchmark. https://github.com/open-mmlab/mmpose

[8] Yu, H., Xu, Y., Zhang, J., Zhao, W., Guan, Z., & Tao, D. (2021). AP-10K: A benchmark for animal pose estimation in the wild. *NeurIPS Datasets and Benchmarks*.

[9] Oquab, M., Darcet, T., Moutakanni, T., et al. (2024). DINOv2: Learning robust visual features without supervision. *Transactions on Machine Learning Research*.

[10] Darcet, T., Oquab, M., Mairal, J., & Bojanowski, P. (2024). Vision transformers need registers. *ICLR*.

[11] Ranftl, R., Bochkovskiy, A., & Koltun, V. (2021). Vision transformers for dense prediction. *ICCV*, pp. 12179–12188.
