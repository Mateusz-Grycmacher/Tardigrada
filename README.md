<p align="center"><img src="images/tarmass_logo.png" width="90"></p>

<h1 align="center">TarMass</h1>
<p align="center"><b>Fast and accurate tardigrade biomass estimation from microscope images</b></p>

<p align="center">
<img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white">
<img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white">
<img src="https://img.shields.io/badge/YOLO26--pose-Ultralytics-111F68">
<img src="https://img.shields.io/badge/HRNet-MMPose-0b7285">
<img src="https://img.shields.io/badge/ONNX_Runtime-005CED?logo=onnx&logoColor=white">
<img src="https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white">
<img src="https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white">
<img src="https://img.shields.io/badge/version-1.0.0-blue">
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
          (bar + OCR)          (Keypoint R-CNN / YOLO26-pose / YOLO26 + HRNet)              (length & width)    (Hallas & Yeates)
```

1. **Scale detection:** finds the scale bar and reads its value with OCR (EasyOCR), so measurements are in µm. By default a classifier trained on synthetic scale bars chooses the bar; the older method (`cv2.findContours` [3] and a custom contour selector) can be selected in the app.
2. **Detection and keypoints:** a deep learning model detects each tardigrade, classifies it as *Eutardigrada* or *Heterotardigrada* (the released weights: 3 classes, black and translucent *Eutardigrada*, and *Echiniscus*; new models learn the 2 classes, which set the biomass equation), and localises **7 anatomical keypoints**: 5 along the body axis and the 2 ends of the width behind the third pair of legs. Three approaches can be chosen in the app:

   | approach | how it works | initial weights |
   |---|---|---|
   | **Keypoint R-CNN** [2] | two-stage detector with a keypoint head; the photo is also processed in overlapping tiles, so small tardigrades are not lost | COCO keypoints (torchvision) |
   | **YOLO26m-pose** [1] | one-stage detector and keypoints at 1280 px, the fastest | COCO-pose (Ultralytics) |
   | **YOLO26 + HRNet** [6] | top-down: YOLO26 finds the tardigrades, HRNet-W32 (MMPose [7]) places the keypoints in a 256×256 crop of each one, so also a small tardigrade is seen at the full input size; aimed at the highest keypoint accuracy | AP-10K animal keypoints [8] |

   The models are fine-tuned on a custom-annotated dataset of 270 stereomicroscope photos (5257 tardigrades), with the same train / validation / test split for all of them.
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
- Runs in Docker, or as a standalone executable (cx_Freeze, with a Windows installer); without a GPU the models run with ONNX Runtime

## ML engineering

- **Three keypoint approaches** trained on one shared split: Keypoint R-CNN (custom training pipeline: dataset class, data loader, augmentation, anchors matched to the object sizes, oversampling of the rare class), YOLO26m-pose, and a top-down YOLO26 + HRNet pipeline (MMPose; UDP heatmaps with DARK decoding, rotation ±180°, higher loss weight of the width points)
- **Evaluation that follows the biomass**: detection without classes, classification, keypoint error, where the width is measured along the body, and the relative error of length, width and biomass computed exactly as in the app; all of it overall, per object size and per crowding (isolated / touching / overlapping tardigrades) (`src/keypoints_detector/metrics.py`)
- **Comparison and benchmark** of the three approaches: accuracy (`compare_models.py`) and speed / memory on the GPU and the CPU (`benchmark.py`)
- **CPU inference with ONNX Runtime**: ONNX exports of all models; the top-down crops and heatmap decoding are reimplemented in NumPy, so the app runs HRNet without MMPose
- **Hyperparameter search** with Ray Tune (`src/keypoints_detector/kpt_rcnn/hyperparam_search.py`)
- **Experiment tracking** with TensorBoard
- **Dataset** published as a [GitHub release](https://github.com/Mateusz-Grycmacher/Tardigrada/releases/tag/v1.0.0) under CC BY 4.0 (photos by Jakub Buda and Krzysztof Zawierucha)
- Exploratory data analysis notebook (`kpt_rcnn/EDA.ipynb`)

## Results

Test split: 32 photos, 630 tardigrades, never used for training or model selection. Errors are relative to the manual measurement of each tardigrade; the time is per photo on an RTX 3060 Laptop GPU and on 4 threads of a Ryzen 7 5800H CPU (ONNX Runtime).

| | Keypoint R-CNN | YOLO26-pose | **YOLO26 + HRNet** |
|---|---|---|---|
| detection recall / precision | 0.917 / 0.935 | 0.962 / 0.914 | 0.962 / 0.914 |
| class accuracy | 0.998 | 0.998 | 0.998 |
| length error, median | 2.2 % | 2.5 % | **1.3 %** |
| width error, median | 6.7 % | 9.1 % | **5.0 %** |
| biomass error, median | 13.6 % | 17.5 % | **10.6 %** |
| biomass error, median, small tardigrades | 25.4 % | 28.0 % | **15.3 %** |
| biomass bias | +22.3 % | −1.5 % | +1.7 % |
| time, GPU / CPU | 2.0 s / 31.6 s | **0.05 s / 0.7 s** | 0.24 s / 2.3 s |

YOLO26 + HRNet gives the most accurate keypoints and biomass, and YOLO26-pose is the fastest. All metrics, per object size and per crowding, are in [docs/training.md](docs/training.md#comparison-and-benchmark).

See [docs/training.md](docs/training.md) for how to train a new [keypoint model](docs/training.md#a-new-keypoint-model-on-your-own-photos) or [scale bar classifier](docs/training.md#scale-bar-classifier), and the [user manual](docs/manual/index.md) for the application (built with `mkdocs build`, see `mkdocs.yml`; Help > User manual or F1 in the application).

## Getting started

### Model weights
The weights are not kept in the repository. `tarmass_weights.zip` in the [releases](https://github.com/Mateusz-Grycmacher/Tardigrada/releases) has all of them: unzip it in the repository root. The Windows installer already includes them. The models were trained on `dataset_270` (190 photos for training, 48 for validation, 32 left out for the test; `src/keypoints_detector/splits`), starting from the initial weights in the table above; [docs/training.md](docs/training.md) describes how to train them. The app looks for them at (`config.py`):

| model | weights | ONNX export (used without a GPU) |
|---|---|---|
| Keypoint R-CNN | `src/keypoints_detector/kpt_rcnn/checkpoints/keypoints_detector_best.pth` | `keypoints_detector_best.onnx` next to it |
| YOLO26m-pose (also the detector of YOLO26 + HRNet) | `src/keypoints_detector/yolo/runs/pose/train/weights/best.pt` | `best.onnx` next to it |
| HRNet-W32 | `src/keypoints_detector/hrnet/checkpoints/hrnet_best.pth` with its config `hrnet_best.py` | `hrnet_best.onnx` next to it |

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

### Build a standalone executable
```bash
cd src/
python3 setup.py build   # build/exe.<platform>/TarMass, with the models in models/ next to it
```
The trained models and the OCR models (`~/.EasyOCR/model`, downloaded when the app first reads a scale) have to be on the computer before the build. On Windows, [Inno Setup 6](https://jrsoftware.org/isinfo.php) then makes an installer of it (for the current user, without administrator rights):
```bash
iscc installer.iss       # build\TarMass-1.0.0-setup.exe
```

## Project structure

```
src/
├── gui/                 PyQt5 application and correction tool
├── keypoints_detector/
│   ├── kpt_rcnn/        Keypoint R-CNN training, evaluation, ONNX export
│   ├── yolo/            YOLO26-pose training, evaluation, ONNX export
│   ├── hrnet/           HRNet (MMPose) configs, training, top-down inference, ONNX export
│   ├── splits/          the shared train / val / test split
│   ├── metrics.py       evaluation shared by all models
│   ├── morphometry.py   length, width and biomass from the keypoints (app and evaluation)
│   ├── compare_models.py  accuracy of the three approaches (one table per group of tardigrades)
│   └── benchmark.py     speed and memory of the three approaches (GPU, CPU, ONNX)
├── scale_detector/      scale-bar detection and OCR
├── report/              PDF report generation
└── estimate_biomass.py  geometry and biomass calculation
```

## License
TarMass is licensed under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0), because it uses Ultralytics YOLO, which is AGPL-3.0 (or an Ultralytics Enterprise license); according to Ultralytics, models trained with it are AGPL-3.0 as well. A distributed copy of the app (executable, Docker image), or a service built on it, must come with its complete source code under the same license.

The dataset (`dataset_270`: the photos and their annotations) is licensed separately under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0): it may be used, shared and adapted for any purpose, also commercially, with credit to the authors of the photos, **Jakub Buda** and **Krzysztof Zawierucha**, and a link to the license. See [docs/training.md](docs/training.md#dataset).

## References

[1] Ultralytics YOLO26: https://github.com/ultralytics/ultralytics

[2] He, K., Gkioxari, G., Dollár, P., & Girshick, R. (2017). Mask R-CNN. *ICCV*, pp. 2961–2969.

[3] Suzuki, S. (1985). Topological structural analysis of digitized binary images by border following. *Computer Vision, Graphics, and Image Processing*, 30(1), 32–46.

[4] Hallas, T. E., & Yeates, G. W. (1972). Tardigrada of the soil and litter of a Danish beech forest. *Pedobiologia*.

[5] Jennings, P. G. (1976). The Tardigrada of Signy Island, South Orkney Islands, with a note on the Rotifera. *British Antarctic Survey Bulletin*, 44, 1–25.

[6] Sun, K., Xiao, B., Liu, D., & Wang, J. (2019). Deep high-resolution representation learning for human pose estimation. *CVPR*, pp. 5693–5703.

[7] MMPose Contributors (2020). OpenMMLab pose estimation toolbox and benchmark. https://github.com/open-mmlab/mmpose

[8] Yu, H., Xu, Y., Zhang, J., Zhao, W., Guan, Z., & Tao, D. (2021). AP-10K: A benchmark for animal pose estimation in the wild. *NeurIPS Datasets and Benchmarks*.
