<p align="center"><img src="images/tarmass_logo.png" width="90"></p>

<h1 align="center">TarMass</h1>
<p align="center"><b>Fast and accurate tardigrade biomass estimation from microscope images</b></p>

<p align="center">
<img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white">
<img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white">
<img src="https://img.shields.io/badge/YOLO26--pose-Ultralytics-111F68">
<img src="https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white">
<img src="https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white">
<img src="https://img.shields.io/badge/version-1.0.0-blue">
<img src="https://img.shields.io/github/license/Mateusz-Grycmacher/Tardigrada">
</p>

TarMass is a desktop application that **detects, classifies and measures tardigrades** in stereomicroscope images and **estimates their biomass**. It replaces manual measurement of each specimen, lets the user correct any detection, and exports a PDF report with statistics.

It was developed in cooperation with **Adam Mickiewicz University in Poznań** and is used in glacial field research in Europe.

TarMass was presented as a poster at the [15th International Symposium on Tardigrada](https://tardigrada.uj.edu.pl/documents/149510060/0/Symposium+Book/d65a7235-deb1-47f4-b479-7fc69a532cb9) (Kraków, August 2022): *TarMass – a fast, accurate and easy to use tool for tardigrade biomass calculation* (Buda, Grycmacher & Zawierucha).

<p align="center">
<img src="images/tarmass_usage.gif" width="600">
</p>

## How it works

```
image ──► scale detection ──► species detection + anatomical keypoints ──► spline body fit ──► biomass ──► PDF report
          (contours + OCR)     (YOLO26-pose / Keypoint R-CNN / YOLO + HRNet)                (length & width)    (Hallas & Yeates)
```

1. **Scale detection:** finds the scale bar with `cv2.findContours` [3] and a custom contour selector, and reads its value with OCR (EasyOCR), so measurements are in µm.
2. **Detection and keypoints:** a fine-tuned **YOLO26-pose** [1], **Keypoint R-CNN** [2] or **YOLO26 + HRNet** (top-down, MMPose) model detects each tardigrade, classifies it into one of 3 classes (black and translucent *Eutardigrada*, and *Heterotardigrada* of the genus *Echiniscus*), and localises **7 anatomical keypoints**. The models were trained on a custom-annotated dataset of 537 images.
3. **Body geometry:** a spline (quadratic, cubic or slinear) is fitted through the keypoints to measure body length and width, even for curved specimens.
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

- Automatic detection, species classification and keypoint estimation
- Automatic scale reading, so no manual calibration is needed
- Interactive correction and annotation tool (PyQt5)
- PDF reports with biomass statistics
- Runs in Docker, or as a standalone executable (cx_Freeze)

## ML engineering

- **Custom training pipeline** for Keypoint R-CNN: dataset class, data loader and a heavy augmentation pipeline
- **Hyperparameter search** with Ray Tune (`src/keypoints_detector/kpt_rcnn/hyperparam_search.py`)
- **Experiment tracking** with TensorBoard
- **Dataset** published as a [GitHub release](https://github.com/Mateusz-Grycmacher/Tardigrada/releases/tag/v1.0.0)
- Exploratory data analysis notebook (`kpt_rcnn/EDA.ipynb`)

See [docs/training.md](docs/training.md) for training instructions, and the [user manual](docs/user_manual.pdf) for the application.

## Getting started

### Model weights
The app expects the YOLO26-pose weights at `src/keypoints_detector/yolo/runs/pose/train/weights/best.pt`. They can be trained as described in [docs/training.md](docs/training.md).
Keypoint R-CNN weights are not published; see [docs/training.md](docs/training.md) to train the model.

### Docker
```bash
docker compose build
./run_docker.sh        # or ./run_docker.sh gpu
```

### Run the app
```bash
cd src/
./run_gui_app.py
```

### Build a standalone executable
```bash
cd src/
python3 setup.py build
```

## Project structure

```
src/
├── gui/                 PyQt5 application and correction tool
├── keypoints_detector/  Keypoint R-CNN, YOLO26-pose and HRNet training and inference
├── scale_detector/      scale-bar detection and OCR
├── report/              PDF report generation
└── estimate_biomass.py  geometry and biomass calculation
```

## License
TarMass is licensed under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0), because it uses Ultralytics YOLO, which is AGPL-3.0 (or an Ultralytics Enterprise license); according to Ultralytics, models trained with it are AGPL-3.0 as well. A distributed copy of the app (executable, Docker image), or a service built on it, must come with its complete source code under the same license. Versions up to v1.0.0 were released under the MIT license.

## References

[1] Ultralytics YOLO26: https://github.com/ultralytics/ultralytics

[2] He, K., Gkioxari, G., Dollár, P., & Girshick, R. (2017). Mask R-CNN. *ICCV*, pp. 2961–2969.

[3] Suzuki, S. (1985). Topological structural analysis of digitized binary images by border following. *Computer Vision, Graphics, and Image Processing*, 30(1), 32–46.

[4] Hallas, T. E., & Yeates, G. W. (1972). Tardigrada of the soil and litter of a Danish beech forest. *Pedobiologia*.

[5] Jennings, P. G. (1976). The Tardigrada of Signy Island, South Orkney Islands, with a note on the Rotifera. *British Antarctic Survey Bulletin*, 44, 1–25.
