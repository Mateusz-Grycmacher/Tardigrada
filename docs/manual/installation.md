# Installation

## System requirements

- Windows: the installer. Linux and others: Docker, or Python 3.10–3.12 with the packages from `requirements.txt`
  (the Docker image is based on Ubuntu 24.04 with Python 3.12).
- An NVIDIA GPU with a driver from version 530 (CUDA 12.1) is recommended; the GPU in Docker also needs the NVIDIA
  Container Toolkit. Without a GPU TarMass runs on the CPU; the models run with ONNX Runtime if their ONNX exports are
  next to the weights, which is faster than PyTorch on the CPU.
- 8 GB of RAM or more.

## Windows installer

The installer, the model weights and the dataset are published in the
[releases of the repository](https://github.com/Mateusz-Grycmacher/Tardigrada/releases). The installer includes the
model weights and installs TarMass for the current user, without administrator rights. The log of the installed program
is `%LOCALAPPDATA%\TarMass\logging.log`.

## Docker

```bash
git clone https://github.com/Mateusz-Grycmacher/Tardigrada.git
cd Tardigrada
docker compose build cpu        # gpu instead of cpu with an NVIDIA GPU
docker compose run --rm cpu     # starts the application
```

With photos outside the repository (the folder is `/data` in the application):

```bash
TARMASS_DATA=~/photos docker compose run --rm cpu
```

## Python environment

```bash
pip install -r requirements.txt
cd src
python run_gui_app.py
```

To build the Windows installer yourself run `packaging\windows\build.ps1` (PowerShell, with uv and Inno Setup 6) in the
repository root, with the model weights below in place. The installed app contains only the ONNX exports of the models
and runs them on the CPU; `tarmass-cli selftest` in its folder checks that all its parts work.

## Model weights

The weights of the detection models are not part of the repository. The Windows installer includes them; for the other
ways of running, unzip `tarmass_weights.zip` from the releases in the repository folder. The application looks for them
at (in `src/keypoints_detector/`):

| model | weights |
|---|---|
| YOLO26m pose (also the detector of YOLO26 + HRNet and YOLO26 + DINOv2) | `yolo/runs/pose/train/weights/best.pt` |
| HRNet | `hrnet/checkpoints/hrnet_best.pth` with `hrnet_best.py` |
| DINOv2 | `dinov2/checkpoints/dinov2_best.pth` with `dinov2_best.py` |

The ONNX exports (`.onnx` files with the same names) are used when there is no GPU. The models were trained on the
train split of *dataset_270* (190 photos; 48 for validation, 32 left out for the test), the train split of the annotated
internet photos and synthetic scenes, as described in
[docs/training.md](https://github.com/Mateusz-Grycmacher/Tardigrada/blob/main/docs/training.md).
