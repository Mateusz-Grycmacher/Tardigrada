# Training

All commands are run inside the Docker container (`./run_docker.sh`), where the repository is mounted at `/tarmass` and `PYTHONPATH=/tarmass/src`. Outside Docker, set `PYTHONPATH` to the `src` directory.

Without Docker, use a Python 3.12 environment with the training requirements and run the commands from `src/keypoints_detector/...` instead of `/tarmass/src/keypoints_detector/...`:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-train.txt   # with uv: uv pip install --index-strategy unsafe-best-match -r requirements-train.txt
export PYTHONPATH=$PWD/src
```

## Dataset
The dataset (537 annotated images, COCO keypoints and YOLO labels, with the train/val split) is in the [v1.0.0 release](https://github.com/Mateusz-Grycmacher/Tardigrada/releases/tag/v1.0.0). From the repository root:

```bash
curl -L -o /tmp/dataset_537.zip https://github.com/Mateusz-Grycmacher/Tardigrada/releases/download/v1.0.0/dataset_537.zip
unzip /tmp/dataset_537.zip -d src/keypoints_detector/datasets
```

This gives `datasets/dataset_537/{images,labels,TardigradaNew_537.json}` and `datasets/autosplit_{train,val}.txt`.

Paths are set in `src/keypoints_detector/config.py`. `python src/check_annotation.py` (or `-i <annotation json>`) checks the annotations for a wrong number of keypoints or keypoints outside the bounding box.

## Keypoint R-CNN
Hyperparameters are in `src/keypoints_detector/config.py`.

```bash
cd /tarmass/src/keypoints_detector/kpt_rcnn
mkdir -p checkpoints
python train.py          # --resume -r_dir checkpoints/<checkpoint>.pth to continue
python test.py           # mAP and OKS of keypoints_detector_best.pth on the test split
```

- TensorBoard logs: `kpt_rcnn/runs/board_results`
- Loss plots: `kpt_rcnn/training_results/training_results.png`
- Checkpoints: `kpt_rcnn/checkpoints/` (`keypoints_detector_best.pth` has the lowest validation loss)

## YOLOv8-pose
YOLO labels are in `datasets/dataset_537/labels` (one `.txt` per image). `convert_labels()` in `yolo/train.py` recreates them from the COCO annotations. The train/val split is in `datasets/autosplit_train.txt` and `autosplit_val.txt`, created on the first run (472 / 65 images).

```bash
cd /tarmass/src/keypoints_detector/yolo
python train.py   # weights: yolo/runs/train/weights/best.pt
python test.py    # box and keypoint mAP on the val split
```

Training parameters are in `yolo/params.yaml`, the dataset definition in `yolo/tardi-pose.yaml`. The app loads `yolo/runs/pose/train/weights/best.pt`, so copy new weights there to use them.

## Hyperparameter search
Ray Tune search over training parameters (`--search_mode training`) or inference thresholds (`--search_mode inference`):

```bash
cd /tarmass/src/keypoints_detector/kpt_rcnn
python hyperparam_search.py --search_mode inference
```

The search space is defined in `hyperparam_search.py`. Training dependencies are in `requirements-train.txt`.
