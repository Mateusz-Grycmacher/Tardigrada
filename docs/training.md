# Training

The commands below use the paths of the Docker container (`./run_docker.sh`), where the repository is mounted at `/tarmass` and `PYTHONPATH=/tarmass/src`. The Docker image has the app requirements (`requirements.txt`: the app and the tests); training, HRNet and the ONNX export need the training requirements, in a Python 3.12 environment (or installed in the container). Outside Docker, run the commands from `src/keypoints_detector/...` instead of `/tarmass/src/keypoints_detector/...`:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-train.txt   # with uv: uv pip install --index-strategy unsafe-best-match -r requirements-train.txt
export PYTHONPATH=$PWD/src
```

HRNet needs MMPose in the same environment; `mmcv` has no wheels for torch 2.5 and is built from source, see the comment in `requirements-train.txt`. Training times below are for an RTX 3060 Laptop GPU (6 GB) in the performance power mode; in a power saver mode the GPU runs several times slower.

## Dataset
The dataset (270 annotated photos taken for this project, COCO keypoints and YOLO labels) is in the [v1.0.0 release](https://github.com/Mateusz-Grycmacher/Tardigrada/releases/tag/v1.0.0). From the repository root:

```bash
curl -L -o /tmp/dataset_270.zip https://github.com/Mateusz-Grycmacher/Tardigrada/releases/download/v1.0.0/dataset_270.zip
unzip /tmp/dataset_270.zip -d src/keypoints_detector/datasets
```

This gives `datasets/dataset_270/{images,labels,Tardigrada_270.json}`.

All models use the same split, stored in `src/keypoints_detector/splits/{train,val,test}.txt` (190 / 48 / 32 images). It was made with `python src/keypoints_detector/split_dataset.py`: photos of one series stay in one split, and val and test contain all three classes.

Paths are set in `src/keypoints_detector/config.py`. `python src/check_annotation.py` (or `-i <annotation json>`) checks the annotations for a wrong number of keypoints or keypoints outside the bounding box.

## Keypoint R-CNN
The model starts from the torchvision COCO person keypoints weights (frozen BatchNorm, new box and keypoint predictors). Hyperparameters are in `src/keypoints_detector/config.py`:

- images resized to `MIN_SIZE = 1024` (shorter side), anchors 16–256 px on P2–P6 with aspect ratios 0.33–3 (the objects are 23–121 px after resizing for 90 % of them); the RPN classification and regression layers are new because of the 5 anchors per location;
- `BATCH_SIZE = 1` (the most that fits a 6 GB GPU), learning rate `LR_PER_IMAGE * BATCH_SIZE` (torchvision: 0.02 per 16 images), warm-up, steps at `MILESTONES`, 50 epochs;
- the photos with the rare class (heter_ech) are drawn about 2× (`REPEAT_THRESH`, the same for YOLO);
- in the app the photo is also processed in overlapping tiles, so small tardigrades are not lost.

The best checkpoint has the highest keypoint AP on val. Training takes about 2.5–4 h.

```bash
cd /tarmass/src/keypoints_detector/kpt_rcnn
mkdir -p checkpoints
python train.py          # --resume -r_dir checkpoints/<checkpoint>.pth to continue
python test.py           # box mAP and keypoint AP of keypoints_detector_best.pth on the test split
```

- TensorBoard logs: `kpt_rcnn/runs/board_results`
- Loss plots: `kpt_rcnn/training_results/training_results.png`
- Checkpoints: `kpt_rcnn/checkpoints/` (`keypoints_detector_best.pth` has the highest keypoint AP on val)

## YOLO26-pose
YOLO26m-pose (Ultralytics 8.4), fine-tuned from the COCO-pose weights at imgsz 1280 with batch 2 (the largest that fits a 6 GB GPU). It is the YOLO model of the app and the detector of the boxes for YOLO + HRNet. YOLO labels are in `datasets/dataset_270/labels` (one `.txt` per image). `convert_labels()` in `yolo/train.py` recreates them from the COCO annotations.

```bash
cd /tarmass/src/keypoints_detector/yolo
python train.py   # yolo26m-pose (-m yolo26{n,s,m,l,x}-pose); weights: yolo/runs/train/weights/best.pt
python test.py    # box and keypoint mAP on the val split (--split test for the test split)
```

Training parameters are in `yolo/params.yaml` (only the settings that differ from the Ultralytics defaults), the dataset definition in `yolo/tardi-pose.yaml` (`flip_idx` swaps the width points in both flips). The app loads `yolo/runs/pose/train/weights/best.pt`, so copy new weights there to use them. 150 epochs take about 1.5 h (val after training: box mAP50 0.974, mAP50-95 0.635; pose mAP50 0.786, mAP50-95 0.712).

## YOLO + HRNet
Two stages: a YOLO model finds the tardigrades (boxes and classes), a top-down keypoint model (HRNet, MMPose) places the keypoints in a crop of each box, so also a small tardigrade is seen at the full input size of the keypoint model (256×256). The length, width and biomass are computed as for the other models.

```bash
cd /tarmass/src/keypoints_detector
python yolo/train.py                                        # the detector: the YOLO26m-pose model of the app
python hrnet/train.py -c td-hm_hrnet-w32_tardigrade-256x256  # (W48: td-hm_hrnet-w48_...); hrnet/work_dirs/<config>
python hrnet/test.py --split val --boxes gt                  # keypoints on the true boxes
python hrnet/export_onnx.py -m <work_dir>/hrnet_best.pth     # hrnet_best.onnx next to it
python hrnet/test.py --split test --boxes roi -m <work_dir>/hrnet_best.onnx
```

- The app uses its YOLO26m-pose model as the detector (`ROI_MODEL_PATH`) and loads the keypoint model from `hrnet/checkpoints/hrnet_best.pth` (with its config `hrnet_best.py`) or `hrnet_best.onnx` (`HRNET_MODEL_PATH` in `config.py`); copy them there. Without a GPU or without MMPose the ONNX export is used. In the app the boxes of all photos are found first, then the detector leaves the GPU memory for the keypoint model.
- Configs (`hrnet/configs`): HRNet-W32 or W48 initialised with the AP-10K animal keypoint weights (MMPose has no insect weights for HRNet), UDP heatmaps with DARK decoding, flip test, rotation ±180° (any orientation under the microscope), box shift and scale (robustness to the detector boxes), the width points with weight 2 in the loss (the biomass grows with the square of the width). The keypoints and their flip pairs are in `hrnet/tardigrade.py`, the annotations are made by `hrnet/prepare_data.py` from the shared split.
- `hrnet/topdown.py` crops the boxes and decodes the heatmaps without MMPose; it gives the same keypoints as MMPose, except that the axis keypoint pairs (1–5, 2–4) are separated when both chose the same end of the body (a model unsure which end is the head puts a peak at both ends).
- HRNet-W32: 210 epochs take about 4 h; the keypoint AP on val (MMPose, true boxes) reached 0.642 at epoch 130 and stayed there, so fewer epochs would do.

## Evaluation metrics
`kpt_rcnn/test.py`, `yolo/test.py` and `hrnet/test.py` (`--split test`, `-m` for an `.onnx` export) report, besides the box and keypoint AP, the same metrics for both models (`src/keypoints_detector/metrics.py`), at the score threshold of the app (`BOX_SCORE_THRESH`, `YOLO_CONF_THRESH`):

- detection without classes: AP@[.5:.95] and AP50 (COCO, up to 300 detections per photo), precision, recall and F1;
- classification of the detected objects: confusion matrix, accuracy, precision / recall / F1 per class;
- keypoints: error in px and relative to the box diagonal, PCK@0.05 and PCK@0.1, error of each keypoint;
- body length, width and biomass computed from the keypoints: mean and median relative error, bias (with the true class);
- number of objects per photo: MAE and bias, also per class;
- the width points: error along the body axis (is the width measured at the same place, behind the third pair of legs) and across it;
- the order of the axis keypoints: the share of axes read from the other end (head and end swapped; harmless, the length is the same) and of mixed axes (some keypoints of each direction), and the keypoint error whatever end is the head;
- all of the above per object size (sqrt of the box area: below 75 px, 75–150 px, above 150 px) and per crowding (isolated, touching, overlapping another tardigrade), to check that small and crowded tardigrades are measured equally well.

Length, width and biomass are computed by `morphometry.py`, the same code as in the app. If the axis keypoints turn back sharply (two segments at more than ~120°, which a body does not do: a mixed axis), they are put in the order of the shortest path before the spline is fitted; only 2 of the 5257 annotated axes turn back like that, so the measurements of the annotations, also of curled tardigrades, do not change.

## Comparison and benchmark
```bash
cd /tarmass/src/keypoints_detector
python compare_models.py --split val                    # while choosing the models; --split test once, at the end
python benchmark.py -n 10                               # GPU, CPU (PyTorch) and CPU (ONNX), all three approaches
python benchmark.py --threads 4 -b cpu-onnx             # a slower computer
```

- `compare_models.py` evaluates Keypoint R-CNN (with tiling), YOLO26-pose, YOLO26 + HRNet and HRNet on the true boxes with `metrics.py`, on the predictions of the app, and prints one table per group of tardigrades (all, sizes, crowding); `-o` saves it as Markdown and all metrics as CSV.
Validation split (48 photos, 630 tardigrades, 30 Nov 2026; Keypoint R-CNN not trained yet), the app thresholds:

| | YOLO26-pose | YOLO26 + HRNet | HRNet, true boxes |
|---|---|---|---|
| detection recall / precision | 0.965 / 0.946 | 0.965 / 0.946 | – |
| class accuracy | 0.998 | 0.998 | – |
| PCK@0.1 | 0.800 | 0.873 | 0.865 |
| length error, median | 2.7 % | 1.2 % | 1.3 % |
| width error, median | 7.8 % | 5.0 % | 4.8 % |
| biomass error, median / mean | 16.2 % / 24.3 % | 10.4 % / 16.6 % | 10.2 % / 16.4 % |
| biomass error, median, small / overlapping | 23.7 % / 21.2 % | 12.8 % / 10.6 % | 13.6 % / 11.9 % |
| axis reversed / mixed | 16.4 % / 0.7 % | 9.9 % / 1.3 % | 10.0 % / 2.9 % |
| time per photo (GPU) | 0.05 s | 0.20 s | – |

- `benchmark.py` measures each approach as the app runs it: model loading, time per photo (YOLO26 + HRNet also per stage), peak GPU memory and the memory of the process; each combination runs in its own process. `--rcnn / --yolo / --hrnet` benchmark weights from other paths than `config.py`.

## CPU inference with ONNX Runtime
Without a GPU the app runs the ONNX export of the model, if it exists next to the weights (`keypoints_detector_best.onnx`, `best.onnx`), with ONNX Runtime on the physical cores (`USE_ONNX` in `config.py`). The export gives the same detections as PyTorch.

```bash
cd /tarmass/src/keypoints_detector
python yolo/export_onnx.py                           # best.onnx next to best.pt
python hrnet/export_onnx.py                          # hrnet_best.onnx next to hrnet_best.pth
python kpt_rcnn/export_onnx.py                       # keypoints_detector_best.onnx
python kpt_rcnn/export_onnx.py -t 0.05 -s _eval     # export for the AP in the benchmark
python yolo/benchmark_onnx.py                        # PyTorch vs ONNX on the CPU: size, time, mAP
python kpt_rcnn/benchmark_onnx.py --threads 4        # the same for Keypoint R-CNN (--no_tiling, -n <images>)
```

- The YOLO export uses the image size the weights were trained with and a dynamic input, so a 4:3 photo is letterboxed with minimal padding (1280×960 at 1280) as with the `.pt` weights.
- The Keypoint R-CNN score and NMS thresholds are fixed in the graph (saved in its metadata). The keypoint head runs on every box above the score threshold, so the app export uses `BOX_SCORE_THRESH`; a lower threshold makes it several times slower.
- The exports are FP32: FP16 halves the file size, but on the CPU it was slower and changed the Keypoint R-CNN keypoints by a few pixels.
- On a Ryzen 7 5800H, ONNX Runtime was about 10 % (YOLOv8m-pose) to 30 % (one Keypoint R-CNN pass) faster than PyTorch. On a slow CPU the model size matters much more: with 4 threads a 4:3 photo took about 760 ms with YOLOv8m-pose at 1280, 320 ms with YOLOv8s-pose and 120 ms with YOLOv8n-pose (YOLO26 has n/s/m/l/x sizes as well), while Keypoint R-CNN with tiling runs about 13 passes of ResNet-50 per photo.

## Tests
```bash
python -m pytest tests          # from the repository root, in the training environment
```

The unit tests use synthetic tardigrades with known geometry (`tests/synthetic.py`): the evaluation metrics, the top-down crops and heatmap decoding of HRNet, the length / width / biomass calculation (including the axis order fix), the scale text parsing, the split and the oversampling of the rare class, the Keypoint R-CNN utilities and model, the ONNX sessions and the YOLO dataset lists. Tests that need something more are skipped without it: the dataset (split, YOLO lists), EasyOCR (the whole scale reading on 3 photos) and PyQt5 with QtWebEngine (the application window, offscreen).

## Hyperparameter search
Ray Tune search over training parameters (`--search_mode training`) or inference thresholds (`--search_mode inference`):

```bash
cd /tarmass/src/keypoints_detector/kpt_rcnn
python hyperparam_search.py --search_mode inference
```

The search space is defined in `hyperparam_search.py`. Training dependencies are in `requirements-train.txt`.
