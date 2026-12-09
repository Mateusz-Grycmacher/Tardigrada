# Training

The commands below use the paths of the Docker container (`docker compose run --rm cpu bash`, or `gpu`), where the repository is mounted at `/tarmass` and `PYTHONPATH=/tarmass/src`. The Docker image has the app requirements (`requirements.txt`: the app and the tests); training, HRNet and the ONNX export need the training requirements, in a Python 3.12 environment (or installed in the container). Outside Docker, run the commands from `src/keypoints_detector/...` instead of `/tarmass/src/keypoints_detector/...`:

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

The photos were taken by **Jakub Buda** and **Krzysztof Zawierucha**. The dataset (photos and annotations) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): it may be used, shared and adapted for any purpose, also commercially, with credit to the authors and a link to the license, e.g.:

> Tardigrade stereomicroscope photos by Jakub Buda and Krzysztof Zawierucha, annotations from the TarMass project (https://github.com/Mateusz-Grycmacher/Tardigrada), CC BY 4.0.

All models use the same split, stored in `src/keypoints_detector/splits/{train,val,test}.txt` (190 / 48 / 32 images). It was made with `python src/keypoints_detector/split_dataset.py`: photos of one series stay in one split, and val and test contain all three classes.

Paths are set in `src/keypoints_detector/config.py`. `python src/check_annotation.py` (or `-i <annotation json>`) checks the annotations for a wrong number of keypoints or keypoints outside the bounding box.

## A new keypoint model on your own photos
The models of the app are trained on `dataset_270` with the commands of the sections below. To use other photos:

1. Annotate them in the COCO keypoints format, with the category ids of `ANNOTATION_CLASSES` in `config.py` (1 `eutar_bla`, 2 `heter_ech`, 3 `eutar_tra`, 4 `heter_aquatic`, 5 `heter_other`, 6 `eutar`, 7 `heter`) and 7 keypoints: 5 along the body axis (one end to the other), then the right and the left width point, behind the third pair of legs. Put them in a folder as `datasets/dataset_270`: `images/` and one `.json` file.
   The models learn only 2 classes, *Eutardigrada* (`eutar`) and *Heterotardigrada* (`heter`): the suffix of the annotation class is cut when the training data is prepared (`config.training_class`), so the finer classes can be annotated, but do not change the training. The photos with `heter_aquatic` or `heter_other` (`EXCLUDED_FROM_TRAINING`) are left out of train, and the evaluation (`metrics.py`) counts them by the prefix. The released weights were trained before on 3 classes (`eutar_bla`, `heter_ech`, `eutar_tra`); the app still loads them and keeps their classes.
2. Set `ANNOTATION_FILE_PATH` and `IMAGES_PATH` in `src/keypoints_detector/config.py`, and check the annotations with `python src/check_annotation.py`.
3. Make a new split (it overwrites `splits/{train,val,test}.txt`) and the YOLO labels, from the repository root:
   ```bash
   python src/keypoints_detector/split_dataset.py --force
   python -c "from keypoints_detector.yolo.train import convert_labels; convert_labels()"
   ```
4. Train YOLO26-pose (also the detector of YOLO + HRNet), then HRNet and / or Keypoint R-CNN, choose the model on val, and look at the test split once at the end (`compare_models.py`).
5. Export the weights to ONNX (*CPU inference with ONNX Runtime*) and copy the weights and the export to the paths of `config.py` (`YOLO_MODEL_PATH`, `HRNET_MODEL_PATH`, `RCNN_MODEL_PATH`), where the app looks for them.

## Keypoint R-CNN
The model starts from the torchvision COCO person keypoints weights (frozen BatchNorm, new box and keypoint predictors). Hyperparameters are in `src/keypoints_detector/config.py`:

- images resized to `MIN_SIZE = 1024` (shorter side), anchors 16–256 px on P2–P6 with aspect ratios 0.33–3 (the objects are 23–121 px after resizing for 90 % of them); the RPN classification and regression layers are new because of the 5 anchors per location;
- `BATCH_SIZE = 1` (the most that fits a 6 GB GPU), learning rate `LR_PER_IMAGE * BATCH_SIZE` (torchvision: 0.02 per 16 images), warm-up, steps at `MILESTONES`, 50 epochs;
- the photos with the rare class (heter) are drawn about 2× (`REPEAT_THRESH`, the same for YOLO);
- zoom augmentation (`keypoints_detector/zoom.py`, training only): with `KPT_RCNN_ZOOM_PROB` a window around a tardigrade and its neighbours is cut out and enlarged by the resizing, 1.5–4× (`ZOOM_RANGE`), as at a higher magnification of the microscope (it was a fixed 800 px crop, about 2.4×);
- in the app the photo is also processed in overlapping tiles, so small tardigrades are not lost.

The best checkpoint has the highest keypoint AP on val (epoch 47 of 50: keypoint AP 0.543, AP50 0.717, box mAP50 0.982). Training takes about 1.3 h (about 90 s per epoch).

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
YOLO26m-pose (Ultralytics 8.4), fine-tuned from the COCO-pose weights at imgsz 1280 with batch 2 (the largest that fits a 6 GB GPU). It is the YOLO model of the app and the detector of the boxes for YOLO + HRNet. YOLO labels are in `datasets/dataset_270/labels` (one `.txt` per image). `convert_labels()` in `yolo/train.py` recreates them from the COCO annotations. Besides the augmentation of Ultralytics (`yolo/params.yaml`), `ZoomPoseTrainer` enlarges a share of the train images (`YOLO_ZOOM_PROB`, also the images the mosaic adds) 1.5–4× around a tardigrade and its neighbours (`keypoints_detector/zoom.py`, `ZOOM_RANGE`); tardigrades cut by the edge keep their label if 80 % of the box is left, with the keypoints outside invisible. Val is not augmented. HRNet does not need it: each tardigrade is scaled to its 256×256 crop.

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
- `hrnet/topdown.py` crops the boxes and decodes the heatmaps without MMPose. Plain decoding (`structured=False`) gives the same keypoints as MMPose, except that the axis keypoint pairs (1–5, 2–4) are separated when both chose the same end of the body (a model unsure which end is the head puts a peak at both ends).
- The app uses **structured decoding** (`TopDownKeypointDetector(structured=True)`, the default; the *Skeleton prior* check box under the model choice turns it off): the peaks are looked for within the box, up to 3 per keypoint, and the skeleton with the highest sum of log heatmap values minus 0.5 × a geometry cost is chosen. The cost (`topdown.geometry_cost`, values fitted on the train split by `hrnet/keypoint_prior.py`) penalises the proportions of the body axis, sharp turns of it, width / length, width points away from point 4, both width points on one side of the axis and point 6 on the side opposite to the annotations; the width points are chosen from the peaks of both width heatmaps. A skeleton whose cost exceeds that of 99.9 % of the annotations gets `"suspect": true` in the json of the app. On the true boxes it changes little on val (biomass error median 10.2 → 10.4 %, mean 16.4 → 16.1 %, mixed axes 2.9 → 0.8 %), and helps on other microscopes: 135 annotated internet photos of Heterotardigrada (median 13.9 → 11.7 %, mixed axes 5.8 → 2.2 %) and the internet mosaics (median 21.6 → 20.1 %, mixed axes 10.8 → 3.7 %). It cannot tell the head from the tail: a reversed skeleton is as plausible (more axes are read from the other end, which does not change the length). The test split was not evaluated with it; the results of the README use plain decoding.
- **Stopping and resuming** (the DINOv2 model uses the same script): a checkpoint is saved after every epoch (the last one and the best are kept), so a long run can be split into sessions. `python hrnet/train.py <the same options> --stop` (from another terminal) ends the run after its current epoch, `python hrnet/train.py <the same options> --resume` goes on from the last epoch with the optimizer and the learning rate schedule (a `--load_from` is then ignored). Ctrl+C also works, but loses the epoch in progress. `-e` (fewer or more epochs) stretches the learning rate schedule to them; give the same `-e` when resuming.
- **Early stopping**: `--patience N` ends the run when the val keypoint AP has not improved (by at least 0.001) for N validations in a row, e.g. `--patience 3` = 15 epochs (HRNet and the DINOv2 model are validated every 5). With a step schedule (MultiStepLR) only the validations after the last fall of the learning rate count: the AP stalls at the constant rate and may rise again after the fall. The best checkpoint is kept either way; this only saves GPU time. The count is not saved in checkpoints, so it starts again after `--resume`.
- HRNet-W32: a cosine schedule over 100 epochs. The MMPose steps used before (210 epochs, learning rate ×0.1 at 170 and 200) peaked at the constant rate (val AP 0.642 at epoch 130 on dataset_270; 0.657 at epoch 30 with the internet photos and the synthetic scenes) and the falls came after the model had overfitted. The DINOv2 stage B2 runs 25 epochs: with 40 it peaked at epoch 15.

## Scale bar classifier
The app finds the scale bar of a photo with a gradient boosting model (scikit-learn) on the features of the bar candidates of `scale_detector/bar_detector.py`. It is trained on synthetic scales with exact labels. The synthetic set is not published; it is made from `dataset_270`.

### How the synthetic scales are made
`synthetic/scale_bars.py` draws a scale on a photo without one, so the ends of the bar are known exactly. Image `i` depends only on `--seed` and `i`, and gets the class `i % 5`, so the five classes are equally many:

| class | what is drawn | label for the classifier |
|---|---|---|
| `bar` | a bar drawn as by a microscope program, with its value | bar |
| `box_270` | a real scale box cut from a photo of dataset_270, rescaled 0.7–1.4× | bar |
| `reticle` | an eyepiece scale: thin blurred lines with 50 or 100 divisions at any angle, sometimes a crosshair and a circle | not a bar |
| `edge_ruler` | a ruler of a camera program in a dark strip along the bottom, "1 DIV : 0.01mm" | not a bar |
| `none` | nothing | not a bar |

1. **Scale boxes and empty backgrounds** (`synthetic/scale_assets.py`): the rule-based detector finds the white scale box in the photos of dataset_270. The box is cut out with the ends of its bar; its value comes from `scale_values_270.json`, read by eye. Boxes of one series look the same, so at most two of each look are used. The part of the photo above the box, or the whole photo if no bar is found, becomes a background.
2. **Background**: 60 % a random crop (70–100 %) of such a photo, resized to 1000–2560 px, 40 % procedural (`synthetic/background.py`: colour from white to almost black or tinted, uneven light, texture, debris, fibres, air bubbles). Photos from the internet are not used.
3. **Drawn bar** (`bar`): length 4–35 % of the photo width, at least 7–12× longer than thick; plain (55 %), with end caps (30 %) or with ticks (15 %); black, white, grey or coloured, with a colour that stands out of the background; on a filled, sometimes see-through box in 40 %. The value (5–2000 µm) is written above, below, beside or inside the bar in several fonts and forms ("200 µm", "200um", "0,5 mm", "100"), or left out; a box sometimes has another line of text. 84 % are horizontal, 8 % vertical, 8 % at an angle up to 60°; a horizontal bar is in a corner or at the bottom in 70 %. It is drawn at 3× and reduced, for the smooth edges of real ones.
4. **Camera**: half of the images are reduced to 50–100 %, all pass through JPEG (quality 60–95).

`annotations.json` has for each image the class, the two ends of the bar, the value and the style (colour, ends, box, angle, text). `--preview` saves contact sheets with the ends marked.

**From images to training rows** (`collect_candidates.py`): `bar_detector.candidates` finds everything in the image that could be a bar, and each candidate is a row of features (length, thickness, straightness, caps, ticks, contrast, evenness, edges, nearby text, colour mask). A candidate is a positive example if both its ends are within 4 px or 4 % of the length of the drawn ones (`bar`, `box_270`), and a negative one otherwise: edges of objects, fibres, reticles, rulers. The angle and the place in the image are left out on purpose, as the drawn bars are mostly level and in a corner, and the model would learn the generator instead of the bars. The app accepts a candidate with a probability of at least 0.8 (`CLASSIFIER_THRESHOLD`).

### Training
From the images to the model of the app:

```bash
cd /tarmass/src
python -m synthetic.scale_assets                              # datasets/scale_assets_270: the scale boxes and the backgrounds
python -m synthetic.scale_bars -n 24 --preview -o /tmp/scale_preview   # a contact sheet to check first
python -m synthetic.scale_bars -n 3000                        # datasets/synthetic_scale (about 700 MB)
python scale_detector/collect_candidates.py synthetic /tmp/candidates.csv
python scale_detector/train_classifier.py /tmp/candidates.csv # scale_detector/bar_classifier.json, used by the app
python scale_detector/eval_synthetic.py --classifier          # recall and false detections per style
```

- `train_classifier.py` prints the AUC on the images left out (whole images, a fifth of them), then trains on all of them and saves the trees as JSON, so the app needs only NumPy. It overwrites the model of the app: give another file as the second argument to keep it.
- `eval_synthetic.py` is on the images the final model was trained on, so it is not an independent test. For one, look at real photos: `python scale_detector/scan_images.py --classifier OUT_DIR PHOTO_DIR` saves a CSV and contact sheets of the found bars.
- The fonts of the drawn values are those of the system (Linux paths in `FONTS` of `scale_bars.py`), so the images differ a little between computers with the same `--seed`.
- The value next to the bar is read with EasyOCR, which is not trained here.

## Synthetic scenes
`synthetic/compose.py` makes training scenes from the tardigrades of the **train split**: cut out with SAM 2.1 (`synthetic/skins.py`, about 10 min), re-posed along a new body axis with their keypoints (`synthetic/repose.py`) and pasted on procedural backgrounds with debris, algae cells and filaments (55 %), on photos of other organisms of the same samples (30 %: rotifers, nematodes, ciliates, testate amoebae, desmids, cyanobacteria, euglenids, gastrotrichs, ostracods; openly licensed iNaturalist photos, `keypoints_detector/open_dataset/download_other.py`, look-alikes the models must not detect) or on real train photos (15 %), then seen through a simulated microscope (`synthetic/optics.py`). A quarter of the scenes is seen closer (one tardigrade and its neighbours enlarged 1.5–4×, a higher magnification). The classes are balanced towards *Echiniscus* (60 %, translucent 30 %, black 10 %). Tardigrades with a keypoint outside the frame get no label. It is not part of the app, the installer or the Docker image.

```bash
cd /tarmass/src
python -m synthetic.skins                                    # datasets/synthetic_skins (SAM weights: synthetic/weights/sam2.1_b.pt)
python -m synthetic.skins --classes 2 3 --min_size 60        # more of the rare classes
python -m keypoints_detector.open_dataset.download_other     # datasets/open_web_other: photos of other organisms
python -m synthetic.compose -n 20 --preview -o /tmp/scenes   # a few scenes to check first
python -m synthetic.compose -n 2000 --seed 100               # datasets/synthetic_v3 (1.6 GB, about 15 min on 14 processes)
python -m synthetic.check_realism -n 50                      # the model of the app on the scenes
python keypoints_detector/yolo/train.py --synthetic 190      # the first 190 scenes added to the train photos
python keypoints_detector/hrnet/train.py --synthetic 300
python keypoints_detector/yolo/train.py --web --synthetic 300   # also the annotated internet photos
```

`--synthetic` adds scenes to the train photos only (val and test stay real) and trains in its own folder (`yolo/runs/train_synthetic`, `hrnet/work_dirs/<config>_synthetic`). An epoch gets longer by the added scenes, so compare the models at the same number of iterations. `--web` adds the annotated internet photos (`datasets/annotate_heter` and `annotate_eutar`, converted by `python -m keypoints_detector.open_dataset.to_coco annotate_heter annotate_eutar`) to each split: their train split to the training, their val and test splits to those of dataset_270 (the best epoch is chosen on both). `keypoints_detector/open_dataset/training.py` links them into `datasets/web_<split>` (YOLO labels, MMPose file) and, for HRNet, which validates on one dataset, into `datasets/eval_<split>` together with dataset_270, without changing the annotation folders. Photos with a class the models do not learn (*heter_aquatic*, *heter_other*) are left out of every split. The run folders get `_web` in the name.

### Evaluation on the sets of issue #25

`keypoints_detector/evaluate_sets.py` evaluates YOLO26 and YOLO26 + HRNet (and HRNet on the true boxes) of one or more models with the same metrics on: `val` and `test` (dataset_270 + internet photos, also each part: `270_test`, `web_test`...) and `mosaic`, the 267 mosaics of `datasets/dataset_537` (frames of videos, 1056 tardigrades, never trained on). Old 3-class weights are evaluated with their classes mapped to eutar / heter. Besides the metrics of `metrics.py` it gives per annotation class the recall, the tardigrades read as the other group (Eutardigrada as Heterotardigrada gives a 3 times smaller biomass) and the length, width and biomass errors with bootstrap 95 % intervals.

```bash
python -m keypoints_detector.evaluate_sets --sets val 270_test web_test test mosaic -o ../results/issue25 \
    -m app=keypoints_detector/yolo/runs/pose/train/weights/best.pt,keypoints_detector/hrnet/checkpoints/hrnet_best.pth \
    -m new=keypoints_detector/yolo/runs/train_web_synthetic/weights/best.pt,keypoints_detector/hrnet/work_dirs/td-hm_hrnet-w32_tardigrade-256x256_web_synthetic/hrnet_best.pth
```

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
Test split (32 photos, 630 tardigrades, 1 Dec 2026; checked once, after all models were trained and tuned on val), the app thresholds:

| | Keypoint R-CNN | YOLO26-pose | YOLO26 + HRNet | HRNet, true boxes |
|---|---|---|---|---|
| detection recall / precision | 0.917 / 0.935 | 0.962 / 0.914 | 0.962 / 0.914 | – |
| class accuracy | 0.998 | 0.998 | 0.998 | – |
| PCK@0.1 | 0.810 | 0.817 | 0.862 | 0.856 |
| length error, median | 2.2 % | 2.5 % | 1.3 % | 1.3 % |
| width error, median / bias | 6.7 % / +7.4 % | 9.1 % / −1.8 % | 5.0 % / −0.1 % | 4.9 % / −0.1 % |
| biomass error, median / mean | 13.6 % / 39.2 % | 17.5 % / 25.4 % | 10.6 % / 17.4 % | 10.5 % / 17.6 % |
| biomass bias | +22.3 % | −1.5 % | +1.7 % | +2.4 % |
| biomass error, median, small / overlapping | 25.4 % / 12.8 % | 28.0 % / 19.8 % | 15.3 % / 15.7 % | 15.0 % / 16.8 % |
| axis reversed / mixed | 6.1 % / 22.3 % | 14.2 % / 0.8 % | 10.2 % / 3.0 % | 10.6 % / 3.3 % |

Keypoint R-CNN predicts each keypoint in a 56×56 heatmap of the box, so the three middle points of the body axis, which look alike, are often in a swapped order ("mixed"), and it places the width points too far apart (width +7.4 %, so biomass +22 %).

Speed on an RTX 3060 Laptop GPU and an AMD Ryzen 7 5800H (4 threads, ONNX Runtime), 10 test photos:

| | Keypoint R-CNN (with tiling) | YOLO26-pose | YOLO26 + HRNet |
|---|---|---|---|
| GPU, s / photo (GPU memory) | 2.02 (0.9 GB) | 0.05 (0.3 GB) | 0.24 (0.7 GB) |
| CPU, PyTorch, s / photo | 49.7 | 0.54 | 2.83 |
| CPU, ONNX Runtime, s / photo | 31.6 | 0.73 | 2.32 |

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

The unit tests use synthetic tardigrades with known geometry (`tests/synthetic_tardigrades.py`): the evaluation metrics, the top-down crops and heatmap decoding of HRNet, the length / width / biomass calculation (including the axis order fix), the scale text parsing, the split and the oversampling of the rare class, the Keypoint R-CNN utilities and model, the ONNX sessions, the YOLO dataset lists and the labels of the synthetic scenes. Tests that need something more are skipped without it: the dataset (split, YOLO lists), EasyOCR (the whole scale reading on 3 photos) and PyQt5 with QtWebEngine (the application window, offscreen).

## Hyperparameter search
Ray Tune search over training parameters (`--search_mode training`) or inference thresholds (`--search_mode inference`):

```bash
cd /tarmass/src/keypoints_detector/kpt_rcnn
python hyperparam_search.py --search_mode inference
```

The search space is defined in `hyperparam_search.py`. Training dependencies are in `requirements-train.txt`.
