# Models and options

The options are in the **Options** box of the **Analysis** bookmark.

## Detection model

The model that finds the tardigrades, classifies them and places the keypoints.

| model | when to use it |
|---|---|
| **YOLO26m pose** | The fastest; a good choice for a computer without a GPU or for many photos. |
| **YOLO26 + HRNet** | Precise keypoints, length, width and biomass, especially of small and touching tardigrades. YOLO26 finds the tardigrades in all photos first, then HRNet places the keypoints in a close-up of each one. Slower than YOLO26m pose; recommended with a GPU. |
| **YOLO26 + DINOv2** | The same, with a DINOv2 vision transformer placing the keypoints. On photos of other microscopes it places the keypoints and the head-to-end direction more reliably than HRNet; on *Echiniscus* HRNet is usually better. The slowest of the three. |

*keypoint RCNN* is not part of the application since version 1.1.0: it was not trained on the new photos, and
YOLO26 + HRNet measured more precisely. It remains in the repository for training and comparisons.

The comparison of the models on the test photos is in the
[README](https://github.com/Mateusz-Grycmacher/Tardigrada#readme) of the repository.

The models were trained on the photos of one stereomicroscope setup (*dataset_270*), on openly licensed photos of other
microscopes from iNaturalist and on synthetic scenes. On photos of other microscopes, especially at a much higher
magnification, they still find fewer tardigrades and may read a Eutardigrada as a Heterotardigrada (a 3 times smaller
biomass): check such photos in the [Correction](correcting.md) bookmark.

## Skeleton prior

Shown only for *YOLO26 + HRNet* and *YOLO26 + DINOv2*, on by default. Of the possible places of the keypoints the model
sees, the skeleton with the
usual proportions and shape of a tardigrade body is chosen: the axis points in order along the body, the width points on
both sides of it. It mostly helps on photos of other microscopes and when the model is unsure where the ends of the body
are. A skeleton that still breaks the usual geometry is marked `"suspect": true` in the `json` file of the photo. Turn it
off to get the keypoints exactly where the model places them.

The prior cannot tell the head from the end of the body; this does not change the length.

## Body curve fit

The curve fitted through the 5 length keypoints, along which the length is measured: *Quadratic* (default), *Cubic* or
*Linear*.

## Scale detection

- **Scale bar classifier** (default): finds the scale bar first (any colour, level or vertical), then reads the value
  written next to it.
- **Contours + rules (older)**: finds the value first, then the bar near it.

The length of a slanted bar is underestimated: correct it in the [Correction](correcting.md#the-scale) bookmark.
