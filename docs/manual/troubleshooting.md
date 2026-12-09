# Troubleshooting

## The detection finds parts of the body, or misses tardigrades

The models were trained on photos of one stereomicroscope setup. On close-up photos (a higher magnification) or photos of
another microscope, correct the results in the [Correction](correcting.md) bookmark. With *YOLO26 + HRNet* or *YOLO26 + DINOv2*, keep
*Skeleton prior* on.

## "No scale in …" in the log

The scale bar was not found. Enter the scale by hand: see
[Photos without a scale bar](correcting.md#photos-without-a-scale-bar).

## The biomass is too large or too small

Check the scale first: an error of the scale changes the biomass about three times as much. A slanted scale bar is
measured too short. Then check the keypoints: the width points should be behind the third pair of legs, on the edges of
the body.

## "Loading labels from file … failed"

The photo has no `json` file in the results folder: run *Detect tardigrades* first, or choose the results folder where
it was run (**File > Choose results folder…**). The objects can still be added by hand.

## The detection is slow

Without a GPU choose *YOLO26m pose*; with the ONNX exports of the weights (see [Installation](installation.md#model-weights))
the models run faster on the CPU.

## Messages in the terminal with Docker

Messages such as `QStandardPaths: XDG_RUNTIME_DIR not set`, `failed to load driver`, `glx: failed to create dri3 screen`,
`Could not bind NETLINK socket` or `libpng warning: iCCP` are printed when the application starts in Docker; they do not
affect it.

## The saved files belong to another user (Docker)

Set the owner of the files when your user and group ids are not 1000:
`TARMASS_UID=$(id -u) TARMASS_GID=$(id -g) docker compose run --rm cpu`.

## Where is the log?

The log of the installed Windows program is `%LOCALAPPDATA%\TarMass\logging.log`. Report problems in the
[issues of the repository](https://github.com/Mateusz-Grycmacher/Tardigrada/issues), with the log.
