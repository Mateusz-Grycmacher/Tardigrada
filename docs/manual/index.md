# TarMass

TarMass is a desktop application for automatic tardigrade biomass estimation. It combines neural networks with an
annotation tool: it finds and classifies the tardigrades in stereomicroscope photos, places keypoints on their bodies,
measures their length and width, calculates their biomass and presents the results in a PDF report. Every detection can
be checked and corrected before the biomass is calculated.

![The Correction bookmark](images/manual_correction_tool.png)

## How it works

1. **Detect tardigrades**: a neural network finds every tardigrade, tells *Eutardigrada* from *Heterotardigrada* and
   places 7 keypoints on its body; the scale bar and its value are read from the photo.
2. **Correct** (optional, recommended): check the results in the *Correction* bookmark, move the keypoints, fix the
   classes and the scale, add the missed tardigrades.
3. **Measure**: the length, width and biomass of every tardigrade are calculated (`results.csv`).
4. **Create report**: a PDF report with the totals, per group and per photo, the histograms and the photos with
   the results.

## Where to start

- New to TarMass: [Installation](installation.md), then the [Quick start](quick-start.md).
- Checking and fixing the detections: [Correcting the results](correcting.md).
- Which model to choose: [Models and options](models.md).
- How the numbers are calculated: [Measurements](measurements.md).
- The output files and every control of the window: [Reference](reference.md).
- Something does not work: [Troubleshooting](troubleshooting.md).

Press **F1** in the application to open the page of the current bookmark.
