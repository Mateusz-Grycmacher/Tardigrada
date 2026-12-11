# Quick start

From a folder of photos to the biomass report. The photos can be `png`, `tif`, `jpg` or `jpeg`; each should show the
scale bar of the microscope with its value, or the scale has to be entered by hand
(see [Photos without a scale bar](correcting.md#photos-without-a-scale-bar)).

![The Analysis bookmark](images/manual_control_tab.png)

1. In the **Analysis** bookmark click **Browse…** next to **Photos** and select the folder with your photos (also
   **File > Open photo folder…**).
2. Click **Browse…** next to **Results** and select the folder where the results will be saved.
3. In **Options** choose the models (the defaults are a good start, see [Models and options](models.md)):
   the detection model, the body curve fit and the scale detection.
4. Click **1. Detect tardigrades**. The log shows each photo as it is processed; when it reports that the detection
   finished, the results folder has one `json` file per photo (with *YOLO26 + HRNet* or *YOLO26 + DINOv2* the log first lists the detection
   in every photo, then the keypoints).
5. Go to the **Correction** bookmark and check the photos: fix what is wrong, as described in
   [Correcting the results](correcting.md). Check at least the scale of every photo: an error of the scale changes the
   biomass about three times as much.
6. Back in **Analysis**, click **2. Measure**. The results folder gets `results.csv` with the length, width and biomass of
   every tardigrade.
7. Click **3. Create report**. The `report` folder in the results folder has `BiomassReport.pdf`, the photos with the
   results and `summary_per_photo.csv`. Check the warnings at the top of the PDF: a photo without a scale bar is not
   measured and not in the totals.

**Stop** ends the running step; **Clear log** clears the log. The progress of the step is shown at the bottom of the
window.
