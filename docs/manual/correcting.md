# Correcting the results

The **Correction** bookmark shows the results of the detection, one photo at a time, and lets you fix them before the
measurement. The changes are saved to the `json` file of the photo in the results folder.

![The Correction bookmark](images/manual_correction_tool.png)

## Opening the photos

- Double-click a photo in the **Photos** list on the right to open it. **Previous** and **Next** move between the photos.
- Zoom in and out with **Ctrl + mouse wheel**.
- With **Autosave** on, the changes are saved when another photo is opened; otherwise use **Save**, **Ctrl+S** or
  **File > Save**.

## What to check

- **The scale** of every photo: its value (and unit) and its length in pixels. An error of the scale changes the biomass
  about three times as much.
- **Missed tardigrades** and **false detections** (debris, parts of the body found as small tardigrades, which happens
  on close-up photos of other microscopes).
- **The keypoints**: points 1–5 along the body, from one end to the other; points 6–7 on both sides of the body behind
  the third pair of legs (see [Glossary](glossary.md)).
- **The class**: *Eutardigrada* or *Heterotardigrada*; it selects the biomass equation.
- With *YOLO26 + HRNet* or *YOLO26 + DINOv2* and *Skeleton prior*, a skeleton that breaks the usual geometry of a tardigrade is marked
  `"suspect": true` in the `json` file of the photo: check those first.

## Editing the objects

- **Move** a rectangle, a label or a keypoint: press the left mouse button on it and drag.
- **Resize** a rectangle: double-click inside it and move the mouse (only the bottom right corner moves); click to
  finish.
- **Change the class**: double-click the label until the right class appears.
- **Add** a tardigrade or a scale: click **Add object**, choose the class in the window, click on the photo to place the
  first corner of the rectangle, move the mouse and click again to place the second corner. The 7 keypoints are placed
  in the rectangle; drag them to the body.
- **Delete** a tardigrade: click its rectangle, label or a keypoint and press **Delete** (or the **Delete** key).

## The scale

- **Scale value** is the real length of the scale bar; choose its unit (nm, µm, mm or cm) next to it. The unit applies
  to the number in the box (0.5 and mm is 500 µm). After opening a photo the value is shown in µm.
- **Scale pixels** is the length of the scale bar in pixels. *none* (0) removes the scale.
- The length of a slanted scale bar is underestimated by the detection: correct its rectangle or its *Scale pixels*.

### Photos without a scale bar

When a photo has no scale bar, or it was not found, type the real length in **Scale value** (with its unit) and how many
pixels it has in **Scale pixels** (confirm with **Enter**): a scale of that length appears in the bottom right corner
and the photo can be measured. With the same microscope settings the numbers can be taken from another photo of the same
size in pixels.

## Colours

Every class has its own colour; the colours are listed at the bottom right of the window (the full names in its tool
tip). Every object is drawn in two colours, so it is seen on light and dark photos: the rectangles are dashed in the
colour of the class and in black or white, the keypoints are filled with the colour of the class and have a black or
white ring, the labels have black or white text.

If the colours are still hard to see on a photo (e.g. cyan on a blue-green photo), choose another palette in the list of
colour samples next to **Scale pixels**: *Bright* (default), *Neon* or *Deep*. The palette stays for the other photos.
