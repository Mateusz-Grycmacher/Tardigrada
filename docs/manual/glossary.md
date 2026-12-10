# Glossary

Every detected object in a photo has a rectangle (bounding box) and a label. The *scale* object also has the *scale
value*, in µm. A *tardigrade* object also has 7 keypoints: 5 along its length (1–5, along the body) and 2 for its width
(6–7, behind the third pair of legs).

![Label, bounding box and keypoints](images/manual_glossary.png){ width="420" }

| term | meaning |
|---|---|
| Annotation | A label, bounding box or keypoint that describes an object. |
| Bounding box | The rectangle of an object in the photo. |
| Classification | Choosing the class of an object. The models tell *Eutardigrada* from *Heterotardigrada* (the class selects the biomass equation); models trained earlier on 3 classes give *Eutardigrada black*, *Eutardigrada translucent* and *Heterotardigrada Echiniscus*. In the correction tool a tardigrade can also get a more precise class (*Heterotardigrada aquatic*, *Heterotardigrada other*, …). The scale is the *Scale* class. |
| Detection | Finding the bounding boxes of the objects. |
| Inference | Processing a photo with the neural networks. |
| Keypoints | The points of the body shape. |
| Keypoint estimation | Placing the keypoints in the photo. |
| Skeleton prior | Choosing the keypoints with the usual geometry of a tardigrade body (YOLO26 + HRNet, YOLO26 + DINOv2). |
