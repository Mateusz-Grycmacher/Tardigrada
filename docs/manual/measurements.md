# Measurements

- **Length**: the length of the curve (see [Body curve fit](models.md#body-curve-fit)) fitted through the 5 length
  keypoints, from one end of the body to the other. If the keypoints along the body are clearly out of order (the curve
  would turn back sharply, which happens when a model confuses the head with the end of the body), they are put in order
  along the body first. Curled tardigrades are measured along their body.
- **Width**: the distance between the 2 width keypoints, behind the third pair of legs.
- **Biomass**: the equations of Hallas & Yeates, with the length *L* in µm and the length-to-width ratio *R* = *L* / width:

    | group | biomass [µg] |
    |---|---|
    | *Eutardigrada* | W = L · π · (L / 2R)² × 1.04 × 10⁻⁶ |
    | *Heterotardigrada* | W = 1/12 · L · π · (L / R)² × 1.04 × 10⁻⁶ |

The class of a tardigrade selects the equation: every class starting with *Eutardigrada* uses the first one, every
class starting with *Heterotardigrada* the second one.

The pixel size in µm comes from the scale of each photo, so the scale should be checked in the
[Correction](correcting.md#the-scale) bookmark: as the biomass grows with the cube of the length, an error of the scale
changes the biomass about three times as much (10 % → about 30 %).
