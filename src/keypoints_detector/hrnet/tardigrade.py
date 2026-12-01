"""MMPose dataset metainfo of the tardigrade keypoints (the order of the COCO annotations).

Five points along the body axis and the two ends of the width, measured behind the third pair of legs
(right, left), which the biomass formulas use. A horizontal flip swaps the width points. The width points have a
higher weight in the loss, because the biomass grows with the square of the width."""
dataset_info = dict(
    dataset_name="tardigrade",
    paper_info=dict(author="", title="TarMass", container="", year="", homepage=""),
    keypoint_info={
        0: dict(name="axis_0", id=0, color=[255, 0, 0], type="", swap=""),
        1: dict(name="axis_1", id=1, color=[255, 128, 0], type="", swap=""),
        2: dict(name="axis_2", id=2, color=[255, 255, 0], type="", swap=""),
        3: dict(name="axis_3", id=3, color=[0, 255, 0], type="", swap=""),
        4: dict(name="axis_4", id=4, color=[0, 255, 255], type="", swap=""),
        5: dict(name="width_right", id=5, color=[0, 0, 255], type="", swap="width_left"),
        6: dict(name="width_left", id=6, color=[255, 0, 255], type="", swap="width_right"),
    },
    skeleton_info={
        0: dict(link=("axis_0", "axis_1"), id=0, color=[255, 255, 255]),
        1: dict(link=("axis_1", "axis_2"), id=1, color=[255, 255, 255]),
        2: dict(link=("axis_2", "axis_3"), id=2, color=[255, 255, 255]),
        3: dict(link=("axis_3", "axis_4"), id=3, color=[255, 255, 255]),
        4: dict(link=("width_right", "width_left"), id=4, color=[0, 0, 255]),
    },
    joint_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0],
    # OKS sigmas as in the YOLO pose validation and metrics.py (1 / number of keypoints)
    sigmas=[1 / 7] * 7,
)
