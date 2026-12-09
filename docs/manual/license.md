# License

TarMass is free software licensed under the **GNU Affero General Public License v3.0** (AGPL-3.0); see the
[LICENSE](https://github.com/Mateusz-Grycmacher/Tardigrada/blob/main/LICENSE) file. It uses Ultralytics YOLO, which is
licensed under AGPL-3.0, together with MMPose and MMCV (Apache-2.0), PyTorch and torchvision (BSD) and other open-source
libraries. A distributed copy of the program (an executable or a Docker image), or a service built on it, must come with
its complete source code under the same license. The program is provided "as is", without warranty of any kind.

The icons of the application are [Tabler Icons](https://tabler.io/icons) (MIT License).

## Models and training data

- **YOLO26m pose** started from the COCO-pose weights of Ultralytics (AGPL-3.0).
- **HRNet-W32** started from the AP-10K animal keypoint weights of MMPose (Apache-2.0).
- **DINOv2** (ViT-S/14 with registers) started from the weights of Meta AI,
  [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2), licensed under the Apache License 2.0;
  Oquab et al. (2024), *DINOv2: Learning Robust Visual Features without Supervision*, TMLR; Darcet et al. (2024),
  *Vision Transformers Need Registers*, ICLR.
- The models were trained on *dataset_270* (photos by Jakub Buda and Krzysztof Zawierucha, CC BY 4.0), on openly
  licensed photos of tardigrades from [iNaturalist](https://www.inaturalist.org) (CC BY 4.0, CC BY-SA 4.0 and CC0 1.0;
  the author and licence of each photo are listed with the dataset in the releases) and on synthetic scenes made of
  them, some on openly licensed iNaturalist photos of other microscopic organisms.
