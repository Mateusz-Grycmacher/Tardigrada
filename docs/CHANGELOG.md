# Changelog

Written by python-semantic-release from the commit messages (`pyproject.toml`); versions before 1.1.0 are described in
their [GitHub releases](https://github.com/Mateusz-Grycmacher/Tardigrada/releases).

<!-- version list -->

## v1.2.0 (2026-12-11)

### Features

- **report**: Totals per group and per photo, warnings, numbered tardigrades and the method in the
  report
  ([`cc3755e`](https://github.com/Mateusz-Grycmacher/Tardigrada/commit/cc3755ef08326eb934dabf002be0239db2a7c35a))


## v1.1.0 (2026-12-10)

### Bug Fixes

- **app**: Splash screen at the start and folder dialogs that open in the user's folder
  ([`350d02a`](https://github.com/Mateusz-Grycmacher/Tardigrada/commit/350d02a7f1fab9b7cd3bf653cf1d1eabbcbd2c1b))

- **training**: Early stopping only after the last step of the learning rate
  ([`bc111a6`](https://github.com/Mateusz-Grycmacher/Tardigrada/commit/bc111a64f9104060f164587c58818f9817dc4ba9))

- **training**: Resume from the run, not from the pretrained weights of the config
  ([`5402832`](https://github.com/Mateusz-Grycmacher/Tardigrada/commit/5402832c46c9f602c1e8e1f4c00e0f95b80f9317))

### Features

- **app**: Self-test of a build and onnx models only in the installed app
  ([`2c1e7dc`](https://github.com/Mateusz-Grycmacher/Tardigrada/commit/2c1e7dc255548d7beb25acc224b0f014a91e3ef2))

- **app**: Yolo26 + dinov2 in the app, keypoint r-cnn removed from it
  ([`0bf46a2`](https://github.com/Mateusz-Grycmacher/Tardigrada/commit/0bf46a2a73b4e1a8cff0a8f1addd422cf7e6f192))

- **benchmark**: Per-photo times and charts of biomass error and speed
  ([`e82e29a`](https://github.com/Mateusz-Grycmacher/Tardigrada/commit/e82e29ac341583d972142a8c6465f5145a7130b1))

- **dataset**: Release zip of the internet photos with per-photo licences
  ([`6e02314`](https://github.com/Mateusz-Grycmacher/Tardigrada/commit/6e02314f8a6c7ce0d32df4b76c51529c07a3d875))

- **dinov2**: Dinov2 vit-s/14 backbone with a heatmap head for keypoints
  ([`fa0e667`](https://github.com/Mateusz-Grycmacher/Tardigrada/commit/fa0e667b6c2201946173b0792ce05dece2f30c84))

- **dinov2**: Dpt neck with registers, heterotardigrada oversampling and nan loss guard
  ([`ee62bd4`](https://github.com/Mateusz-Grycmacher/Tardigrada/commit/ee62bd48d96fad2eee51a360434f1164af8041b4))

- **training**: Cosine schedule of 100 epochs for hrnet, 25 for dinov2 stage b2
  ([`22b3a9a`](https://github.com/Mateusz-Grycmacher/Tardigrada/commit/22b3a9a7f01b18bdc0938d0a3837567c8097c750))

- **training**: Early stopping of mmpose runs with --patience
  ([`597259a`](https://github.com/Mateusz-Grycmacher/Tardigrada/commit/597259a849a0c634bba83a88c7d434da9278d2ac))

- **training**: Internet photos in all splits, evaluation on the sets of issue 25
  ([`172fc95`](https://github.com/Mateusz-Grycmacher/Tardigrada/commit/172fc95ea6e0900f11e54e54a88d6e3de8afab15))

- **training**: Stop and resume mmpose runs, scale the lr schedule with -e
  ([`ff54f46`](https://github.com/Mateusz-Grycmacher/Tardigrada/commit/ff54f46f4009742b6f86917377b15e10ed175cb8))
