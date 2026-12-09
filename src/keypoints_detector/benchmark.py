"""Speed and memory of the three keypoint approaches, as the app runs them (the accuracy: compare_models.py):
Keypoint R-CNN (with tiling), YOLO26-pose and YOLO26 + HRNet, on the GPU (PyTorch), on the CPU with PyTorch and on
the CPU with ONNX Runtime (the ONNX exports next to the weights). Each combination runs in its own process, so the
memory of one does not count for the next.

    python benchmark.py                               # all approaches and backends, 10 test photos
    python benchmark.py --threads 4 -b cpu-onnx       # a slower computer: 4 CPU threads
    python benchmark.py -a yolo yolo_hrnet -o ../../results/benchmark

Reported: model loading time, time per photo after a warm-up (mean, median; YOLO + HRNet also per stage:
detection, keypoints), peak GPU memory of PyTorch (ONNX Runtime on the GPU is not counted), peak memory of the
process, number of objects found per photo, and the time and the objects of each photo (the time against the number
of tardigrades, plot_tradeoff.py)."""
import json
import os
import subprocess
import sys
from argparse import SUPPRESS, ArgumentParser
from pathlib import Path

APPROACHES = {"kpt_rcnn": "Keypoint R-CNN", "yolo": "YOLO26-pose", "yolo_hrnet": "YOLO26 + HRNet"}
BACKENDS = ("gpu", "cpu-torch", "cpu-onnx")


def run_single(approach, backend, images, threads, model_paths=None):
    """Benchmark one approach on one backend in this process (called in a subprocess by benchmark())."""
    import resource
    from time import perf_counter

    import cv2
    import numpy as np
    import torch

    import keypoints_detector.config as cfg
    cfg.USE_ONNX = backend == "cpu-onnx"
    for key, attr in (("rcnn", "RCNN_MODEL_PATH"), ("yolo", "YOLO_MODEL_PATH"), ("hrnet", "HRNET_MODEL_PATH")):
        if (model_paths or {}).get(key):
            setattr(cfg, attr, model_paths[key])
    if (model_paths or {}).get("yolo"):
        cfg.ROI_MODEL_PATH = model_paths["yolo"]
    if backend != "gpu" and threads:
        torch.set_num_threads(threads)
    if backend == "gpu" and not torch.cuda.is_available():
        return {"error": "no GPU"}

    names = [n for n in (Path(cfg.SPLITS_DIR) / "test.txt").read_text().splitlines() if n][:images]
    photos = [cv2.imread(str(Path(cfg.IMAGES_PATH) / name)) for name in names]
    paths = {"kpt_rcnn": [cfg.inference_model_path(cfg.RCNN_MODEL_PATH)],
             "yolo": [cfg.inference_model_path(cfg.YOLO_MODEL_PATH)],
             "yolo_hrnet": [cfg.inference_model_path(cfg.ROI_MODEL_PATH), cfg.inference_model_path(cfg.HRNET_MODEL_PATH)]}
    if backend == "cpu-onnx" and not all(p.endswith(".onnx") for p in paths[approach]):
        return {"error": "no ONNX export (export_onnx.py)"}
    missing = [p for p in paths[approach] if not Path(p).is_file()]
    if missing:
        return {"error": f"missing {', '.join(missing)}"}

    start = perf_counter()
    stages = None
    if approach == "kpt_rcnn":
        from keypoints_detector.kpt_rcnn.model import KeypointDetector
        model = KeypointDetector(model_path=paths[approach][0], tiling=True)
        run = lambda img: model(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))  # noqa: E731 (trained on RGB)
    elif approach == "yolo":
        from keypoints_detector.yolo.predict import load_model, predict
        model = load_model(paths[approach][0])
        run = lambda img: predict(model, img)  # noqa: E731
    else:
        from keypoints_detector.hrnet.predict import TopDownKeypointDetector
        model = TopDownKeypointDetector(*paths[approach])
        model.load_roi_model()
        model.load_pose_model()
        stages = {"detection": [], "keypoints": []}

        def run(img):
            t = perf_counter()
            detected = model.detect(img)
            stages["detection"].append(perf_counter() - t)
            t = perf_counter()
            detected["keypoints"], detected["keypoints_scores"] = model.keypoints(img, detected["boxes"])
            stages["keypoints"].append(perf_counter() - t)
            return detected
    load_s = perf_counter() - start

    def sync():
        if backend == "gpu":
            torch.cuda.synchronize()

    run(photos[0])  # warm-up (first call: memory allocation, ONNX / cuDNN setup)
    if stages:
        stages = {key: [] for key in stages}
    times, objects = [], []
    for img in photos:
        sync()
        t = perf_counter()
        out = run(img)
        sync()
        times.append(perf_counter() - t)
        objects.append(len(out.get("boxes", out.get("bboxes", []))))

    result = {"load_s": load_s, "mean_s": float(np.mean(times)), "median_s": float(np.median(times)),
              "per_photo": [[n, t] for n, t in zip(objects, times)],  # (objects found, s): time against the count
              "objects_per_photo": float(np.mean(objects)),
              "gpu_memory_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if backend == "gpu" else None,
              "process_memory_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20,
              "models": [Path(p).name for p in paths[approach]]}
    if stages:
        result.update({f"{key}_s": float(np.mean(val)) for key, val in stages.items()})
    return result


def benchmark(approaches=tuple(APPROACHES), backends=BACKENDS, images=10, threads=None, out=None, model_paths=None):
    """model_paths: {"rcnn" / "yolo" / "hrnet": .pth / .pt path} instead of the paths in config.py (the ONNX
    exports are looked up next to them)."""
    results = {}
    for approach in approaches:
        for backend in backends:
            env = dict(os.environ)
            if backend != "gpu":
                env["CUDA_VISIBLE_DEVICES"] = ""
                if threads:
                    env.update(ORT_INTRA_OP_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads))
            cmd = [sys.executable, __file__, "--single", approach, backend, "-n", str(images)]
            if threads:
                cmd += ["--threads", str(threads)]
            for key, path in (model_paths or {}).items():
                if path:
                    cmd += [f"--{key}", str(path)]
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
            lines = [line for line in proc.stdout.splitlines() if line.startswith("RESULT ")]
            results[(approach, backend)] = (json.loads(lines[-1][7:]) if lines else
                                            {"error": (proc.stderr.strip().splitlines() or ["failed"])[-1][:120]})
            print(f"{APPROACHES[approach]} / {backend}: {results[(approach, backend)]}", flush=True)

    fmt = lambda v, f="{:.2f}": "-" if v is None else f.format(v)  # noqa: E731
    lines = [f"## Benchmark ({images} test photos" + (f", {threads} CPU threads" if threads else "") + ")", "",
             "| approach | backend | s / photo (mean) | median | detection s | keypoints s | load s | GPU memory GB "
             "| process memory GB | objects / photo |", "|---|---|---|---|---|---|---|---|---|---|"]
    for (approach, backend), r in results.items():
        if "error" in r:
            lines.append(f"| {APPROACHES[approach]} | {backend} | {r['error']} |||||||")
            continue
        lines.append(f"| {APPROACHES[approach]} | {backend} | {fmt(r['mean_s'])} | {fmt(r['median_s'])} | "
                     f"{fmt(r.get('detection_s'))} | {fmt(r.get('keypoints_s'))} | {fmt(r['load_s'], '{:.1f}')} | "
                     f"{fmt(r['gpu_memory_gb'])} | {fmt(r['process_memory_gb'])} | {r['objects_per_photo']:.1f} |")
    text = "\n".join(lines)
    print("\n" + text)
    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        suffix = f"_{threads}threads" if threads else ""
        (out / f"benchmark{suffix}.md").write_text(text + "\n")
        (out / f"benchmark{suffix}.json").write_text(json.dumps({f"{a}/{b}": r for (a, b), r in results.items()},
                                                                indent=2))
    return results


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-a", "--approaches", nargs="+", default=list(APPROACHES), choices=list(APPROACHES))
    parser.add_argument("-b", "--backends", nargs="+", default=list(BACKENDS), choices=list(BACKENDS))
    parser.add_argument("-n", "--images", type=int, default=10, help="test photos (one more for the warm-up)")
    parser.add_argument("--threads", type=int, default=None, help="CPU threads (default: the physical cores)")
    parser.add_argument("-o", "--out", default=None, help="directory for the Markdown table and the JSON")
    parser.add_argument("--rcnn", default=None, help="Keypoint R-CNN .pth (default: config.py)")
    parser.add_argument("--yolo", default=None, help="YOLO26-pose .pt, also the detector of YOLO + HRNet")
    parser.add_argument("--hrnet", default=None, help="HRNet .pth with its .py (default: config.py)")
    parser.add_argument("--single", nargs=2, metavar=("APPROACH", "BACKEND"), help=SUPPRESS)  # internal: one combination in a subprocess
    args = parser.parse_args()
    model_paths = {"rcnn": args.rcnn, "yolo": args.yolo, "hrnet": args.hrnet}
    if args.single:
        print("RESULT " + json.dumps(run_single(*args.single, args.images, args.threads, model_paths)))
    else:
        benchmark(args.approaches, args.backends, args.images, args.threads, args.out, model_paths)
