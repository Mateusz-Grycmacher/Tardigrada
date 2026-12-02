"""Train the scale bar classifier on the candidates of the synthetic scales and save it as JSON (the trees of a
gradient boosting model), so that the app needs only numpy to use it (bar_detector.BarClassifier).

    python scale_detector/collect_candidates.py synthetic CANDS.csv
    python scale_detector/train_classifier.py CANDS.csv [OUT.json]       # default scale_detector/bar_classifier.json

The angle of the bar and its place in the image are left out on purpose: the synthetic bars are mostly level and
in a corner while the negatives are not, and a model using them learns the generator instead of the bars.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bar_detector import CLASSIFIER_FEATURES  # noqa: E402

OUT = Path(__file__).resolve().parent / "bar_classifier.json"


def export(model, features):
    trees = []
    for est in model.estimators_[:, 0]:
        t = est.tree_
        trees.append({"feature": t.feature.tolist(), "threshold": t.threshold.round(6).tolist(),
                      "left": t.children_left.tolist(), "right": t.children_right.tolist(),
                      "value": t.value[:, 0, 0].round(6).tolist()})
    init = model.init_.class_prior_[1]
    return {"features": features, "learning_rate": model.learning_rate,
            "init": float(np.log(init / (1 - init))), "trees": trees}


def main():
    cands, out = Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    with open(cands) as f:
        rows = list(csv.DictReader(f))
    X = np.array([[float(r[k]) for k in CLASSIFIER_FEATURES] for r in rows])
    y = np.array([int(r["label"]) for r in rows])
    img = np.array([int(Path(r["file"]).stem) for r in rows])
    test = (img // 5) % 5 == 4  # whole images out (every 5th group of the 5 styles)

    def fit(Xs, ys):
        return GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.1, subsample=0.8,
                                          random_state=0).fit(Xs, ys)

    m = fit(X[~test], y[~test])
    print(f"held out synthetic images: AUC {roc_auc_score(y[test], m.predict_proba(X[test])[:, 1]):.4f}, "
          f"{test.sum()} candidates")
    m = fit(X, y)
    out.write_text(json.dumps(export(m, CLASSIFIER_FEATURES)))
    # the exported trees give the same probabilities as sklearn
    from bar_detector import BarClassifier
    feats = [dict(zip(CLASSIFIER_FEATURES, x)) for x in X[:200]]
    assert np.allclose(BarClassifier(out).predict(feats), m.predict_proba(X[:200])[:, 1], atol=1e-5)
    print(f"{len(y)} candidates ({y.mean():.0%} bars) -> {out}")


if __name__ == "__main__":
    main()
