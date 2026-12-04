"""Keep durable predictions in official test row order and derive every score from them."""
import csv
import gzip
import io
import json
import os
from tempfile import NamedTemporaryFile
import hashlib
from pathlib import Path

import sklearn
from sklearn.metrics import confusion_matrix


def save_predictions(path, truth, predictions):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the artifact deterministic and independent of machine paths or clock.
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        with staged.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding="ascii", newline="") as text:
                writer = csv.writer(text, lineterminator="\n")
                writer.writerow(["truth", *predictions])
                writer.writerows(zip(truth, *predictions.values(), strict=True))
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def input_hashes(data_dir):
    return {name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
            for name in ("KDDTrain+.txt", "KDDTest+.txt")}


def save_provenance(path, data_dir, train_rows, test_rows, fraction):
    meta = {"protocol": "KDDTrain+ / KDDTest+", "sklearn": sklearn.__version__, "seed": 42,
            "train_rows": train_rows, "test_rows": test_rows, "train_fraction": fraction,
            "input_sha256": input_hashes(data_dir),
            "predictions_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    path.with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")



def score_predictions(truth, predicted):
    tn, fp, fn, tp = map(int, confusion_matrix(truth, predicted, labels=[0, 1]).ravel())
    return {"accuracy": (tn + tp) / len(truth), "tn": tn, "fp": fp, "fn": fn, "tp": tp}
