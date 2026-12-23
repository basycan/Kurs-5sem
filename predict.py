"""Прогноз по 15 строкам измерений Fx, Fy, Fz, Tx, Ty, Tz."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data import DATA, ROOT
from train import LSTMClassifier


def predict(path, model_path):
    if path.suffix.lower() == ".npy":
        x = np.load(path, allow_pickle=False)
    else:
        delimiter = "," if path.suffix.lower() == ".csv" else None
        x = np.loadtxt(path, delimiter=delimiter)
    if x.shape == (15, 6):
        x = x[None]
    if x.ndim != 3 or x.shape[1:] != (15, 6) or not len(x) or not np.isfinite(x).all():
        raise ValueError("Нужны 15 строк по 6 чисел без NaN и Inf")

    saved = torch.load(model_path, map_location="cpu", weights_only=True)
    cfg = saved["config"]
    model = LSTMClassifier(cfg["hidden_size"], cfg["layers"], cfg["dropout"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    x = (x - np.array(saved["mean"])) / np.array(saved["std"])
    with torch.no_grad():
        scores = model(torch.tensor(x, dtype=torch.float32)).softmax(1)
    classes = saved["classes"]
    return [{"class": classes[row.argmax()], "probabilities": dict(zip(classes, row.tolist()))}
            for row in scores]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=DATA / "example.txt")
    parser.add_argument("--model", type=Path, default=ROOT / "model.pt")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = predict(args.input, args.model)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text)
