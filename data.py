"""Подготовка записей движения робота из UCI Robot Execution Failures, LP5."""
import json
from itertools import batched
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CLASSES = ["bottom_collision", "bottom_obstruction", "collision_in_part",
           "collision_in_tool", "normal"]


def load_lp5():
    with ZipFile(DATA / "robot_execution_failures.zip") as archive:
        lines = archive.read("lp5.data").decode("ascii").splitlines()

    samples, labels, groups = [], [], {}
    for i, block in enumerate(batched((s.strip() for s in lines if s.strip()), 16)):
        sample = np.array([row.split() for row in block[1:]], dtype=np.float32)
        if sample.shape != (15, 6) or not np.isfinite(sample).all():
            raise ValueError(f"Ошибка в записи LP5 №{i + 1}")
        samples.append(sample)
        labels.append(CLASSES.index(block[0]))
        groups.setdefault(sample.tobytes(), []).append(i)

    # Одинаковые записи оставляем один раз. При разных метках исключаем всю группу.
    keep = [ids[0] for ids in groups.values() if len({labels[i] for i in ids}) == 1]
    return np.array(samples)[keep], np.array(labels)[keep], np.array(keep) + 1


def prepare(seed, fraction=1.0):
    x, y, numbers = load_lp5()
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for label in range(len(CLASSES)):
        ids = rng.permutation(np.flatnonzero(y == label))
        n = round(len(ids) * 0.2)
        test.extend(ids[:n])
        val.extend(ids[n:2*n])
        # При замерах меняется только объём обучения.
        rest = ids[2*n:]
        train.extend(rest[:round(len(rest) * fraction)])

    split = {"train": sorted(train), "validation": sorted(val), "test": sorted(test)}
    if fraction == 1:
        RESULTS.mkdir(exist_ok=True)
        with (RESULTS / "split.csv").open("w", encoding="utf-8") as file:
            print("source_id,class,split", file=file)
            for name, ids in split.items():
                for i in ids:
                    print(numbers[i], CLASSES[y[i]], name, sep=",", file=file)

    # Среднее и стандартное отклонение каждого канала считаем только по train.
    signals = x[split["train"]]
    mean = signals.mean(axis=(0, 1))
    std = signals.std(axis=(0, 1)).clip(min=1e-6)
    return (x - mean) / std, y, split, mean, std


if __name__ == "__main__":
    config = json.loads((ROOT / "config.json").read_text())
    x, y, split, _, _ = prepare(config["split_seed"])
    print("LP5 после очистки", x.shape, "байт", x.nbytes)
    for name, ids in split.items():
        print(name, len(ids), "по классам", np.bincount(y[ids]))
