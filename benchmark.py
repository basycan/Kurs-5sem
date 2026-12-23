"""Замеры времени и памяти для LP5 и гидравлической установки D3."""
import json
import sys
from itertools import batched
from multiprocessing import Pool
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from data import DATA, RESULTS, ROOT, prepare


def peak_mb():
    if sys.platform == "win32":
        import psutil
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def measure_lp5(fraction):
    import torch
    from train import fit

    torch.set_num_threads(1)
    config = json.loads((ROOT / "config.json").read_text())
    start = perf_counter()
    x, y, split, _, _ = prepare(config["split_seed"], fraction)
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    prep = perf_counter() - start

    # Первая эпоха — прогрев, время измеряем по следующим трём.
    training = dict(config["training"], epochs=4, patience=4)
    _, _, _, history = fit(x, y, split, config["model"], training)
    epoch = np.median([row[3] for row in history[1:]])
    return (f"LP5 {fraction:4.0%} | {len(split['train'])} записей | подготовка {prep:.4f} с"
            f" | эпоха {epoch:.4f} с | {peak_mb():.1f} МиБ")


def measure_d3(mode):
    start = perf_counter()
    stats = []
    with ZipFile(DATA / "hydraulic_systems.zip") as archive:
        names = [s for s in archive.namelist() if s.endswith(".txt")
                 and s not in ("description.txt", "documentation.txt")]
        if mode == "full":
            arrays = {s: np.loadtxt(archive.open(s), dtype=np.float32) for s in names}

        for name in names:
            count = total = squares = 0
            if mode == "full":
                blocks = (np.asarray(rows) for rows in batched(arrays[name], 32))
            else:
                blocks = (np.loadtxt(rows, dtype=np.float32) for rows in batched(archive.open(name), 32))
            for block in blocks:
                count += block.size
                total += block.sum(dtype=np.float64)
                squares += np.square(block, dtype=np.float64).sum()
            mean = total / count
            stats.append((count, mean, np.sqrt(squares / count - mean**2)))
    seconds = perf_counter() - start
    return f"D3 {mode} | {seconds:.2f} с | {peak_mb():.1f} МиБ", stats


if __name__ == "__main__":
    # Отдельный процесс для каждого замера обнуляет пик памяти.
    with Pool(1, maxtasksperchild=1) as pool:
        lines = pool.map(measure_lp5, [0.25, 0.5, 1.0], chunksize=1)
        stream, full = pool.map(measure_d3, ["stream", "full"], chunksize=1)
    np.testing.assert_allclose(stream[1], full[1], rtol=1e-8)
    lines.extend([stream[0], full[0], "Число значений, средние и стандартные отклонения совпали."])
    report = "\n".join(lines)
    (RESULTS / "benchmark.txt").write_text(report, encoding="utf-8")
    print(report)
