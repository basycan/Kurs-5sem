"""Обучение LSTM на CPU. Ключ --compare включает подбор параметров."""
import argparse
import json
from copy import deepcopy
from itertools import batched, product
from time import perf_counter

import numpy as np
import torch
from torch import nn

from data import CLASSES, RESULTS, ROOT, prepare


class LSTMClassifier(nn.Module):
    def __init__(self, hidden_size, layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(6, hidden_size, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, len(CLASSES))

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        return self.head(self.dropout(hidden[-1]))


def fit(x, y, split, model_config, training):
    from sklearn.metrics import f1_score

    torch.manual_seed(training["seed"])
    rng = np.random.default_rng(training["seed"])
    train, val = split["train"], split["validation"]
    model = LSTMClassifier(**model_config)
    optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"],
                                 weight_decay=training["weight_decay"])
    # Редкие классы получают больший вес при обучении.
    counts = np.bincount(y[train])
    weights = len(train) / (len(CLASSES) * counts)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))

    history = []
    best_score = (-1, 0)
    if training["epochs"] < 1:
        raise ValueError("Нужна хотя бы одна эпоха")
    for epoch in range(1, training["epochs"] + 1):
        start = perf_counter()
        model.train()
        for batch in batched(rng.permutation(train), training["batch_size"]):
            ids = list(batch)
            optimizer.zero_grad()
            loss = loss_fn(model(x[ids]), y[ids])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        seconds = perf_counter() - start
        model.eval()
        with torch.no_grad():
            logits = model(x[val])
            train_loss = nn.functional.cross_entropy(model(x[train]), y[train]).item()
            val_loss = nn.functional.cross_entropy(logits, y[val]).item()
            f1 = f1_score(y[val], logits.argmax(1), average="macro")
        history.append((train_loss, val_loss, f1, seconds))

        # При равном F1 выбираем меньшую ошибку на валидации.
        if (f1, -val_loss) > best_score:
            best_score = (f1, -val_loss)
            best_model = deepcopy(model)
            best_epoch = epoch
        elif epoch - best_epoch >= training["patience"]:
            break
    return best_model, best_epoch, best_score, history


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from sklearn.metrics import classification_report, confusion_matrix, f1_score

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true")
    compare = parser.parse_args().compare
    torch.set_num_threads(1)
    config = json.loads((ROOT / "config.json").read_text())
    settings, training = config["model"], config["training"]
    x, y, split, mean, std = prepare(config["split_seed"])
    x, y = torch.from_numpy(x), torch.from_numpy(y)

    if not compare:
        model, epoch, score, history = fit(x, y, split, settings, training)
    else:
        grid = config["comparison"]
        score = (-1, 0)
        with (RESULTS / "comparison.csv").open("w") as file:
            print("layers,dropout,epoch,val_f1,val_loss", file=file)
            for layers, dropout in product(grid["layers"], grid["dropout"]):
                params = dict(config["model"], layers=layers, dropout=dropout)
                trial = fit(x, y, split, params, training)
                _, best_epoch, (f1, neg_loss), _ = trial
                print(layers, dropout, best_epoch, f1, -neg_loss, sep=",", file=file, flush=True)
                print(f"layers={layers}, dropout={dropout}, F1={f1:.4f}", flush=True)
                if (f1, neg_loss) > score:
                    model, epoch, score, history = trial
                    settings = params

    # Тестовая часть используется только после выбора архитектуры и эпохи.
    torch.save({"state_dict": model.state_dict(), "config": settings,
                "mean": mean.tolist(), "std": std.tolist(), "classes": CLASSES,
                "seed": training["seed"], "split_seed": config["split_seed"]}, ROOT / "model.pt")

    np.savetxt(RESULTS / "history.csv", history, fmt="%.7f", delimiter=",",
               header="train_loss,val_loss,val_f1,epoch_seconds", comments="")
    plt.plot(range(1, len(history) + 1), np.array(history)[:, :2], label=["Train", "Validation"])
    plt.axvline(epoch, color="gray", linestyle="--")
    plt.xlabel("Эпоха")
    plt.ylabel("Кросс-энтропия")
    plt.legend()
    plt.savefig(RESULTS / "loss.png", bbox_inches="tight")

    train, test = split["train"], split["test"]
    target = y[test].numpy()
    with torch.no_grad():
        pred = model(x[test]).argmax(1).numpy()
    report = classification_report(target, pred, target_names=CLASSES, digits=4, zero_division=0)
    baseline = np.full_like(target, torch.bincount(y[train]).argmax().item())
    report += f"\nМатрица ошибок\n{confusion_matrix(target, pred)}\n"
    report += f"Частый класс, macro-F1 = {f1_score(target, baseline, average='macro'):.4f}\n"
    report += f"Слоёв {settings['layers']}, hidden_size {settings['hidden_size']}, dropout {settings['dropout']}\n"
    report += f"Seed {training['seed']}, эпоха {epoch}, validation F1 = {score[0]:.4f}\n"
    report += f"Обучение за {sum(row[3] for row in history):.2f} с\n"
    if compare:
        for seed in config["comparison"]["extra_seeds"]:
            other, _, _, _ = fit(x, y, split, settings, dict(training, seed=seed))
            with torch.no_grad():
                pred = other(x[test]).argmax(1).numpy()
            f1 = f1_score(target, pred, average="macro")
            report += f"Seed {seed}, accuracy = {(target == pred).mean():.4f}, macro-F1 = {f1:.4f}\n"
    (RESULTS / "metrics.txt").write_text(report, encoding="utf-8")
    print(report)
