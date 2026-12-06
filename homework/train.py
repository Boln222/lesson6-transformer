import csv
import subprocess
import sys

import torch
from torch import nn
from torch.utils.data import DataLoader

from data import PAD, ROOT, UNK, Vocabulary, make_batch, make_windows, paragraphs
from model import GeneratorTransformer


def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    loss_sum = count = correct = known_count = 0
    criterion = nn.CrossEntropyLoss(ignore_index=PAD, reduction="sum")
    with torch.set_grad_enabled(model.training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits.transpose(1, 2), y)
            tokens = (y != PAD).sum().item()
            if optimizer is not None:
                optimizer.zero_grad()
                (loss / tokens).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            loss_sum += loss.item()
            count += tokens
            known = (y != PAD) & (y != UNK)
            correct += ((logits.detach().argmax(-1) == y) & known).sum().item()
            known_count += known.sum().item()
    return loss_sum / count, correct / max(known_count, 1)


def train():
    torch.manual_seed(42)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    lines = paragraphs("train")
    tokenizer = Vocabulary.from_text(lines)
    config = dict(vocab_size=len(tokenizer.words), context=128, width=96, heads=4, depth=2)
    model = GeneratorTransformer(**config).to(device)
    train_set = make_windows(lines, tokenizer, model.context)
    val_set = make_windows(paragraphs("val"), tokenizer, model.context)
    train_loader = DataLoader(train_set, batch_size=4, shuffle=True, collate_fn=make_batch)
    val_loader = DataLoader(val_set, batch_size=4, collate_fn=make_batch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0006)
    history = []
    best = float("inf")
    for epoch in range(1, 5):
        train_loss, train_acc = run_epoch(model, train_loader, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, device)
        history.append((epoch, train_loss, val_loss, train_acc, val_acc))
        print(f"Эпоха {epoch}: train {train_loss:.3f}, val {val_loss:.3f}", flush=True)
        if val_loss < best:
            best = val_loss
            torch.save({"config": config, "model": model.state_dict(),
                        "words": tokenizer.words, "epoch": epoch},
                       out / "generator.pt")
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("epoch", "train_loss", "val_loss", "train_known_accuracy", "val_known_accuracy"))
        writer.writerows(history)
    subprocess.run([sys.executable, str(ROOT / "plot.py")], check=True)


if __name__ == "__main__":
    train()
