import re
from collections import Counter
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence


ROOT = Path(__file__).resolve().parent
PAD, BOS, EOS, UNK = range(4)


def paragraphs(split):
    text = (ROOT / "texts" / f"{split}.txt").read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip()]


def split_tokens(line):
    return re.findall(r" ?\w+| ?[^\w\s]", " " + " ".join(line.split()))


class Vocabulary:
    def __init__(self, words):
        self.words = words
        self.ids = {word: i for i, word in enumerate(words)}

    @classmethod
    def from_text(cls, lines):
        counts = Counter(word for line in lines for word in split_tokens(line))
        words = sorted(word for word, count in counts.items() if count >= 2)
        return cls(["<pad>", "<bos>", "<eos>", "<unk>"] + words)

    def encode(self, line):
        return [self.ids.get(word, UNK) for word in split_tokens(line)]

    def decode(self, ids):
        return "".join(self.words[i] for i in ids if i > UNK)


def make_windows(lines, tokenizer, context):
    windows = []
    for line in lines:
        ids = [BOS, *tokenizer.encode(line), EOS]
        for start in range(0, len(ids) - 1, context):
            windows.append(torch.tensor(ids[start:start + context + 1]))
    return windows


def make_batch(windows):
    batch = pad_sequence(windows, batch_first=True, padding_value=PAD)
    return batch[:, :-1], batch[:, 1:]
