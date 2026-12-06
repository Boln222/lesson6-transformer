import argparse

import torch

from data import ROOT, Vocabulary
from model import GeneratorTransformer


def chat():
    parser = argparse.ArgumentParser(description="Продолжение текста")
    parser.add_argument("--prompt", help="начало текста для одного запуска")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--tokens", type=int, default=40)
    parser.add_argument("--beam", type=int, default=0, help="число вариантов при поиске")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    out = ROOT / "results"
    saved = torch.load(out / "generator.pt", map_location="cpu", weights_only=True)
    tokenizer = Vocabulary(saved["words"])
    model = GeneratorTransformer(**saved["config"])
    model.load_state_dict(saved["model"])
    if args.seed is not None:
        torch.manual_seed(args.seed)
    while True:
        prompt = args.prompt
        if prompt is None:
            try:
                prompt = input("Начало текста (quit для выхода): ")
            except EOFError:
                break
            if prompt.strip().lower() == "quit":
                break
        result = model.generate(prompt, tokenizer, args.tokens, args.temperature, args.beam)
        print(result)
        if args.prompt is not None:
            break


if __name__ == "__main__":
    chat()
