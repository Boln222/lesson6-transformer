import torch
from torch import nn

from data import BOS, EOS, PAD, UNK


class DecoderBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, heads, dropout=0.1, batch_first=True)
        self.feedforward = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                         nn.Linear(4 * width, width), nn.Dropout(0.1))
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)

    def forward(self, x, mask):
        h = self.norm1(x)
        change, _ = self.attention(h, h, h, attn_mask=mask, need_weights=False)
        x = x + change
        return x + self.feedforward(self.norm2(x))


class GeneratorTransformer(nn.Module):
    def __init__(self, vocab_size, context=128, width=96, heads=4, depth=2):
        super().__init__()
        self.context = context
        self.tokens = nn.Embedding(vocab_size, width, padding_idx=PAD)
        self.positions = nn.Embedding(context, width)
        nn.init.normal_(self.positions.weight, std=0.02)
        self.blocks = nn.ModuleList(DecoderBlock(width, heads) for _ in range(depth))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, vocab_size))
        self.register_buffer("mask", torch.ones(context, context, dtype=torch.bool).triu(1))

    def forward(self, ids):
        length = ids.size(1)
        positions = torch.arange(length, device=ids.device)
        x = self.tokens(ids) + self.positions(positions)
        for block in self.blocks:
            x = block(x, self.mask[:length, :length])
        return self.output(x)

    def next_logits(self, ids):
        window = torch.tensor([ids[-self.context:]], device=self.mask.device)
        logits = self(window)[0, -1].clone()
        logits[[PAD, BOS, UNK]] = -torch.inf
        return logits

    @torch.inference_mode()
    def generate(self, prompt, tokenizer, max_tokens=40, temperature=0.8, beam_width=0):
        if temperature <= 0 or max_tokens < 0 or beam_width < 0:
            raise ValueError("Проверьте температуру, длину и ширину поиска.")
        self.eval()
        prefix = [BOS, *tokenizer.encode(prompt)]
        if beam_width:
            added = self.beam_search(prefix, max_tokens, beam_width)
        else:
            added = []
            for _ in range(max_tokens):
                logits = self.next_logits(prefix + added) / temperature
                scores, ids = logits.topk(min(30, len(logits) - 3))
                choice = torch.multinomial(scores.softmax(dim=-1), 1).item()
                token = ids[choice].item()
                if token == EOS:
                    break
                added.append(token)
        ending = tokenizer.decode(added)
        if not prompt or prompt[-1].isspace():
            ending = ending.lstrip()
        return prompt + ending

    def beam_search(self, prefix, max_tokens, width):
        beams = [([], 0.0)]
        for _ in range(max_tokens):
            candidates = []
            for tokens, score in beams:
                if tokens and tokens[-1] == EOS:
                    candidates.append((tokens, score))
                    continue
                log_probs = self.next_logits(prefix + tokens).log_softmax(dim=-1)
                for a, b, c in zip(tokens, tokens[1:], tokens[2:]):
                    if [a, b] == tokens[-2:]:
                        log_probs[c] = -torch.inf
                values, indices = log_probs.topk(min(width, len(log_probs) - 3))
                for value, token in zip(values.tolist(), indices.tolist()):
                    candidates.append((tokens + [token], score + value))
            beams = sorted(candidates, key=beam_score, reverse=True)[:width]
            if all(tokens[-1] == EOS for tokens, _ in beams):
                break
        return beams[0][0]


def beam_score(candidate):
    tokens, score = candidate
    return score / len(tokens) ** 0.7
