"""Text classification with a Hugging Face tokenizer and a model sized for another vocabulary.

The deliberate bug: the embedding table was built for a 10,000-token vocabulary, but the
``bert-base-uncased`` tokenizer produces ids up to 30,521. On CPU PyTorch would crash on the
first out-of-range id; on many accelerators the lookup silently reads garbage. Here the ids
are clamped into range to mimic that silent behavior, and DataGuard reports ``tokenizer`` on
the first batch, suggesting ``resize_token_embeddings``.

Needs ``pip install tokenizers`` (downloads the tokenizer once). Runs on CPU in under a
minute.
"""

from __future__ import annotations

import numpy as np
import torch
from tokenizers import Tokenizer
from torch import nn
from torch.utils.data import DataLoader

import dataguard as dg

TOPICS = {
    0: [
        "the match ended with a late goal",
        "the team won the championship final",
        "the coach praised the young striker",
        "fans celebrated the record victory",
    ],
    1: [
        "shares fell after the earnings report",
        "the central bank raised interest rates",
        "investors moved money into bonds",
        "the company announced a merger deal",
    ],
    2: [
        "the new phone has a faster processor",
        "researchers released an open source model",
        "the update fixes a security vulnerability",
        "engineers launched a cloud service",
    ],
}
MODEL_VOCAB = 10_000  # BUG: the tokenizer's vocabulary has 30,522 entries


def build_batches(tokenizer: Tokenizer, n: int = 1200) -> list[dict]:
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 3, n)
    texts = [" ".join(rng.choice(TOPICS[int(c)], 2)) + " today" for c in labels]
    enc = tokenizer.encode_batch(texts)
    ids = torch.tensor([e.ids for e in enc])
    mask = torch.tensor([e.attention_mask for e in enc])
    y = torch.tensor(labels)
    return [
        {"input_ids": ids[i : i + 32], "attention_mask": mask[i : i + 32], "labels": y[i : i + 32]}
        for i in range(0, n, 32)
    ]


class BagOfEmbeddings(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(MODEL_VOCAB, 64)
        self.out = nn.Linear(64, 3)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.emb(ids.clamp(max=MODEL_VOCAB - 1)) * mask[..., None]
        return self.out(h.sum(1) / mask.sum(1, keepdim=True).clamp(min=1))


def main() -> None:
    torch.manual_seed(0)
    tokenizer = Tokenizer.from_pretrained("bert-base-uncased")
    tokenizer.enable_padding(pad_id=0, pad_token="[PAD]", length=32)
    tokenizer.enable_truncation(32)
    batches = build_batches(tokenizer)
    model = BagOfEmbeddings()
    opt = torch.optim.Adam(model.parameters(), 1e-2)
    with dg.Session(mode="warn") as session:
        train = dg.watch(
            DataLoader(batches, batch_size=None, shuffle=True),
            role="train",
            vocab_size=MODEL_VOCAB,
            pad_id=0,
            num_classes=3,
        )
        for epoch in range(3):
            for batch in train:
                logits = model(batch["input_ids"], batch["attention_mask"])
                loss = nn.functional.cross_entropy(logits, batch["labels"])
                opt.zero_grad()
                loss.backward()
                opt.step()
            print(f"epoch {epoch}: loss {loss.item():.3f}")
    assert any(f.check_id == "tokenizer" for f in session.findings)


if __name__ == "__main__":
    main()
