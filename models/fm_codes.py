from typing import Dict, List

import torch
import torch.nn as nn
from pyhealth.models import BaseModel


ORDER = ["drugs", "procedures", "conditions"]


class FMCodes(BaseModel):
    def __init__(
        self,
        dataset,
        feature_keys: List[str],
        label_key: str,
        mode: str,
        embedding_dim: int = 64,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        use_interactions: bool = True,
        use_counts: bool = True,
        **kwargs
    ):
        super().__init__(dataset=dataset, feature_keys=feature_keys, label_key=label_key, mode=mode)
        self.use_interactions = use_interactions
        self.use_counts = use_counts
        self.feat_tokenizers = self.get_feature_tokenizers()
        self.label_tokenizer = self.get_label_tokenizer()
        self.embeddings = self.get_embedding_layers(self.feat_tokenizers, embedding_dim)
        width = embedding_dim * (3 + use_interactions) + 3 * use_counts
        self.mlp = nn.Sequential(
            nn.Linear(width, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.get_output_size(self.label_tokenizer)),
        )

    def forward(self, **kwargs) -> Dict[str, torch.Tensor]:
        sums, counts = [], []
        total, sq = 0, 0
        for key in sorted(self.feature_keys, key=ORDER.index):
            ids = self.feat_tokenizers[key].batch_encode_3d(kwargs[key])
            ids = torch.tensor(ids, dtype=torch.long, device=self.device).flatten(1)
            valid = (ids != 0).unsqueeze(-1).float()
            e = self.embeddings[key](ids) * valid
            sums.append(e.sum(1))
            counts.append(valid.sum((1, 2)))
            sq = sq + (e * e).sum(1)
            total = total + sums[-1]
        feats = list(sums)
        if self.use_interactions:
            feats.append(0.5 * (total * total - sq))
        if self.use_counts:
            feats.append(torch.stack(counts, dim=1).log1p())
        logits = self.mlp(torch.cat(feats, dim=1))
        y_true = self.prepare_labels(kwargs[self.label_key], self.label_tokenizer)
        loss = self.get_loss_function()(logits, y_true)
        return {"loss": loss, "y_prob": self.prepare_y_prob(logits), "y_true": y_true, "logit": logits}


if __name__ == "__main__":
    import itertools

    from pyhealth.datasets import SampleEHRDataset, get_dataloader

    samples = [
        {"patient_id": f"p{i}", "visit_id": f"v{i}", "conditions": [c], "procedures": [p], "drugs": [d], "label": i % 2}
        for i, (c, p, d) in enumerate([
            (["c1", "c2", "c3"], ["p1"], ["d1", "d2"]),
            (["c1"], ["p1", "p2"], ["d3"]),
            (["c2", "c4"], ["p2"], ["d1", "d2", "d3", "d4"]),
            (["c3"], ["p3"], ["d1"]),
        ])
    ]
    ds = SampleEHRDataset(samples=samples, dataset_name="tiny")
    batch = next(iter(get_dataloader(ds, batch_size=4, shuffle=False)))
    keys = ["conditions", "procedures", "drugs"]
    for ui, uc in itertools.product([True, False], repeat=2):
        m = FMCodes(ds, keys, "label", "binary", embedding_dim=16, hidden_dim=8, use_interactions=ui, use_counts=uc)
        out = m(**batch)
        assert out["y_prob"].shape == (4, 1) and out["y_true"].shape == (4, 1) and out["logit"].shape == (4, 1)
        assert ((out["y_prob"] >= 0) & (out["y_prob"] <= 1)).all()
        out["loss"].backward()
        print(f"interactions={ui} counts={uc} loss={out['loss'].item():.4f} ok")

    m = FMCodes(ds, keys, "label", "binary", embedding_dim=16, hidden_dim=8, use_counts=False).eval()
    captured = {}
    m.mlp.register_forward_pre_hook(lambda mod, i: captured.update(x=i[0]))
    m(**batch)
    x = captured["x"]
    codes = [("conditions", ["c1", "c2", "c3"]), ("procedures", ["p1"]), ("drugs", ["d1", "d2"])]
    vecs = []
    for k, toks in codes:
        ids = torch.tensor(m.feat_tokenizers[k].convert_tokens_to_indices(toks))
        vecs += list(m.embeddings[k](ids))
    brute = sum(vecs[i] * vecs[j] for i in range(len(vecs)) for j in range(i + 1, len(vecs)))
    assert torch.allclose(x[0, 48:], brute, atol=1e-5)

    m = FMCodes(ds, keys, "label", "binary", embedding_dim=16, hidden_dim=8).eval()
    with torch.no_grad():
        both = m(**batch)["logit"]
        for i in range(4):
            solo = m(**{k: v[i:i + 1] for k, v in batch.items()})["logit"]
            assert torch.allclose(solo[0], both[i], atol=1e-5)
    print("all checks passed")
