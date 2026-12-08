from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from pyhealth.models import BaseModel


class CodeAttention(BaseModel):
    def __init__(
        self,
        dataset,
        feature_keys: List[str],
        label_key: str,
        mode: str,
        embedding_dim: int = 128,
        num_layers: int = 1,
        num_heads: int = 4,
        dropout: float = 0.1,
        use_self_attn: bool = True,
        use_attn_pool: bool = True,
        use_class_weight: bool = False,
        pos_weight: float = None,
        max_codes: int = None,
        **kwargs
    ):
        super().__init__(dataset=dataset, feature_keys=feature_keys, label_key=label_key, mode=mode)
        self.use_self_attn = use_self_attn
        self.use_attn_pool = use_attn_pool
        self.max_codes = max_codes
        assert not use_class_weight or pos_weight is not None, "use_class_weight needs pos_weight"
        self.pos_weight = pos_weight if use_class_weight else None
        self.feat_tokenizers = self.get_feature_tokenizers()
        self.label_tokenizer = self.get_label_tokenizer()
        self.embeddings = self.get_embedding_layers(self.feat_tokenizers, embedding_dim)
        if use_self_attn:
            layer = nn.TransformerEncoderLayer(
                d_model=embedding_dim,
                nhead=num_heads,
                dim_feedforward=4 * embedding_dim,
                dropout=0.0,
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        if use_attn_pool:
            self.score = nn.Linear(embedding_dim, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(embedding_dim, self.get_output_size(self.label_tokenizer))

    def forward(self, **kwargs) -> Dict[str, torch.Tensor]:
        embs, pads = [], []
        for key in self.feature_keys:
            ids = self.feat_tokenizers[key].batch_encode_3d(kwargs[key])
            ids = torch.tensor(ids, dtype=torch.long, device=self.device).flatten(1)
            embs.append(self.embeddings[key](ids))
            pads.append(ids == 0)
        x = torch.cat(embs, dim=1)
        pad = torch.cat(pads, dim=1)
        order = pad.long().argsort(dim=1, stable=True)
        width = int((~pad).sum(dim=1).max())
        if self.max_codes:
            width = min(width, self.max_codes)
        order = order[:, :width]
        x = x.gather(1, order.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
        pad = pad.gather(1, order)
        if self.use_self_attn:
            x = self.encoder(x, src_key_padding_mask=pad)
        if self.use_attn_pool:
            scores = self.score(x).squeeze(-1).masked_fill(pad, float("-inf"))
            attn = torch.softmax(scores, dim=1)
        else:
            valid = (~pad).float()
            attn = valid / valid.sum(dim=1, keepdim=True)
        pooled = (attn.unsqueeze(-1) * x).sum(dim=1)
        logits = self.fc(self.dropout(pooled))
        y_true = self.prepare_labels(kwargs[self.label_key], self.label_tokenizer)
        if self.pos_weight is not None:
            loss = F.binary_cross_entropy_with_logits(
                logits, y_true, pos_weight=torch.tensor(self.pos_weight, device=self.device)
            )
        else:
            loss = self.get_loss_function()(logits, y_true)
        return {
            "loss": loss,
            "y_prob": self.prepare_y_prob(logits),
            "y_true": y_true,
            "logit": logits,
            "attn": attn,
        }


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
    for sa, ap, cw in itertools.product([True, False], repeat=3):
        torch.manual_seed(0)
        m = CodeAttention(ds, keys, "label", "binary", embedding_dim=16, num_heads=2,
                          use_self_attn=sa, use_attn_pool=ap, use_class_weight=cw, pos_weight=5.0)
        out = m(**batch)
        T = 7
        assert out["attn"].shape == (4, T)
        assert out["y_prob"].shape == (4, 1) and out["y_true"].shape == (4, 1) and out["logit"].shape == (4, 1)
        assert ((out["y_prob"] >= 0) & (out["y_prob"] <= 1)).all()
        assert torch.allclose(out["attn"].sum(1), torch.ones(4))
        lengths = [6, 4, 7, 3]
        for i, n in enumerate(lengths):
            assert (out["attn"][i, :n] > 0).all() and (out["attn"][i, n:] == 0).all()
        out["loss"].backward()
        print(f"self_attn={sa} attn_pool={ap} class_weight={cw} loss={out['loss'].item():.4f} ok")
    for i in range(4):
        one = {k: v[i:i + 1] for k, v in batch.items()}
        m.eval()
        with torch.no_grad():
            solo = m(**one)["y_prob"]
            both = m(**batch)["y_prob"][i]
        assert torch.allclose(solo[0], both, atol=1e-5)
    torch.manual_seed(0)
    a = CodeAttention(ds, keys, "label", "binary", embedding_dim=16, num_heads=2)
    torch.manual_seed(0)
    b = CodeAttention(ds, keys, "label", "binary", embedding_dim=16, num_heads=2, use_class_weight=True, pos_weight=5.0)
    a.eval(); b.eval()
    assert a(**batch)["loss"].item() != b(**batch)["loss"].item()
    c = CodeAttention(ds, keys, "label", "binary", embedding_dim=16, num_heads=2, max_codes=3)
    assert c(**batch)["attn"].shape == (4, 3)
    print("all checks passed")
