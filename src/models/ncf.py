"""
NeuMF (Neural Matrix Factorization) — He et al., 2017, "Neural Collaborative
Filtering". Kết hợp 2 nhánh:
- GMF (Generalized Matrix Factorization): tích Hadamard của user/item embedding
- MLP: nối user/item embedding rồi qua các tầng fully-connected dạng tháp

Hai nhánh được nối lại và đưa qua 1 lớp Linear cuối để ra logit (dùng
BCEWithLogitsLoss khi huấn luyện, sigmoid ngầm định khi so sánh thứ hạng).
"""
import torch
import torch.nn as nn


class NeuMF(nn.Module):
    def __init__(
        self,
        n_users: int,
        n_items: int,
        mf_dim: int = 32,
        mlp_layers: tuple[int, ...] = (64, 32, 16, 8),
    ):
        super().__init__()

        self.user_gmf = nn.Embedding(n_users, mf_dim)
        self.item_gmf = nn.Embedding(n_items, mf_dim)

        mlp_embed_dim = mlp_layers[0] // 2
        self.user_mlp = nn.Embedding(n_users, mlp_embed_dim)
        self.item_mlp = nn.Embedding(n_items, mlp_embed_dim)

        mlp_modules = []
        for in_dim, out_dim in zip(mlp_layers[:-1], mlp_layers[1:]):
            mlp_modules.append(nn.Linear(in_dim, out_dim))
            mlp_modules.append(nn.ReLU())
        self.mlp = nn.Sequential(*mlp_modules)

        self.predict = nn.Linear(mf_dim + mlp_layers[-1], 1)

        self._init_weights()

    def _init_weights(self):
        for emb in (self.user_gmf, self.item_gmf, self.user_mlp, self.item_mlp):
            nn.init.normal_(emb.weight, std=0.01)
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(self.predict.weight)
        nn.init.zeros_(self.predict.bias)

    def forward(self, user: torch.Tensor, item: torch.Tensor) -> torch.Tensor:
        gmf_out = self.user_gmf(user) * self.item_gmf(item)

        mlp_in = torch.cat([self.user_mlp(user), self.item_mlp(item)], dim=-1)
        mlp_out = self.mlp(mlp_in)

        concat = torch.cat([gmf_out, mlp_out], dim=-1)
        logits = self.predict(concat).squeeze(-1)
        return logits
