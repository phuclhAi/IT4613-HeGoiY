"""
HybridNeuMF: mở rộng NeuMF (Giai đoạn 3) bằng cách bổ sung content embedding
(Sentence-BERT, tính sẵn và đóng băng — frozen buffer) vào nhánh MLP thông
qua một lớp projection có thể học được.

Ý tưởng: nhánh GMF giữ nguyên thuần ID-embedding (tín hiệu collaborative
"sạch"), còn nhánh MLP được bổ sung content feature — giúp mô hình vẫn có
tín hiệu hợp lý để xếp hạng ngay cả khi ID-embedding của một item gần như
chưa được huấn luyện (item mới / cold-start), vì content_proj không phụ
thuộc vào số lượt tương tác của item đó.

Tham số `use_content=False` (khi gọi forward) dùng để dựng biến thể ablation:
giữ nguyên kiến trúc/số tham số nhưng thay content embedding bằng vector 0,
từ đó cô lập đúng đóng góp của tín hiệu content (không phải do tăng capacity).
"""
import numpy as np
import torch
import torch.nn as nn


class HybridNeuMF(nn.Module):
    def __init__(
        self,
        n_users: int,
        n_items: int,
        content_emb: np.ndarray,
        mf_dim: int = 32,
        mlp_id_dim: int = 32,
        mlp_layers: tuple[int, ...] = (32, 16, 8),
        content_proj_dim: int = 16,
    ):
        super().__init__()

        self.user_gmf = nn.Embedding(n_users, mf_dim)
        self.item_gmf = nn.Embedding(n_items, mf_dim)

        self.user_mlp = nn.Embedding(n_users, mlp_id_dim)
        self.item_mlp = nn.Embedding(n_items, mlp_id_dim)

        content_dim = content_emb.shape[1]
        self.register_buffer("content_emb", torch.tensor(content_emb, dtype=torch.float32))
        self.content_proj = nn.Sequential(
            nn.Linear(content_dim, content_proj_dim),
            nn.ReLU(),
        )

        mlp_input_dim = 2 * mlp_id_dim + content_proj_dim
        mlp_modules = []
        prev_dim = mlp_input_dim
        for out_dim in mlp_layers:
            mlp_modules.append(nn.Linear(prev_dim, out_dim))
            mlp_modules.append(nn.ReLU())
            prev_dim = out_dim
        self.mlp = nn.Sequential(*mlp_modules)

        self.predict = nn.Linear(mf_dim + mlp_layers[-1], 1)

        self._init_weights()

    def _init_weights(self):
        for emb in (self.user_gmf, self.item_gmf, self.user_mlp, self.item_mlp):
            nn.init.normal_(emb.weight, std=0.01)
        for module in (*self.content_proj, *self.mlp):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.xavier_uniform_(self.predict.weight)
        nn.init.zeros_(self.predict.bias)

    def forward(self, user: torch.Tensor, item: torch.Tensor, use_content: bool = True) -> torch.Tensor:
        gmf_out = self.user_gmf(user) * self.item_gmf(item)

        if use_content:
            item_content = self.content_proj(self.content_emb[item])
        else:
            item_content = torch.zeros(
                item.shape[0], self.content_proj[0].out_features, device=item.device
            )

        mlp_in = torch.cat([self.user_mlp(user), self.item_mlp(item), item_content], dim=-1)
        mlp_out = self.mlp(mlp_in)

        concat = torch.cat([gmf_out, mlp_out], dim=-1)
        logits = self.predict(concat).squeeze(-1)
        return logits
