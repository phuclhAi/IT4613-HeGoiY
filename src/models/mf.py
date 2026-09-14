"""
Hai baseline lọc cộng tác dựa trên implicit feedback, dùng thư viện `implicit`:
- Weighted Matrix Factorization (ALS) — tối ưu theo Hu et al. 2008
- Bayesian Personalized Ranking (BPR) — tối ưu theo Rendle et al. 2009

Đây chính là 2 phương pháp được so sánh trong đề cương môn học (implicit
feedback: weighted MF vs BPR) — dùng làm baseline vừa hợp lý về mặt kỹ thuật,
vừa có sẵn nội dung phân tích lý thuyết cho báo cáo.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from implicit.als import AlternatingLeastSquares
from implicit.bpr import BayesianPersonalizedRanking


def build_user_item_matrix(train_df: pd.DataFrame, n_users: int, n_items: int) -> sp.csr_matrix:
    data = np.ones(len(train_df), dtype=np.float32)
    return sp.csr_matrix(
        (data, (train_df["user_idx"].to_numpy(), train_df["item_idx"].to_numpy())),
        shape=(n_users, n_items),
    )


class ALSRecommender:
    """Weighted Matrix Factorization qua Alternating Least Squares."""

    def __init__(self, factors: int = 64, regularization: float = 0.01, iterations: int = 20):
        self.model = AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            iterations=iterations,
            random_state=42,
        )

    def fit(self, user_item_matrix: sp.csr_matrix) -> "ALSRecommender":
        self.model.fit(user_item_matrix, show_progress=False)
        return self

    def score_batch(self, users: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        user_vecs = self.model.user_factors[users]  # (n, factors)
        item_vecs = self.model.item_factors[candidates]  # (n, 1+num_neg, factors)
        return np.einsum("nf,nkf->nk", user_vecs, item_vecs)


class BPRRecommender:
    """Bayesian Personalized Ranking."""

    def __init__(self, factors: int = 64, learning_rate: float = 0.01, regularization: float = 0.01, iterations: int = 100):
        self.model = BayesianPersonalizedRanking(
            factors=factors,
            learning_rate=learning_rate,
            regularization=regularization,
            iterations=iterations,
            random_state=42,
        )

    def fit(self, user_item_matrix: sp.csr_matrix) -> "BPRRecommender":
        self.model.fit(user_item_matrix, show_progress=False)
        return self

    def score_batch(self, users: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        user_vecs = self.model.user_factors[users]
        item_vecs = self.model.item_factors[candidates]
        return np.einsum("nf,nkf->nk", user_vecs, item_vecs)
