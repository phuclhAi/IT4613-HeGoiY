"""Baseline đơn giản nhất: gợi ý theo độ phổ biến toàn cục (không cá nhân hóa)."""
import numpy as np
import pandas as pd


class PopularityRecommender:
    def __init__(self):
        self.item_scores: np.ndarray | None = None

    def fit(self, train_df: pd.DataFrame, n_items: int) -> "PopularityRecommender":
        counts = train_df["item_idx"].value_counts()
        self.item_scores = np.zeros(n_items, dtype=float)
        self.item_scores[counts.index.to_numpy()] = counts.to_numpy()
        return self

    def score_batch(self, users: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        # Không cá nhân hóa: điểm chỉ phụ thuộc item, giống nhau cho mọi user
        return self.item_scores[candidates]
