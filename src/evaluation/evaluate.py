"""
Vòng lặp đánh giá dùng chung cho mọi model: nhận vào một hàm chấm điểm theo
batch, tập eval (val/test) và bộ negative samples tương ứng, trả về
Hit Ratio@K / Recall@K / NDCG@K trung bình trên toàn bộ user.
"""
from typing import Callable

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_metrics_for_ranks

# score_batch_fn(users: (n,) int array, candidates: (n, 1+num_neg) int array)
#   -> scores: (n, 1+num_neg) float array (cột 0 luôn ứng với positive item)
ScoreBatchFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


def evaluate_model(
    score_batch_fn: ScoreBatchFn,
    negatives_df: pd.DataFrame,
    ks=(5, 10, 20),
    batch_size: int = 4096,
) -> dict:
    users = negatives_df["user_idx"].to_numpy()
    pos_items = negatives_df["pos_item_idx"].to_numpy()
    neg_items = np.stack(negatives_df["neg_item_idxs"].to_numpy())  # (n, num_neg)

    candidates = np.concatenate([pos_items[:, None], neg_items], axis=1)  # (n, 1+num_neg)

    all_ranks = np.empty(len(users), dtype=int)
    for start in range(0, len(users), batch_size):
        end = start + batch_size
        batch_users = users[start:end]
        batch_candidates = candidates[start:end]

        scores = score_batch_fn(batch_users, batch_candidates)  # (b, 1+num_neg)
        order = np.argsort(-scores, axis=1, kind="stable")
        ranks = np.argmax(order == 0, axis=1)  # vị trí của cột 0 (positive) sau khi sort
        all_ranks[start:end] = ranks

    return compute_metrics_for_ranks(all_ranks, ks=ks)
