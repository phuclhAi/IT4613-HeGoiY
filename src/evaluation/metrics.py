"""
Độ đo đánh giá ranking cho giao thức leave-one-out (1 positive + N negatives
mỗi user) — chuẩn dùng trong paper NCF và các baseline RecSys implicit feedback.

Với 1 positive item duy nhất mỗi user, Recall@K trùng với Hit Ratio@K
(recall = số hit / số item liên quan = hit / 1). Ta vẫn tách riêng hai hàm để
đặt tên đúng ngữ nghĩa khi báo cáo, và NDCG@K để phân biệt thứ hạng bên trong
top-K (Hit Ratio/Recall không phân biệt vị trí #1 hay #K).
"""
import numpy as np


def rank_of_positive(scores_row: np.ndarray) -> int:
    """scores_row: mảng điểm số của [positive_item] + [negative_items,...]
    (positive luôn ở vị trí 0 trước khi xếp hạng).
    Trả về rank (0-indexed) của positive item sau khi sắp xếp giảm dần theo score."""
    order = np.argsort(-scores_row, kind="stable")
    return int(np.where(order == 0)[0][0])


def hit_ratio_at_k(rank: int, k: int) -> float:
    return 1.0 if rank < k else 0.0


def recall_at_k(rank: int, k: int) -> float:
    # Tương đương Hit Ratio@K trong giao thức leave-one-out (1 positive/user)
    return 1.0 if rank < k else 0.0


def ndcg_at_k(rank: int, k: int) -> float:
    if rank < k:
        return 1.0 / np.log2(rank + 2)  # rank 0-indexed -> log2(2) = 1 khi rank=0
    return 0.0


def compute_metrics_for_ranks(ranks: np.ndarray, ks=(5, 10, 20)) -> dict:
    results = {}
    for k in ks:
        hits = (ranks < k).astype(float)
        ndcgs = np.where(ranks < k, 1.0 / np.log2(ranks + 2), 0.0)
        results[f"HR@{k}"] = float(hits.mean())
        results[f"Recall@{k}"] = float(hits.mean())
        results[f"NDCG@{k}"] = float(ndcgs.mean())
    return results
