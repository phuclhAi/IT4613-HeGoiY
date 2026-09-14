"""
Phân tích diversity / catalog coverage của top-K gợi ý — bổ sung cho các độ đo
accuracy (HR/NDCG) đã có, trả lời câu hỏi: mô hình có chỉ lặp lại gợi ý các
sản phẩm hot (filter bubble / popularity bias) hay khai thác được cả long-tail?

Độ đo:
- Catalog coverage@K: tỉ lệ item khác nhau từng xuất hiện trong top-K của ít
  nhất 1 user, trên tổng số item trong catalog.
- Avg popularity percentile: vị trí trung bình (theo % catalog, 0 = phổ biến
  nhất) của các item được gợi ý — percentile càng cao nghĩa là mô hình gợi ý
  nhiều sản phẩm long-tail hơn.

Usage:
    python -m src.evaluate_diversity --category Video_Games --n_sample_users 1000
"""
import argparse
import json
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from implicit.als import AlternatingLeastSquares

from src.models.hybrid_ncf import HybridNeuMF
from src.models.mf import build_user_item_matrix
from src.models.ncf import NeuMF

PROCESSED_DIR = "data/processed"
REPORTS_DIR = "reports"
CHECKPOINT_DIR = "checkpoints"


def topk_exclude_seen(scores: np.ndarray, seen_items: set, k: int) -> np.ndarray:
    if seen_items:
        scores = scores.copy()
        scores[list(seen_items)] = -np.inf
    return np.argpartition(-scores, k)[:k]


def score_all_items_torch(model, user: int, n_items: int, device, use_content: bool | None = None) -> np.ndarray:
    chunk = 8192
    scores = np.empty(n_items, dtype=np.float32)
    for start in range(0, n_items, chunk):
        end = min(start + chunk, n_items)
        items = torch.arange(start, end, dtype=torch.long, device=device)
        users = torch.full((end - start,), user, dtype=torch.long, device=device)
        with torch.no_grad():
            if use_content is None:
                out = model(users, items)
            else:
                out = model(users, items, use_content=use_content)
        scores[start:end] = out.cpu().numpy()
    return scores


def main():
    parser = argparse.ArgumentParser(description="Đánh giá diversity/coverage của top-K gợi ý")
    parser.add_argument("--category", type=str, default="Video_Games")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--n_sample_users", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cpu")

    train_df = pd.read_parquet(os.path.join(PROCESSED_DIR, f"train_{args.category}.parquet"))
    content_emb = np.load(os.path.join(PROCESSED_DIR, f"item_content_emb_{args.category}.npy"))

    with open(os.path.join(PROCESSED_DIR, f"user2idx_{args.category}.json"), encoding="utf-8") as f:
        n_users = len(json.load(f))
    with open(os.path.join(PROCESSED_DIR, f"item2idx_{args.category}.json"), encoding="utf-8") as f:
        n_items = len(json.load(f))

    item_counts = train_df["item_idx"].value_counts()
    pop_scores = np.zeros(n_items)
    pop_scores[item_counts.index.to_numpy()] = item_counts.to_numpy()
    popularity_rank = (-pop_scores).argsort().argsort()  # rank 0 = phổ biến nhất

    user_seen = train_df.groupby("user_idx")["item_idx"].apply(set).to_dict()

    rng = np.random.default_rng(args.seed)
    sample_users = rng.choice(n_users, size=min(args.n_sample_users, n_users), replace=False)

    print("Đang huấn luyện lại ALS để lấy user/item factors...")
    user_item_matrix = build_user_item_matrix(train_df, n_users, n_items)
    als = AlternatingLeastSquares(factors=64, regularization=0.01, iterations=20, random_state=42)
    als.fit(user_item_matrix, show_progress=False)

    print("Đang load NeuMF và Hybrid checkpoint...")
    ncf = NeuMF(n_users, n_items, mf_dim=32).to(device)
    ncf.load_state_dict(torch.load(os.path.join(CHECKPOINT_DIR, f"ncf_{args.category}.pt")))
    ncf.eval()

    hybrid = HybridNeuMF(n_users, n_items, content_emb, mf_dim=32).to(device)
    hybrid.load_state_dict(torch.load(os.path.join(CHECKPOINT_DIR, f"hybrid_{args.category}.pt")))
    hybrid.eval()

    models = {
        "Popularity": lambda u: pop_scores.copy(),
        "ALS (WMF)": lambda u: als.item_factors @ als.user_factors[u],
        "NeuMF": lambda u: score_all_items_torch(ncf, u, n_items, device),
        "Hybrid (+content)": lambda u: score_all_items_torch(hybrid, u, n_items, device, use_content=True),
    }

    results = []
    for name, score_fn in models.items():
        print(f"Đang tính top-{args.k} cho {len(sample_users)} user với model '{name}'...")
        recommended_items = set()
        percentile_sum = 0.0
        n = 0
        for u in sample_users:
            scores = score_fn(int(u))
            seen = user_seen.get(int(u), set())
            topk = topk_exclude_seen(scores, seen, args.k)
            recommended_items.update(topk.tolist())
            percentile_sum += popularity_rank[topk].mean() / n_items
            n += 1

        coverage = len(recommended_items) / n_items
        avg_percentile = percentile_sum / n
        results.append(
            {
                "model": name,
                f"catalog_coverage@{args.k}": coverage,
                "avg_popularity_percentile": avg_percentile,
                "n_distinct_items_recommended": len(recommended_items),
            }
        )
        print(f"  -> coverage={coverage:.4f}, avg_popularity_percentile={avg_percentile:.4f}")

    result_df = pd.DataFrame(results).set_index("model")
    print("\n=== Kết quả diversity/coverage ===")
    print(result_df.round(4).to_string())

    os.makedirs(REPORTS_DIR, exist_ok=True)
    out_path = os.path.join(REPORTS_DIR, f"diversity_results_{args.category}.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# Diversity / Catalog Coverage — {args.category}\n\n")
        f.write(f"n_sample_users={len(sample_users)}, k={args.k}, n_items={n_items:,}\n\n")
        f.write(result_df.round(4).to_markdown())
        f.write("\n\n")
        f.write(
            "`avg_popularity_percentile` = vị trí trung bình (0=phổ biến nhất, "
            "1=ít phổ biến nhất) của các item được gợi ý theo độ phổ biến trong "
            "train — càng cao nghĩa là mô hình khai thác long-tail tốt hơn, "
            "càng thấp nghĩa là thiên về gợi ý sản phẩm hot (popularity bias).\n"
        )
    print(f"\nĐã lưu kết quả vào {out_path}")


if __name__ == "__main__":
    main()
