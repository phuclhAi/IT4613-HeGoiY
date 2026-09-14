"""
Huấn luyện và so sánh các baseline: Popularity, ALS (Weighted MF), BPR.
Đánh giá trên tập test bằng giao thức leave-one-out (Hit Ratio@K, Recall@K, NDCG@K).

Usage (chạy từ thư mục btl/, dùng -m để import package src.* đúng cách):
    python -m src.train_baselines --category Video_Games
"""
import argparse
import json
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # tránh warning + tranh chấp luồng của OpenBLAS

sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd

from src.evaluation.evaluate import evaluate_model
from src.models.mf import ALSRecommender, BPRRecommender, build_user_item_matrix
from src.models.popularity import PopularityRecommender

PROCESSED_DIR = "data/processed"
REPORTS_DIR = "reports"


def load_data(category: str):
    train_df = pd.read_parquet(os.path.join(PROCESSED_DIR, f"train_{category}.parquet"))
    test_negatives = pd.read_parquet(os.path.join(PROCESSED_DIR, f"test_negatives_{category}.parquet"))

    with open(os.path.join(PROCESSED_DIR, f"user2idx_{category}.json"), encoding="utf-8") as f:
        n_users = len(json.load(f))
    with open(os.path.join(PROCESSED_DIR, f"item2idx_{category}.json"), encoding="utf-8") as f:
        n_items = len(json.load(f))

    return train_df, test_negatives, n_users, n_items


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện và so sánh baseline recommenders")
    parser.add_argument("--category", type=str, default="Video_Games")
    parser.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20])
    args = parser.parse_args()

    train_df, test_negatives, n_users, n_items = load_data(args.category)
    print(f"n_users={n_users:,} | n_items={n_items:,} | train interactions={len(train_df):,}")

    user_item_matrix = build_user_item_matrix(train_df, n_users, n_items)

    results = {}

    print("\n[1/3] Popularity baseline...")
    pop_model = PopularityRecommender().fit(train_df, n_items)
    results["Popularity"] = evaluate_model(pop_model.score_batch, test_negatives, ks=args.ks)

    print("[2/3] ALS (Weighted Matrix Factorization)...")
    als_model = ALSRecommender(factors=64, regularization=0.01, iterations=20).fit(user_item_matrix)
    results["ALS (WMF)"] = evaluate_model(als_model.score_batch, test_negatives, ks=args.ks)

    print("[3/3] BPR (Bayesian Personalized Ranking)...")
    bpr_model = BPRRecommender(factors=64, iterations=100).fit(user_item_matrix)
    results["BPR"] = evaluate_model(bpr_model.score_batch, test_negatives, ks=args.ks)

    result_df = pd.DataFrame(results).T
    result_df = result_df[[f"{m}@{k}" for k in args.ks for m in ("HR", "NDCG")]]

    print("\n=== Kết quả trên tập test ===")
    print(result_df.round(4).to_string())

    os.makedirs(REPORTS_DIR, exist_ok=True)
    out_path = os.path.join(REPORTS_DIR, f"baseline_results_{args.category}.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# Kết quả baseline — {args.category}\n\n")
        f.write(f"n_users={n_users:,}, n_items={n_items:,}, train interactions={len(train_df):,}\n\n")
        f.write(result_df.round(4).to_markdown())
        f.write("\n")
    print(f"\nĐã lưu bảng kết quả vào {out_path}")


if __name__ == "__main__":
    main()
