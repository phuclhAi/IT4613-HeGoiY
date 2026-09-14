"""
Sinh negative samples cho đánh giá theo giao thức leave-one-out (như paper NCF):
với mỗi tương tác dương trong tập test/val, sample N item mà user đó CHƯA từng
tương tác (ở cả train/val/test) để làm ứng viên âm. Khi đánh giá, mô hình xếp
hạng item dương giữa 1 + N ứng viên này -> tính Hit Ratio@K, NDCG@K, Recall@K.

Usage:
    python src/data/negative_sampling.py --category All_Beauty --num_negatives 99
"""
import argparse
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

PROCESSED_DIR = "data/processed"


def build_user_seen_items(*dfs: pd.DataFrame) -> dict[int, set]:
    seen = {}
    for df in dfs:
        for u, i in zip(df["user_idx"], df["item_idx"]):
            seen.setdefault(u, set()).add(i)
    return seen


def sample_negatives_for_split(
    split_df: pd.DataFrame,
    all_seen: dict[int, set],
    n_items: int,
    num_negatives: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    records = []
    for u, pos_item in zip(split_df["user_idx"], split_df["item_idx"]):
        seen = all_seen.get(u, set())
        negatives = []
        while len(negatives) < num_negatives:
            cand = rng.integers(0, n_items, size=num_negatives * 2)
            for c in cand:
                c = int(c)
                if c not in seen and c != pos_item and c not in negatives:
                    negatives.append(c)
                if len(negatives) >= num_negatives:
                    break
        records.append({"user_idx": u, "pos_item_idx": pos_item, "neg_item_idxs": negatives})
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description="Sinh negative samples cho đánh giá leave-one-out")
    parser.add_argument("--category", type=str, default="Video_Games")
    parser.add_argument("--num_negatives", type=int, default=99)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_df = pd.read_parquet(os.path.join(PROCESSED_DIR, f"train_{args.category}.parquet"))
    val_df = pd.read_parquet(os.path.join(PROCESSED_DIR, f"val_{args.category}.parquet"))
    test_df = pd.read_parquet(os.path.join(PROCESSED_DIR, f"test_{args.category}.parquet"))

    n_items = int(
        pd.concat([train_df["item_idx"], val_df["item_idx"], test_df["item_idx"]]).max() + 1
    )

    all_seen = build_user_seen_items(train_df, val_df, test_df)
    rng = np.random.default_rng(args.seed)

    for name, split_df in [("val", val_df), ("test", test_df)]:
        neg_df = sample_negatives_for_split(split_df, all_seen, n_items, args.num_negatives, rng)
        out_path = os.path.join(PROCESSED_DIR, f"{name}_negatives_{args.category}.parquet")
        neg_df.to_parquet(out_path)
        print(f"Đã lưu {len(neg_df):,} bộ negative samples ({name}) vào {out_path}")


if __name__ == "__main__":
    main()
