"""
Tiền xử lý dữ liệu tương tác Amazon Reviews:
- Chuẩn hóa cột (user_id, item_id, rating, timestamp)
- Lọc theo k-core (loại bỏ user/item quá ít tương tác) để giảm sparsity
- Ánh xạ user_id / item_id sang chỉ số nguyên liên tục (0..N-1)

Usage:
    python src/data/preprocess.py --category All_Beauty --min_interactions 5
"""
import argparse
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"


def load_raw_reviews(category: str) -> pd.DataFrame:
    path = os.path.join(RAW_DIR, f"reviews_{category}.parquet")
    df = pd.read_parquet(path, columns=["user_id", "parent_asin", "rating", "timestamp"])
    df = df.rename(columns={"parent_asin": "item_id"})
    df = df.drop_duplicates(subset=["user_id", "item_id", "timestamp"])
    return df


def k_core_filter(df: pd.DataFrame, min_interactions: int) -> pd.DataFrame:
    """Lặp lại việc loại bỏ user/item có số tương tác < min_interactions
    cho đến khi không còn thay đổi (đảm bảo mọi user/item còn lại đều đạt ngưỡng)."""
    while True:
        n_before = len(df)

        item_counts = df["item_id"].value_counts()
        df = df[df["item_id"].isin(item_counts[item_counts >= min_interactions].index)]

        user_counts = df["user_id"].value_counts()
        df = df[df["user_id"].isin(user_counts[user_counts >= min_interactions].index)]

        if len(df) == n_before:
            break
    return df


def map_ids(df: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    user_ids = sorted(df["user_id"].unique())
    item_ids = sorted(df["item_id"].unique())

    user2idx = {u: i for i, u in enumerate(user_ids)}
    item2idx = {it: i for i, it in enumerate(item_ids)}

    df = df.copy()
    df["user_idx"] = df["user_id"].map(user2idx)
    df["item_idx"] = df["item_id"].map(item2idx)

    return df, user2idx, item2idx


def main():
    parser = argparse.ArgumentParser(description="Tiền xử lý dữ liệu tương tác")
    parser.add_argument("--category", type=str, default="Video_Games")
    parser.add_argument(
        "--min_interactions",
        type=int,
        default=5,
        help="Ngưỡng k-core: user/item phải có >= ngưỡng này số tương tác",
    )
    args = parser.parse_args()

    os.makedirs(PROCESSED_DIR, exist_ok=True)

    print(f"Đang đọc dữ liệu thô cho category '{args.category}'...")
    df = load_raw_reviews(args.category)
    print(f"  Số tương tác ban đầu: {len(df):,}")
    print(f"  Số user: {df['user_id'].nunique():,} | Số item: {df['item_id'].nunique():,}")

    df = k_core_filter(df, args.min_interactions)
    print(f"Sau k-core filtering (min_interactions={args.min_interactions}):")
    print(f"  Số tương tác còn lại: {len(df):,}")
    print(f"  Số user: {df['user_id'].nunique():,} | Số item: {df['item_id'].nunique():,}")
    n_users, n_items = df["user_id"].nunique(), df["item_id"].nunique()
    sparsity = 1 - len(df) / (n_users * n_items)
    print(f"  Độ thưa (sparsity): {sparsity:.6f}")

    df, user2idx, item2idx = map_ids(df)
    df = df.sort_values(["user_idx", "timestamp"]).reset_index(drop=True)

    out_path = os.path.join(PROCESSED_DIR, f"interactions_{args.category}.parquet")
    df.to_parquet(out_path)
    print(f"Đã lưu tương tác đã xử lý vào {out_path}")

    with open(os.path.join(PROCESSED_DIR, f"user2idx_{args.category}.json"), "w") as f:
        json.dump(user2idx, f)
    with open(os.path.join(PROCESSED_DIR, f"item2idx_{args.category}.json"), "w") as f:
        json.dump(item2idx, f)
    print("Đã lưu ánh xạ user2idx / item2idx.")


if __name__ == "__main__":
    main()
