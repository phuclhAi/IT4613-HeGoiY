"""
Chia tập train/val/test theo thời gian (leave-last-N-out per user) —
giao thức đánh giá chuẩn cho ranking trong recommender systems (dùng trong
NCF, SASRec,...), tránh data leakage từ tương lai vào quá khứ như khi split
ngẫu nhiên.

Với mỗi user (đã lọc >= 3 tương tác qua k-core ở bước preprocess):
- Tương tác cuối cùng (theo timestamp)      -> test
- Tương tác kế cuối                          -> validation
- Các tương tác còn lại                      -> train

Usage:
    python src/data/split.py --category All_Beauty
"""
import argparse
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd

PROCESSED_DIR = "data/processed"


def time_based_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df.sort_values(["user_idx", "timestamp"])

    df["rank_desc"] = df.groupby("user_idx").cumcount(ascending=False)

    test_df = df[df["rank_desc"] == 0]
    val_df = df[df["rank_desc"] == 1]
    train_df = df[df["rank_desc"] >= 2]

    return (
        train_df.drop(columns="rank_desc").reset_index(drop=True),
        val_df.drop(columns="rank_desc").reset_index(drop=True),
        test_df.drop(columns="rank_desc").reset_index(drop=True),
    )


def main():
    parser = argparse.ArgumentParser(description="Chia train/val/test theo thời gian")
    parser.add_argument("--category", type=str, default="Video_Games")
    args = parser.parse_args()

    in_path = os.path.join(PROCESSED_DIR, f"interactions_{args.category}.parquet")
    df = pd.read_parquet(in_path)

    train_df, val_df, test_df = time_based_split(df)

    print(f"Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

    train_users = set(train_df["user_idx"])
    val_only_users = set(val_df["user_idx"]) - train_users
    test_only_users = set(test_df["user_idx"]) - train_users
    if val_only_users:
        print(f"  Cảnh báo: {len(val_only_users)} user chỉ xuất hiện ở val (không có trong train)")
    if test_only_users:
        print(f"  Cảnh báo: {len(test_only_users)} user chỉ xuất hiện ở test (không có trong train)")

    train_df.to_parquet(os.path.join(PROCESSED_DIR, f"train_{args.category}.parquet"))
    val_df.to_parquet(os.path.join(PROCESSED_DIR, f"val_{args.category}.parquet"))
    test_df.to_parquet(os.path.join(PROCESSED_DIR, f"test_{args.category}.parquet"))
    print("Đã lưu train/val/test vào data/processed/")


if __name__ == "__main__":
    main()
