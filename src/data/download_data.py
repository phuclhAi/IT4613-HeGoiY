"""
Tải dữ liệu Amazon Reviews 2023 (McAuley-Lab) cho một category cụ thể.

Dataset gồm 2 phần cho mỗi category:
- raw_review_<Category>: review/interaction (user_id, parent_asin, rating, timestamp, text,...)
- raw_meta_<Category>: metadata sản phẩm (title, description, features, images, price, categories,...)

Usage:
    python src/data/download_data.py --category All_Beauty
    python src/data/download_data.py --category Video_Games --max_reviews 200000
"""
import argparse
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

from datasets import load_dataset

DATASET_NAME = "McAuley-Lab/Amazon-Reviews-2023"


def download_category(category: str, out_dir: str, max_reviews: int | None = None) -> None:
    os.makedirs(out_dir, exist_ok=True)

    print(f"[1/2] Đang tải reviews cho category '{category}'...")
    reviews = load_dataset(
        DATASET_NAME,
        f"raw_review_{category}",
        trust_remote_code=True,
        split="full",
    )
    if max_reviews is not None and len(reviews) > max_reviews:
        reviews = reviews.shuffle(seed=42).select(range(max_reviews))

    reviews_path = os.path.join(out_dir, f"reviews_{category}.parquet")
    reviews.to_parquet(reviews_path)
    print(f"    -> Đã lưu {len(reviews):,} reviews vào {reviews_path}")

    print(f"[2/2] Đang tải metadata sản phẩm cho category '{category}'...")
    meta = load_dataset(
        DATASET_NAME,
        f"raw_meta_{category}",
        trust_remote_code=True,
        split="full",
    )
    meta_path = os.path.join(out_dir, f"meta_{category}.parquet")
    meta.to_parquet(meta_path)
    print(f"    -> Đã lưu {len(meta):,} sản phẩm vào {meta_path}")


def main():
    parser = argparse.ArgumentParser(description="Tải dữ liệu Amazon Reviews 2023")
    parser.add_argument(
        "--category",
        type=str,
        default="Video_Games",
        help="Tên category trong Amazon Reviews 2023 (vd: All_Beauty, Video_Games, Musical_Instruments)",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="data/raw",
        help="Thư mục lưu dữ liệu thô",
    )
    parser.add_argument(
        "--max_reviews",
        type=int,
        default=None,
        help="Giới hạn số review tải về (để prototyping nhanh, bỏ trống = tải hết)",
    )
    args = parser.parse_args()

    download_category(args.category, args.out_dir, args.max_reviews)


if __name__ == "__main__":
    main()
