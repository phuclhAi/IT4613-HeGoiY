"""
Trích xuất content embedding cho sản phẩm bằng Sentence-BERT, dùng cho nhánh
content-based của Hybrid model. Text đầu vào = title + features + description.

Chỉ encode các item còn lại sau k-core filtering (theo item2idx đã lưu ở
Giai đoạn 1) để tiết kiệm thời gian — không cần encode toàn bộ catalog thô.

Usage:
    python -m src.data.extract_content_embeddings --category Video_Games
"""
import argparse
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
MODEL_NAME = "all-MiniLM-L6-v2"
MAX_CHARS = 1000  # cắt bớt text quá dài để encode nhanh hơn


def build_item_text(row) -> str:
    title = row["title"] or ""
    features = " ".join(row["features"]) if len(row["features"]) > 0 else ""
    description = " ".join(row["description"]) if len(row["description"]) > 0 else ""
    text = f"{title}. {features}. {description}".strip()
    return text[:MAX_CHARS] if text else "unknown product"


def main():
    parser = argparse.ArgumentParser(description="Trích xuất content embedding sản phẩm")
    parser.add_argument("--category", type=str, default="Video_Games")
    parser.add_argument("--batch_size", type=int, default=128)
    args = parser.parse_args()

    with open(os.path.join(PROCESSED_DIR, f"item2idx_{args.category}.json"), encoding="utf-8") as f:
        item2idx: dict = json.load(f)
    n_items = len(item2idx)

    print(f"Đang đọc metadata cho {n_items:,} item...")
    meta = pd.read_parquet(os.path.join(RAW_DIR, f"meta_{args.category}.parquet"))
    meta = meta[meta["parent_asin"].isin(item2idx.keys())].drop_duplicates(subset="parent_asin")
    meta_lookup = meta.set_index("parent_asin")

    texts = [None] * n_items
    n_missing = 0
    for asin, idx in item2idx.items():
        if asin in meta_lookup.index:
            texts[idx] = build_item_text(meta_lookup.loc[asin])
        else:
            texts[idx] = "unknown product"
            n_missing += 1
    print(f"Số item thiếu metadata (dùng text mặc định): {n_missing:,}")

    print(f"Đang load model {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)

    print("Đang encode content embedding...")
    embeddings = model.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    out_path = os.path.join(PROCESSED_DIR, f"item_content_emb_{args.category}.npy")
    np.save(out_path, embeddings.astype(np.float32))
    print(f"Đã lưu content embedding shape={embeddings.shape} vào {out_path}")


if __name__ == "__main__":
    main()
