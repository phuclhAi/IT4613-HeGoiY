"""
Huấn luyện NeuMF (Deep Collaborative Filtering) và so sánh với baseline.

Usage (chạy từ thư mục btl/):
    python -m src.train_ncf --category Video_Games --epochs 15
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.torch_dataset import NCFTrainDataset, build_user_seen_items
from src.evaluation.evaluate import evaluate_model
from src.models.ncf import NeuMF

PROCESSED_DIR = "data/processed"
REPORTS_DIR = "reports"
CHECKPOINT_DIR = "checkpoints"


def load_data(category: str):
    train_df = pd.read_parquet(os.path.join(PROCESSED_DIR, f"train_{category}.parquet"))
    val_df = pd.read_parquet(os.path.join(PROCESSED_DIR, f"val_{category}.parquet"))
    test_df = pd.read_parquet(os.path.join(PROCESSED_DIR, f"test_{category}.parquet"))
    val_negatives = pd.read_parquet(os.path.join(PROCESSED_DIR, f"val_negatives_{category}.parquet"))
    test_negatives = pd.read_parquet(os.path.join(PROCESSED_DIR, f"test_negatives_{category}.parquet"))

    with open(os.path.join(PROCESSED_DIR, f"user2idx_{category}.json"), encoding="utf-8") as f:
        n_users = len(json.load(f))
    with open(os.path.join(PROCESSED_DIR, f"item2idx_{category}.json"), encoding="utf-8") as f:
        n_items = len(json.load(f))

    return train_df, val_df, test_df, val_negatives, test_negatives, n_users, n_items


def make_score_batch_fn(model: nn.Module, device: torch.device):
    def score_batch(users: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        n, k = candidates.shape
        u = torch.from_numpy(np.repeat(users, k)).long().to(device)
        i = torch.from_numpy(candidates.reshape(-1)).long().to(device)
        model.eval()
        with torch.no_grad():
            scores = model(u, i).cpu().numpy()
        return scores.reshape(n, k)

    return score_batch


def train_one_epoch(model, loader, optimizer, criterion, device) -> float:
    model.train()
    total_loss, total_count = 0.0, 0
    for users, items, labels in loader:
        users, items, labels = users.long().to(device), items.long().to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(users, items)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        total_count += len(labels)
    return total_loss / total_count


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện NeuMF")
    parser.add_argument("--category", type=str, default="Video_Games")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--num_negatives", type=int, default=4)
    parser.add_argument("--mf_dim", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience (theo NDCG@10 val)")
    parser.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_df, val_df, test_df, val_negatives, test_negatives, n_users, n_items = load_data(args.category)
    print(f"n_users={n_users:,} | n_items={n_items:,} | train interactions={len(train_df):,}")

    user_seen = build_user_seen_items(train_df, val_df, test_df)
    dataset = NCFTrainDataset(train_df, user_seen, n_items, num_negatives=args.num_negatives)

    model = NeuMF(n_users, n_items, mf_dim=args.mf_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    ckpt_path = os.path.join(CHECKPOINT_DIR, f"ncf_{args.category}.pt")

    best_ndcg10, best_epoch, epochs_no_improve = -1.0, -1, 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        dataset.resample()
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

        train_loss = train_one_epoch(model, loader, optimizer, criterion, device)

        val_metrics = evaluate_model(make_score_batch_fn(model, device), val_negatives, ks=args.ks)
        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:02d} | loss={train_loss:.4f} | "
            f"val HR@10={val_metrics['HR@10']:.4f} NDCG@10={val_metrics['NDCG@10']:.4f} | "
            f"{elapsed:.1f}s"
        )

        if val_metrics["NDCG@10"] > best_ndcg10:
            best_ndcg10, best_epoch = val_metrics["NDCG@10"], epoch
            epochs_no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"Early stopping tại epoch {epoch} (không cải thiện {args.patience} epoch liên tiếp)")
                break

    print(f"\nTải lại checkpoint tốt nhất (epoch {best_epoch}, val NDCG@10={best_ndcg10:.4f})")
    model.load_state_dict(torch.load(ckpt_path))

    test_metrics = evaluate_model(make_score_batch_fn(model, device), test_negatives, ks=args.ks)
    result_df = pd.DataFrame({"NeuMF": test_metrics}).T
    result_df = result_df[[f"{m}@{k}" for k in args.ks for m in ("HR", "NDCG")]]

    print("\n=== Kết quả NeuMF trên tập test ===")
    print(result_df.round(4).to_string())

    os.makedirs(REPORTS_DIR, exist_ok=True)
    out_path = os.path.join(REPORTS_DIR, f"ncf_results_{args.category}.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# Kết quả NeuMF — {args.category}\n\n")
        f.write(f"best_epoch={best_epoch}, val_NDCG@10={best_ndcg10:.4f}\n\n")
        f.write(result_df.round(4).to_markdown())
        f.write("\n")
    print(f"\nĐã lưu bảng kết quả vào {out_path}")
    print(f"Checkpoint tốt nhất: {ckpt_path}")


if __name__ == "__main__":
    main()
