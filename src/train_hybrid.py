"""
Huấn luyện HybridNeuMF (NeuMF + content embedding Sentence-BERT) và đánh giá:
1. So sánh với NeuMF thuần collaborative (Giai đoạn 3) trên toàn bộ tập test
2. Ablation: mask content embedding lúc inference (use_content=False) để đo
   mức độ mô hình thực sự dựa vào tín hiệu content
3. Cold-start case study: đánh giá riêng trên tập con item KHÔNG có lượt
   tương tác nào trong train (item hoàn toàn mới với model) — đây là kịch
   bản cold-start thực tế, không phải giả lập

Usage:
    python -m src.train_hybrid --category Video_Games --epochs 15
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
from src.models.hybrid_ncf import HybridNeuMF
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
    content_emb = np.load(os.path.join(PROCESSED_DIR, f"item_content_emb_{category}.npy"))

    with open(os.path.join(PROCESSED_DIR, f"user2idx_{category}.json"), encoding="utf-8") as f:
        n_users = len(json.load(f))
    with open(os.path.join(PROCESSED_DIR, f"item2idx_{category}.json"), encoding="utf-8") as f:
        n_items = len(json.load(f))

    return train_df, val_df, test_df, val_negatives, test_negatives, content_emb, n_users, n_items


def make_score_batch_fn(model: nn.Module, device: torch.device, use_content: bool = True):
    def score_batch(users: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        n, k = candidates.shape
        u = torch.from_numpy(np.repeat(users, k)).long().to(device)
        i = torch.from_numpy(candidates.reshape(-1)).long().to(device)
        model.eval()
        with torch.no_grad():
            scores = model(u, i, use_content=use_content).cpu().numpy()
        return scores.reshape(n, k)

    return score_batch


def make_ncf_score_batch_fn(model: nn.Module, device: torch.device):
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
        logits = model(users, items, use_content=True)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        total_count += len(labels)
    return total_loss / total_count


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện HybridNeuMF")
    parser.add_argument("--category", type=str, default="Video_Games")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--num_negatives", type=int, default=4)
    parser.add_argument("--mf_dim", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_df, val_df, test_df, val_negatives, test_negatives, content_emb, n_users, n_items = load_data(
        args.category
    )
    print(f"n_users={n_users:,} | n_items={n_items:,} | train interactions={len(train_df):,}")
    print(f"content_emb shape={content_emb.shape}")

    cold_items = set(range(n_items)) - set(train_df["item_idx"].unique())
    cold_negatives = test_negatives[test_negatives["pos_item_idx"].isin(cold_items)]
    print(f"Cold-start items (0 lượt trong train): {len(cold_items)} | test cases: {len(cold_negatives)}")

    user_seen = build_user_seen_items(train_df, val_df, test_df)
    dataset = NCFTrainDataset(train_df, user_seen, n_items, num_negatives=args.num_negatives)

    model = HybridNeuMF(n_users, n_items, content_emb, mf_dim=args.mf_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    ckpt_path = os.path.join(CHECKPOINT_DIR, f"hybrid_{args.category}.pt")

    best_ndcg10, best_epoch, epochs_no_improve = -1.0, -1, 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        dataset.resample()
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

        train_loss = train_one_epoch(model, loader, optimizer, criterion, device)

        val_metrics = evaluate_model(make_score_batch_fn(model, device, use_content=True), val_negatives, ks=args.ks)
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
                print(f"Early stopping tại epoch {epoch}")
                break

    print(f"\nTải lại checkpoint tốt nhất (epoch {best_epoch}, val NDCG@10={best_ndcg10:.4f})")
    model.load_state_dict(torch.load(ckpt_path))

    results = {}
    results["Hybrid (+content)"] = evaluate_model(
        make_score_batch_fn(model, device, use_content=True), test_negatives, ks=args.ks
    )
    results["Hybrid (content masked)"] = evaluate_model(
        make_score_batch_fn(model, device, use_content=False), test_negatives, ks=args.ks
    )

    ncf_ckpt = os.path.join(CHECKPOINT_DIR, f"ncf_{args.category}.pt")
    ncf_model = None
    if os.path.exists(ncf_ckpt):
        ncf_model = NeuMF(n_users, n_items, mf_dim=args.mf_dim).to(device)
        ncf_model.load_state_dict(torch.load(ncf_ckpt))
        results["NeuMF (Giai đoạn 3)"] = evaluate_model(
            make_ncf_score_batch_fn(ncf_model, device), test_negatives, ks=args.ks
        )

    result_df = pd.DataFrame(results).T
    result_df = result_df[[f"{m}@{k}" for k in args.ks for m in ("HR", "NDCG")]]

    print("\n=== So sánh trên toàn bộ tập test ===")
    print(result_df.round(4).to_string())

    cold_results = {}
    if len(cold_negatives) > 0:
        cold_results["Hybrid (+content)"] = evaluate_model(
            make_score_batch_fn(model, device, use_content=True), cold_negatives, ks=args.ks
        )
        cold_results["Hybrid (content masked)"] = evaluate_model(
            make_score_batch_fn(model, device, use_content=False), cold_negatives, ks=args.ks
        )
        if ncf_model is not None:
            cold_results["NeuMF (Giai đoạn 3)"] = evaluate_model(
                make_ncf_score_batch_fn(ncf_model, device), cold_negatives, ks=args.ks
            )

        cold_df = pd.DataFrame(cold_results).T
        cold_df = cold_df[[f"{m}@{k}" for k in args.ks for m in ("HR", "NDCG")]]
        print(f"\n=== Cold-start case study (n={len(cold_negatives)} item chưa từng có trong train) ===")
        print(cold_df.round(4).to_string())
    else:
        cold_df = None
        print("\nKhông có item cold-start tự nhiên nào trong tập test.")

    os.makedirs(REPORTS_DIR, exist_ok=True)
    out_path = os.path.join(REPORTS_DIR, f"hybrid_results_{args.category}.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# Kết quả Hybrid NeuMF — {args.category}\n\n")
        f.write(f"best_epoch={best_epoch}, val_NDCG@10={best_ndcg10:.4f}\n\n")
        f.write("## So sánh trên toàn bộ tập test\n\n")
        f.write(result_df.round(4).to_markdown())
        f.write("\n\n")
        if cold_df is not None:
            f.write(f"## Cold-start case study (n={len(cold_negatives)} item, 0 lượt tương tác trong train)\n\n")
            f.write(cold_df.round(4).to_markdown())
            f.write("\n")
    print(f"\nĐã lưu bảng kết quả vào {out_path}")
    print(f"Checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
