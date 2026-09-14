"""
Demo Streamlit cho hệ gợi ý sản phẩm Hybrid NeuMF.

Chạy (từ thư mục btl/):
    streamlit run demo/app.py

Gồm 2 phần:
1. Gợi ý cá nhân hóa: chọn 1 user, xem lịch sử mua + top-K gợi ý kèm giải
   thích ngắn (dựa trên độ tương đồng content với sản phẩm đã mua).
2. Demo Cold-start: minh họa trực quan sự khác biệt giữa NeuMF thuần
   collaborative và Hybrid khi xếp hạng một sản phẩm hoàn toàn mới (chưa hề
   có trong dữ liệu huấn luyện) — đúng kịch bản "demo cho khách hàng trước
   khi bàn giao" được đặt ra trong đề bài.
"""
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.models.hybrid_ncf import HybridNeuMF
from src.models.ncf import NeuMF

CATEGORY = "Video_Games"
PROCESSED_DIR = "data/processed"
RAW_DIR = "data/raw"
CHECKPOINT_DIR = "checkpoints"
TOP_K_DEFAULT = 10

st.set_page_config(page_title="Hệ gợi ý sản phẩm — Demo", layout="wide")


@st.cache_resource
def load_everything():
    with open(os.path.join(PROCESSED_DIR, f"user2idx_{CATEGORY}.json"), encoding="utf-8") as f:
        user2idx = json.load(f)
    with open(os.path.join(PROCESSED_DIR, f"item2idx_{CATEGORY}.json"), encoding="utf-8") as f:
        item2idx = json.load(f)
    idx2item = {v: k for k, v in item2idx.items()}

    n_users, n_items = len(user2idx), len(item2idx)

    train_df = pd.read_parquet(os.path.join(PROCESSED_DIR, f"train_{CATEGORY}.parquet"))
    test_negatives = pd.read_parquet(os.path.join(PROCESSED_DIR, f"test_negatives_{CATEGORY}.parquet"))
    content_emb = np.load(os.path.join(PROCESSED_DIR, f"item_content_emb_{CATEGORY}.npy"))

    meta = pd.read_parquet(os.path.join(RAW_DIR, f"meta_{CATEGORY}.parquet"))
    meta = meta[meta["parent_asin"].isin(item2idx.keys())].drop_duplicates(subset="parent_asin")
    meta = meta.set_index("parent_asin")

    device = torch.device("cpu")
    ncf = NeuMF(n_users, n_items, mf_dim=32).to(device)
    ncf.load_state_dict(torch.load(os.path.join(CHECKPOINT_DIR, f"ncf_{CATEGORY}.pt"), map_location=device))
    ncf.eval()

    hybrid = HybridNeuMF(n_users, n_items, content_emb, mf_dim=32).to(device)
    hybrid.load_state_dict(
        torch.load(os.path.join(CHECKPOINT_DIR, f"hybrid_{CATEGORY}.pt"), map_location=device)
    )
    hybrid.eval()

    user_seen = train_df.groupby("user_idx")["item_idx"].apply(list).to_dict()
    cold_items = sorted(set(range(n_items)) - set(train_df["item_idx"].unique()))

    return {
        "user2idx": user2idx,
        "item2idx": item2idx,
        "idx2item": idx2item,
        "n_users": n_users,
        "n_items": n_items,
        "train_df": train_df,
        "test_negatives": test_negatives,
        "content_emb": content_emb,
        "meta": meta,
        "ncf": ncf,
        "hybrid": hybrid,
        "device": device,
        "user_seen": user_seen,
        "cold_items": cold_items,
    }


def get_item_info(ctx, item_idx: int) -> dict:
    asin = ctx["idx2item"][item_idx]
    if asin in ctx["meta"].index:
        row = ctx["meta"].loc[asin]
        title = row["title"] or "(không có tên)"
        price = row["price"]
        rating = row["average_rating"]
        thumb = None
        try:
            images = row["images"]
            if images is not None:
                for size in ("large", "hi_res", "thumb"):
                    urls = images.get(size, [])
                    if urls is not None and len(urls) > 0 and urls[0]:
                        thumb = urls[0]
                        break
        except Exception:
            thumb = None
        return {"asin": asin, "title": title, "price": price, "rating": rating, "thumb": thumb}
    return {"asin": asin, "title": "(không có metadata)", "price": None, "rating": None, "thumb": None}


def score_all_items(model, user_idx: int, n_items: int, device, use_content=None) -> np.ndarray:
    chunk = 8192
    scores = np.empty(n_items, dtype=np.float32)
    for start in range(0, n_items, chunk):
        end = min(start + chunk, n_items)
        items = torch.arange(start, end, dtype=torch.long, device=device)
        users = torch.full((end - start,), user_idx, dtype=torch.long, device=device)
        with torch.no_grad():
            out = model(users, items) if use_content is None else model(users, items, use_content=use_content)
        scores[start:end] = out.cpu().numpy()
    return scores


def _to_float(value) -> float | None:
    try:
        f = float(value)
        return f if not np.isnan(f) else None
    except (TypeError, ValueError):
        return None


def render_item_card(col, info: dict, explanation: str | None = None):
    with col:
        if info["thumb"]:
            st.image(info["thumb"], use_container_width=True)
        st.markdown(f"**{info['title'][:80]}**")

        price = _to_float(info["price"])
        price_str = f"${price:.2f}" if price is not None else "N/A"
        rating = _to_float(info["rating"])
        rating_str = f"⭐ {rating}" if rating is not None else ""
        st.caption(f"{price_str}  {rating_str}")
        if explanation:
            st.caption(f"💡 {explanation}")


st.title("🎮 Demo Hệ gợi ý sản phẩm — Hybrid NeuMF (Video Games)")

ctx = load_everything()

tab1, tab2 = st.tabs(["🎯 Gợi ý cá nhân hóa", "🆕 Demo Cold-start"])

with tab1:
    st.subheader("Chọn người dùng để xem gợi ý")

    col_a, col_b = st.columns([2, 1])
    with col_a:
        max_user_idx = ctx["n_users"] - 1
        user_idx = st.number_input(
            "User index (0 - %d)" % max_user_idx, min_value=0, max_value=max_user_idx, value=0, step=1
        )
    with col_b:
        if st.button("🎲 Chọn user ngẫu nhiên"):
            user_idx = int(np.random.randint(0, ctx["n_users"]))
            st.session_state["user_idx"] = user_idx
        user_idx = st.session_state.get("user_idx", user_idx)

    top_k = st.slider("Số lượng gợi ý (Top-K)", 5, 20, TOP_K_DEFAULT)

    seen_items = ctx["user_seen"].get(int(user_idx), [])
    st.markdown(f"**Lịch sử mua hàng của user #{user_idx}** ({len(seen_items)} sản phẩm):")
    if seen_items:
        history_cols = st.columns(min(5, len(seen_items[-5:])))
        for col, item_idx in zip(history_cols, seen_items[-5:]):
            render_item_card(col, get_item_info(ctx, item_idx))
    else:
        st.info("User này chưa có lịch sử mua trong tập train.")

    st.divider()
    st.markdown(f"### Top-{top_k} gợi ý (Hybrid NeuMF)")

    scores = score_all_items(ctx["hybrid"], int(user_idx), ctx["n_items"], ctx["device"], use_content=True)
    if seen_items:
        scores[seen_items] = -np.inf
    top_items = np.argsort(-scores)[:top_k]

    history_content = ctx["content_emb"][seen_items] if seen_items else None

    rec_cols = st.columns(5)
    for i, item_idx in enumerate(top_items):
        info = get_item_info(ctx, int(item_idx))
        explanation = None
        if history_content is not None and len(history_content) > 0:
            sims = ctx["content_emb"][item_idx] @ history_content.T
            best_match_idx = seen_items[int(np.argmax(sims))]
            best_title = get_item_info(ctx, best_match_idx)["title"][:40]
            explanation = f"Tương tự sản phẩm bạn từng mua: \"{best_title}\""
        render_item_card(rec_cols[i % 5], info, explanation)
        if (i + 1) % 5 == 0 and i + 1 < len(top_items):
            rec_cols = st.columns(5)

with tab2:
    st.subheader("Minh họa khả năng xử lý sản phẩm mới (cold-start)")
    st.markdown(
        "Chọn một sản phẩm **hoàn toàn chưa từng xuất hiện trong dữ liệu huấn luyện** "
        "(mô phỏng tình huống vừa nhập kho sản phẩm mới) và so sánh vị trí xếp hạng "
        "giữa NeuMF thuần collaborative và Hybrid NeuMF."
    )

    cold_negatives = ctx["test_negatives"][ctx["test_negatives"]["pos_item_idx"].isin(ctx["cold_items"])]
    cold_item_options = sorted(cold_negatives["pos_item_idx"].unique().tolist())

    def _label(item_idx):
        return f"[{item_idx}] {get_item_info(ctx, item_idx)['title'][:60]}"

    selected_item = st.selectbox("Chọn sản phẩm cold-start", cold_item_options, format_func=_label)

    candidate_rows = cold_negatives[cold_negatives["pos_item_idx"] == selected_item]
    row = candidate_rows.iloc[0]
    demo_user = int(row["user_idx"])
    candidates = [int(row["pos_item_idx"])] + list(row["neg_item_idxs"])
    candidates = np.array(candidates)

    st.markdown(f"**Sản phẩm được chọn:**")
    info = get_item_info(ctx, int(selected_item))
    c1, c2 = st.columns([1, 4])
    render_item_card(c1, info)

    with c2:
        u_t = torch.full((len(candidates),), demo_user, dtype=torch.long)
        i_t = torch.from_numpy(candidates).long()

        with torch.no_grad():
            ncf_scores = ctx["ncf"](u_t, i_t).numpy()
            hybrid_scores = ctx["hybrid"](u_t, i_t, use_content=True).numpy()

        ncf_rank = int((-ncf_scores).argsort().argsort()[0]) + 1
        hybrid_rank = int((-hybrid_scores).argsort().argsort()[0]) + 1

        st.markdown(f"So với {len(candidates) - 1} sản phẩm ứng viên khác, cho user #{demo_user}:")
        m1, m2 = st.columns(2)
        m1.metric("Vị trí xếp hạng — NeuMF", f"#{ncf_rank} / {len(candidates)}")
        m2.metric(
            "Vị trí xếp hạng — Hybrid NeuMF",
            f"#{hybrid_rank} / {len(candidates)}",
            delta=f"{ncf_rank - hybrid_rank} bậc" if ncf_rank != hybrid_rank else None,
            delta_color="normal",
        )

        if hybrid_rank < ncf_rank:
            st.success(
                "✅ Hybrid xếp hạng sản phẩm mới này tốt hơn NeuMF — nhờ tận dụng "
                "thông tin mô tả/tính năng sản phẩm thay vì chỉ dựa vào lịch sử "
                "tương tác (vốn chưa hề tồn tại với sản phẩm mới)."
            )
        else:
            st.warning("Ở ví dụ này Hybrid chưa xếp hạng tốt hơn NeuMF — hãy thử sản phẩm khác.")

    st.divider()
    st.caption(
        "Ghi chú: đây là 86 sản phẩm thực sự không có lượt tương tác nào trong tập "
        "train (cold-start thật từ dữ liệu, không giả lập) — xem chi tiết thống kê "
        "tổng hợp tại reports/hybrid_results_Video_Games.md"
    )
