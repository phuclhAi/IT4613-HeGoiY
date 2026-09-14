"""
Dataset PyTorch cho huấn luyện implicit feedback: mỗi positive interaction đi
kèm `num_negatives` negative items được sample lại (resample) mỗi epoch — kỹ
thuật negative sampling chuẩn trong paper NCF, giúp mô hình không học lệch
theo 1 tập negative cố định.
"""
import random

import numpy as np
import pandas as pd
from torch.utils.data import Dataset


def build_user_seen_items(*dfs: pd.DataFrame) -> dict[int, set]:
    seen: dict[int, set] = {}
    for df in dfs:
        for u, i in zip(df["user_idx"], df["item_idx"]):
            seen.setdefault(u, set()).add(i)
    return seen


class NCFTrainDataset(Dataset):
    def __init__(
        self,
        train_df: pd.DataFrame,
        user_seen: dict[int, set],
        n_items: int,
        num_negatives: int = 4,
        seed: int = 42,
    ):
        self.pos_users = train_df["user_idx"].to_numpy()
        self.pos_items = train_df["item_idx"].to_numpy()
        self.user_seen = user_seen
        self.n_items = n_items
        self.num_negatives = num_negatives
        self._rng = random.Random(seed)

        self.users: np.ndarray
        self.items: np.ndarray
        self.labels: np.ndarray
        self.resample()

    def resample(self) -> None:
        n_pos = len(self.pos_users)
        width = 1 + self.num_negatives
        total = n_pos * width

        users = np.repeat(self.pos_users, width)
        items = np.empty(total, dtype=np.int64)
        labels = np.zeros(total, dtype=np.float32)

        rng = self._rng
        n_items = self.n_items
        idx = 0
        for u, pos_i in zip(self.pos_users, self.pos_items):
            items[idx] = pos_i
            labels[idx] = 1.0
            idx += 1

            seen = self.user_seen.get(u)
            for _ in range(self.num_negatives):
                cand = rng.randrange(n_items)
                while cand in seen:
                    cand = rng.randrange(n_items)
                items[idx] = cand
                idx += 1

        self.users = users
        self.items = items
        self.labels = labels

    def __len__(self) -> int:
        return len(self.users)

    def __getitem__(self, idx: int):
        return self.users[idx], self.items[idx], self.labels[idx]
