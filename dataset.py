"""Load the recorded games and cut them into short sequences for training."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

DATA_DIR = Path("data")
SEQ_LEN = 32       # steps per training window
STRIDE = 8         # a new window starts every 8 steps
TEST_GAMES = 50    # the last 50 games are never used for training


def split_files():
    files = sorted(DATA_DIR.glob("ep_*.npz"))
    return files[:-TEST_GAMES], files[-TEST_GAMES:] # first: n-50 -> train and last 50 -> test

class GameSequences(Dataset):
    def __init__(self, files, seq_len=SEQ_LEN, stride=STRIDE):
        self.seq_len = seq_len
        self.frames, self.actions = [], []
        for f in files:
            d = np.load(f)
            self.frames.append(d["frames"])
            self.actions.append(d["actions"])
        self.index = []
        for g in range(len(self.frames)):
            length = len(self.frames[g])
            for start in range(0, length - self.seq_len + 1, stride):
                self.index.append((g, start))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        g, s = self.index[i]
        frames = self.frames[g][s:s + self.seq_len]      # (L, 64, 64, 3), uint8
        actions = self.actions[g][s:s + self.seq_len]    # (L, 3)
        frames = torch.from_numpy(frames)  # NumPy to PyTorch
        frames = frames.float()  # whole numbers to decimals
        frames = frames / 255  # scale to 0-1
        frames = frames.permute(0, 3, 1, 2)
        actions = torch.from_numpy(actions)
        return frames, actions


if __name__ == "__main__":
    train_files, test_files = split_files()
    print(f"{len(train_files)} training games, {len(test_files)} test games")
    ds = GameSequences(train_files[:5])                  # only 5 games, for a quick test
    loader = DataLoader(ds, batch_size=16, shuffle=True)
    frames, actions = next(iter(loader))
    print(f"{len(ds)} windows | frames {tuple(frames.shape)} {frames.dtype} "
          f"range {frames.min().item():.2f}-{frames.max().item():.2f} | actions {tuple(actions.shape)}")