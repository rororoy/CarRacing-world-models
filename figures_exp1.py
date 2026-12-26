"""Figure for Experiment 1: the picture strip of a typical test segment.

Typical = the median. Every segment gets one score, Model B's error averaged over its
50 imagined steps, and the segment in the middle of the 450 sorted scores is drawn.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader

import evaluate as ev


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(0)      # the same seed as evaluate.py, so Model B draws the same futures
    _, test_files = ev.split_files()
    loader = DataLoader(ev.GameSequences(test_files, seq_len=ev.SEQ_LEN, stride=ev.STRIDE),
                        batch_size=ev.BATCH_SIZE, shuffle=False)
    model_a, model_b = ev.load_model_a(device), ev.load_model_b(device)

    scores = []                                             # one score per segment
    rows = {"real": [], "Model A": [], "Model B": []}       # the frames of every segment
    with torch.no_grad():
        for frames, actions in loader:
            frames, actions = frames.to(device), actions.to(device)
            target = frames[:, ev.CONTEXT:]
            imagined_a = ev.imagine_a(model_a, frames, actions)
            imagined_b = ev.imagine_b(model_b, frames, actions)
            scores.append(((imagined_b - target) ** 2).mean(dim=(1, 2, 3, 4)).cpu().numpy())
            for name, video in zip(rows, (target, imagined_a, imagined_b)):
                rows[name].append(video.cpu())

    scores = np.concatenate(scores)
    # with an even number of segments, two share the middle: take the lower one
    median = int(np.argsort(scores)[(len(scores) - 1) // 2])
    per_game = len(scores) // len(test_files)
    print(f"median segment: {median} ({test_files[median // per_game].stem}, "
          f"from saved frame {median % per_game * ev.STRIDE}), "
          f"score {scores[median]:.4f}, mean over all segments {scores.mean():.4f}, "
          f"the two in the middle: {np.argsort(scores)[(len(scores) - 1) // 2:len(scores) // 2 + 1].tolist()}")

    strip = {name: torch.cat(videos)[median] for name, videos in rows.items()}
    ev.save_strip(strip, ev.OUT_DIR / "exp1_strip_median.png")


if __name__ == "__main__":
    main()
