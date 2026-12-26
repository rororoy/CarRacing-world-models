"""Experiment 1: how long does the imagination stay close to reality?

Each test segment has 55 frames: the model watches 5 real ones, then imagines 50 on its own
(with the real actions). Every imagined frame is compared with the real frame at that step.
"""
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity
from torch.utils.data import DataLoader

from dataset import split_files, GameSequences
from models.convlstm import ConvLSTMModel
from models.rssm import RSSM

# ---- settings ----
CONTEXT = 5           # real frames the model watches
HORIZON = 50          # frames it imagines
SEQ_LEN = CONTEXT + HORIZON
STRIDE = 100          # a new segment every 100 frames: 9 per game, 450 in all
BATCH_SIZE = 16
RUN_DIR_A = Path("runs/convlstm")
RUN_DIR_B = Path("runs/rssm")
OUT_DIR = Path("runs/exp1")
STRIP_STEPS = [1, 5, 10, 20, 30, 50]   # which imagined steps to show in the picture strip


def load_model_a(device):
    """A fresh ConvLSTMModel with the trained weights poured in, ready for testing."""
    model = ConvLSTMModel()
    model.load_state_dict(torch.load(RUN_DIR_A / "model.pt", map_location=device))
    model.to(device)
    model.eval()
    return model

def load_model_b(device):
    """A fresh RSSM with the trained weights poured in, ready for testing."""
    model = RSSM()
    model.load_state_dict(torch.load(RUN_DIR_B / "model.pt", map_location=device))
    model.to(device)
    model.eval()
    return model


def imagine_a(model, frames, actions):
    """Model A watches CONTEXT real frames, then imagines HORIZON frames.
    frames (B, 55, 3, 64, 64), actions (B, 55, 3)  ->  imagined (B, 50, 3, 64, 64)"""
    prediction = model(frames, actions, n_context=CONTEXT)
    return prediction[:,CONTEXT-1:]

def imagine_b(model, frames, actions):
    """Model B watches CONTEXT real frames, then imagines HORIZON frames.
    frames (B, 55, 3, 64, 64), actions (B, 55, 3)  ->  imagined (B, 50, 3, 64, 64)"""
    out = model.observe(frames[:, :CONTEXT], actions[:, :CONTEXT])
    hs, zs = model.imagine(out["h"][:,-1], out["z"][:,-1], actions[:, CONTEXT-1:CONTEXT+HORIZON-1]) # a4 leads to f5
    pred_frames = model.decode(hs, zs)
    return pred_frames


def copy_last(frames):
    """The baseline: a world where nothing moves.
    frames (B, 55, 3, 64, 64)  ->  (B, 50, 3, 64, 64), the last real frame repeated."""
    last_frame = frames[:,CONTEXT-1:CONTEXT]
    return last_frame.repeat(1,HORIZON,1,1,1)


def frame_metrics(guess, real):
    """Compare every guessed frame with its real frame.
    guess, real (B, 50, 3, 64, 64) tensors  ->  mse, psnr, ssim: three numpy arrays of shape (B, 50)"""
    mse = ((guess - real) ** 2).mean(dim=(2,3,4))
    mse = mse.cpu().numpy()
    psnr = 10 * np.log10(1/mse)
    g = guess.permute(0,1,3,4,2).cpu().numpy()
    r = real.permute(0,1,3,4,2).cpu().numpy()
    ssim = np.zeros((guess.shape[0], guess.shape[1]))
    for b in range(guess.shape[0]):
        for t in range(guess.shape[1]):
            ssim[b, t] = structural_similarity(g[b, t], r[b, t], channel_axis=-1, data_range=1.0)
    return mse, psnr, ssim


def plot_curves(results, path):
    """One plot per metric: error against imagined step, one line for each method."""
    labels = {"mse": "MSE (lower is better)",
              "psnr": "PSNR in dB (higher is better)",
              "ssim": "SSIM (higher is better)"}
    steps = np.arange(1, HORIZON + 1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, metric in zip(axes, labels):
        for name in results:
            ax.plot(steps, results[name][metric], label=name, linewidth=2)
        ax.set_xlabel("imagined step")
        ax.set_title(labels[metric])
        ax.set_xlim(1, HORIZON)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle(f"Experiment 1: {CONTEXT} real frames watched, then {HORIZON} imagined")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_strip(rows, path):
    """One segment as pictures, one row per entry in rows, at STRIP_STEPS.
    rows: a dictionary {label: frames}, each frames (50, 3, 64, 64) for the same segment"""
    n_rows, n_cols = len(rows), len(STRIP_STEPS)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2 * n_cols, 2.2 * n_rows))
    for row, (label, frames) in enumerate(rows.items()):
        for col, s in enumerate(STRIP_STEPS):
            picture = frames[s - 1].permute(1, 2, 0).numpy()   # (3, 64, 64) -> (64, 64, 3)
            axes[row, col].imshow(picture.clip(0, 1))
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(f"step {s}")
        axes[row, 0].set_ylabel(label, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    _, test_files = split_files()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)

    ds_test = GameSequences(test_files, seq_len=SEQ_LEN, stride=STRIDE)
    loader = DataLoader(ds_test, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
    model_a = load_model_a(device)
    model_b = load_model_b(device)

    # for each method, one list per metric; every batch adds a (B, 50) array to each list
    results = {name: {"mse": [], "psnr": [], "ssim": []} for name in ["Model A", "copy last frame", "Model B"]}
    strip_real = None
    strip_a= None
    strip_b = None
    with torch.no_grad():
        for frames, actions in loader:
            frames = frames.to(device)
            actions = actions.to(device)
            target = frames[:,CONTEXT:]
            imagined_a = imagine_a(model_a, frames, actions)
            imagined_b = imagine_b(model_b, frames, actions)
            baseline = copy_last(frames) # last watched frame

            if strip_real is None:
                strip_real = target[0].cpu()
                strip_a = imagined_a[0].cpu()
                strip_b = imagined_b[0].cpu()

            mse,psnr,ssim = frame_metrics(imagined_a, target)
            results["Model A"]["mse"].append(mse)
            results["Model A"]["psnr"].append(psnr)
            results["Model A"]["ssim"].append(ssim)

            mse,psnr,ssim = frame_metrics(imagined_b, target)
            results["Model B"]["mse"].append(mse)
            results["Model B"]["psnr"].append(psnr)
            results["Model B"]["ssim"].append(ssim)

            mse,psnr,ssim = frame_metrics(baseline, target)
            results["copy last frame"]["mse"].append(mse)
            results["copy last frame"]["psnr"].append(psnr)
            results["copy last frame"]["ssim"].append(ssim)

    curves = {name: {} for name in results}
    for name in results:
        for metric in results[name]:
            mean_metric = np.concatenate(results[name][metric], axis=0)
            mean_metric = np.mean(mean_metric, axis=0)
            curves[name][metric] = mean_metric
            print(f"{name:16} {metric:4}  step 1: {mean_metric[0]:.4f} | step 10: {mean_metric[9]:.4f} | "
                  f"step 20: {mean_metric[19]:.4f} | step 30: {mean_metric[29]:.4f} | step 40: {mean_metric[39]:.4f} | "
                  f"step 50: {mean_metric[49]:.4f}")

    arrays = {}
    for name in curves:
        for result in curves[name]:
            arrays[f"{name}_{result}"] = curves[name][result]

    np.savez(OUT_DIR / "exp1.npz", **arrays)

    plot_curves(curves, OUT_DIR / "exp1_curves.png")
    save_strip({"real": strip_real, "Model A": strip_a, "Model B": strip_b}, OUT_DIR / "exp1_strip.png")


if __name__ == "__main__":
    main()
