"""Experiment 2, step 2: does the imagination listen to the action?

Both models watch the same 5 frames and imagine four futures: left, straight, right, brake.
These are compared with the four REAL futures that branches.py recorded from the same moment.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import evaluate as ev

# ---- settings ----
SCORE_STEPS = 20 # scored only on the first 20 imagined steps
ROAD_ROWS = 56 # rows 56-63 of each frame show the action
BATCH_SIZE = 16
OUT_DIR = Path("runs/exp2")


def load_branches():
    """Read branches.npz and prepare it for the models.
    Returns frames (N, 4, 55, 3, 64, 64) float 0-1, actions (N, 4, 55, 3), names (4 words)"""
    f = np.load(OUT_DIR / "branches.npz")
    frames = f["frames"]
    actions = f["actions"]
    names = f["names"]
    return (torch.from_numpy(frames).permute(0, 1, 2 ,5, 3, 4).float() / 255), torch.from_numpy(actions), names


def imagine_all(imagine, model, frames, actions, device):
    """One model imagines all four futures of every scene.
    imagine: the FUNCTION to use, ev.imagine_a or ev.imagine_b
    Returns (N, 4, 50, 3, 64, 64) on the CPU"""
    with torch.no_grad():
        all_futures = []
        for j in range(frames.shape[1]):
            torch.manual_seed(0)
            imagined_arr = []
            loader = DataLoader(TensorDataset(frames[:, j], actions[:, j]), batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
            for f, a in loader:
                f = f.to(device)
                a = a.to(device)
                imagined = imagine(model, f, a).cpu()
                imagined_arr.append(imagined)
            all_futures.append(torch.cat(imagined_arr, dim=0))
        return torch.stack(all_futures, dim=1)


def hide_dashboard(videos):
    """Cut off the bottom rows. videos (..., 64, 64) -> (..., ROAD_ROWS, 64)"""
    return videos[..., :ROAD_ROWS, :]


def fidelity(imagined, real):
    """Is each imagined future close to ITS OWN real one?
    both (N, 4, 50, 3, H, 64)  ->  the average MSE per action and step, (4, 50)"""
    mse = []
    for j in range(imagined.shape[1]):
        mse_j = ((imagined[:, j] - real[:, j]) ** 2).mean(dim=(0, 2, 3, 4))
        mse.append(mse_j)
    return torch.stack(mse, dim=0)


def spread(videos):
    """How different are the four futures FROM EACH OTHER?
    videos (N, 4, 50, 3, H, 64)  ->  one number per step, (50,)"""
    mse = []
    for i in range(videos.shape[1]):
        for j in range(i):
            if i != j:
                mse_j = ((videos[:, i] - videos[:, j]) ** 2).mean(dim=(0, 2, 3, 4)) # mean score of this pair
                mse.append(mse_j)
    return torch.stack(mse, dim=0).mean(dim=0)


def discrimination(imagined, real):
    """The lineup: which real future does each imagined one look most like?
    both (N, 4, 50, 3, H, 64)  ->  a table (4, 4): row = the true action, column = the chosen one,
    each cell = how many scenes"""
    table = torch.zeros(4, 4)
    for i in range(4): # the imagined future
        errors = []
        for j in range(4): # the real future
            mse_ij = ((imagined[:, i, :SCORE_STEPS] - real[:, j, :SCORE_STEPS]) ** 2).mean(dim=(1, 2, 3, 4))
            errors.append(mse_ij)
        min_error = torch.stack(errors, dim=1).argmin(dim=1) # [ , , , ] which real branch had the lowest error.
        table[i] = torch.bincount(min_error, minlength=4)
    return table


def delta_psnr(imagine, model, device):
    """Genie's test, on the 450 recorded segments of Experiment 1:
    PSNR with the real actions minus PSNR with random actions, over the first SCORE_STEPS steps."""
    _, test_files = ev.split_files()
    ds_test = ev.GameSequences(test_files, seq_len=ev.SEQ_LEN, stride=ev.STRIDE)
    loader = DataLoader(ds_test, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

    rng = np.random.default_rng(0)
    psnr_arr = []
    with torch.no_grad():
        for frames, actions in loader:
            frames = frames.to(device)
            actions = actions.to(device)

            # 4 real actions , then 51 random
            random_actions = rng.uniform([-1, 0, 0], [1, 1, 1], size=(actions.shape[0], ev.SEQ_LEN - (ev.CONTEXT - 1), 3))
            random_actions = torch.from_numpy(random_actions).float().to(device) # to gpu and to torch
            mixed_actions = torch.cat((actions[:, :ev.CONTEXT - 1], random_actions), dim=1) # 4 ac. between 4 fr

            # only the actions differ
            torch.manual_seed(0)
            imagined_real = hide_dashboard(imagine(model, frames, actions))
            torch.manual_seed(0)
            imagined_random = hide_dashboard(imagine(model, frames, mixed_actions))

            # each run is compared with what really happened
            target = hide_dashboard(frames[:, ev.CONTEXT:])
            _, psnr_real, _ = ev.frame_metrics(imagined_real, target)
            _, psnr_random, _ = ev.frame_metrics(imagined_random, target)
            psnr_arr.append(psnr_real - psnr_random)
    return np.concatenate(psnr_arr)[:, :SCORE_STEPS].mean()


def save_figure(rows, names, path):
    """One scene at step SCORE_STEPS: one row per entry in rows, one column per action.
    rows: a dictionary {label: videos}, each videos (4, 50, 3, H, 64) for the same scene"""
    fig, axes = plt.subplots(len(rows), len(names), figsize=(2 * len(names), 1.9 * len(rows)))
    for row, (label, videos) in enumerate(rows.items()):
        for col, name in enumerate(names):
            picture = videos[col, SCORE_STEPS - 1].permute(1, 2, 0).numpy()   # (3, H, 64) -> (H, 64, 3)
            axes[row, col].imshow(picture.clip(0, 1))
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(name)
        axes[row, 0].set_ylabel(label, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    frames, actions, names = load_branches()
    real = hide_dashboard(frames[:, :, ev.CONTEXT:])
    models = {"Model A": (ev.imagine_a, ev.load_model_a(device)),
              "Model B": (ev.imagine_b, ev.load_model_b(device))}
    s_real = spread(real)
    spread_real = s_real[:SCORE_STEPS].mean()

    # the baseline for fidelity: the last watched frame, repeated
    last_frame = hide_dashboard(frames[:, :, ev.CONTEXT - 1:ev.CONTEXT]).expand_as(real)
    f_copy = fidelity(last_frame, real)
    print(f"copy last frame, fidelity (MSE): {f_copy[:, :SCORE_STEPS].mean():.4f}")

    # everything that goes into exp2.npz, and the videos for the figure
    arrays = {"names": names, "score_steps": SCORE_STEPS,
              "real_spread": s_real.numpy(), "copy_fidelity": f_copy.numpy()}
    videos = {"real": real}

    for m in models:
        imagine = models[m][0]
        model = models[m][1]
        imagined_futures = imagine_all(imagine, model, frames, actions, device)
        imagined_futures = hide_dashboard(imagined_futures)

        # get metrics
        f = fidelity(imagined_futures, real)
        s_img = spread(imagined_futures)
        dis = discrimination(imagined_futures, real)
        d_psnr = delta_psnr(imagine, model, device)

        #compute scores
        fidelity_score = f[:, :SCORE_STEPS].mean().item()

        spread_img = s_img[:SCORE_STEPS].mean()
        sensitivity = spread_img / spread_real

        discrimination_accuracy = dis.diag().sum() / dis.sum()

        print(m)
        print(f"  fidelity (MSE):  {fidelity_score:.4f}")
        print(f"  spread:          {spread_img:.4f}  (real: {spread_real:.4f})")
        print(f"  sensitivity:     {sensitivity:.2f}")
        print(f"  accuracy:        {discrimination_accuracy:.1%}  (guessing: 25%)")
        print(f"  delta PSNR:      {d_psnr:.2f} dB")
        print(names, dis, sep="\n")

        # keep the full results of this model: a_... or b_...
        key = m[-1].lower()
        arrays[f"{key}_fidelity"] = f.numpy()              # (4, 50)
        arrays[f"{key}_spread"] = s_img.numpy()            # (50,)
        arrays[f"{key}_discrimination"] = dis.numpy()      # (4, 4)
        arrays[f"{key}_accuracy"] = discrimination_accuracy.item()
        arrays[f"{key}_sensitivity"] = sensitivity.item()
        arrays[f"{key}_delta_psnr"] = d_psnr
        videos[m] = imagined_futures

    np.savez(OUT_DIR / "exp2.npz", **arrays)

    # the figure: the typical scene = the median of Model B's error, one error per scene
    errors = ((videos["Model B"] - real)[:, :, :SCORE_STEPS] ** 2).mean(dim=(1, 2, 3, 4, 5))
    median = int(errors.argsort()[(len(errors) - 1) // 2])   # 150 is even: the lower of the middle two
    print(f"median scene: {median}, error {errors[median]:.4f}, mean over all scenes {errors.mean():.4f}")
    save_figure({label: v[median] for label, v in videos.items()}, names, OUT_DIR / "exp2_futures.png")


if __name__ == "__main__":
    main()
