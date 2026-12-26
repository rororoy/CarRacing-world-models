"""Train Model B (the RSSM) to predict the next frame."""
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import split_files, GameSequences
from models.rssm import RSSM, rssm_loss

# ---- settings ----
QUICK_TEST = False # True: 5 games, 1 epoch, to check the loss drops. False: the real run.
EPOCHS = 5
BATCH_SIZE = 16
LR = 1e-3 # learning rate: how big each nudge to the weights is
VAL_GAMES = 10 # test games used for validation after each epoch
PRINT_EVERY = 20 # print the loss every this many batches
RUN_DIR = Path("runs/rssm")


def validate(model, loader, device):
    """Average loss on games the model never trains on. No training happens here."""
    model.eval()

    with torch.no_grad():
        losses = []
        for frames, actions in loader:
            frames = frames.to(device)
            actions = actions.to(device)
            out = model.observe(frames, actions)
            predictions = model.decode(out["h"], out["z"])
            total_loss, recons, kl = rssm_loss(predictions, frames, out)
            losses.append([total_loss.item(), recons.item(), kl.item()])
    model.train()
    return torch.tensor(losses).mean(dim=0).tolist()


def main():
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    train_files , test_files = split_files()
    if QUICK_TEST:
        train_files = train_files[:5]
    test_files = test_files[:VAL_GAMES]

    ds_test = GameSequences(test_files)
    ds_train = GameSequences(train_files)
    val_loader = DataLoader(ds_test, batch_size=BATCH_SIZE, shuffle=False, drop_last=True)
    train_loader = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    model = RSSM()
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    train_losses = []
    val_losses = []

    epochs = 1 if QUICK_TEST else EPOCHS
    for epoch in range(epochs):
        for step, (frames, actions) in enumerate(train_loader):
            frames = frames.to(device)
            actions = actions.to(device)
            out = model.observe(frames, actions)
            predictions = model.decode(out["h"], out["z"])
            total_loss, recons, kl = rssm_loss(predictions, frames, out)
            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1000) # cap - planet clipping
            optimizer.step() # learn

            train_losses.append([total_loss.item(), recons.item(), kl.item()])
            if step % PRINT_EVERY == 0:
                print(f"Epoch {epoch}, Step {step}, Loss[Total: {total_loss.item():.4f} = Reconstruction "
                      f"{recons.item():.4f} + KL {kl.item():.4f}]")

        v = validate(model, val_loader, device)
        print(f"Epoch {epoch}, Validation loss: Loss[Total: {v[0]:.4f} = Reconstruction "
                      f"{v[1]:.4f} + KL {v[2]:.4f}]")
        val_losses.append(v)

        torch.save(model.state_dict(), RUN_DIR / "model.pt") # save weights each end of epoch incase crash

        with open(RUN_DIR / "history.json", "w") as f:
            f.write(json.dumps({"train_loss": train_losses, "val_loss": val_losses}))


if __name__ == "__main__":
    main()
