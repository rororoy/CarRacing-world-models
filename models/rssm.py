"""Model B: a recurrent state-space model (RSSM), as in PlaNet and Dreamer.

The state at each step is (h, z):
    h  (200 numbers)  deterministic memory, updated by a GRU
    z  (30 numbers)   stochastic part, sampled from a mean and a spread
The prior guesses z from h alone (no frame). The posterior computes z from h + the frame.
Training: z comes from the posterior. Imagining: z comes from the prior.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, kl_divergence

EMBED = 1024       # size of one encoded frame
H_SIZE = 200       # size of h
Z_SIZE = 30        # size of z
HIDDEN = 200       # size of the hidden layer inside the small networks
ACTION = 3         # number of actions
MIN_SPREAD = 0.1   # spreads never go below this
FREE_NATS = 3.0    # the KL floor


class RSSM(nn.Module):
    def __init__(self):
        super().__init__()
        # ---- picture parts ----
        # TODO 1: the encoder, an nn.Sequential:
        #         4 x (Conv2d with kernel 4, stride 2, no padding, then ReLU)
        #         channels 3 -> 32 -> 64 -> 128 -> 256, so 64x64 -> 31 -> 14 -> 6 -> 2.
        #         End with nn.Flatten(), so the output is 256 * 2 * 2 = 1024 numbers.
        self.encoder = nn.Sequential(nn.Conv2d(3, 32, kernel_size=4, padding=0, stride=2),
                                     nn.ReLU(),
                                     nn.Conv2d(32, 64, kernel_size=4, padding=0, stride=2),
                                     nn.ReLU(),
                                     nn.Conv2d(64, 128, kernel_size=4, padding=0, stride=2),
                                     nn.ReLU(),
                                     nn.Conv2d(128, 256, kernel_size=4, padding=0, stride=2),
                                     nn.ReLU(),
                                     nn.Flatten())
        self.dec_in = nn.Linear(H_SIZE + Z_SIZE, EMBED)
        self.decoder = nn.Sequential(nn.ConvTranspose2d(1024, 128, kernel_size=5, stride=2, padding=0),
                                     nn.ReLU(),
                                     nn.ConvTranspose2d(128, 64, kernel_size=5, stride=2, padding=0),
                                     nn.ReLU(),
                                     nn.ConvTranspose2d(64, 32, kernel_size=6, stride=2, padding=0),
                                     nn.ReLU(),
                                     nn.ConvTranspose2d(32, 3, kernel_size=6, stride=2, padding=0),
                                     nn.Sigmoid())
        # previous (h, z) + action → GRU → new h → prior (blind) and posterior (with the frame) → sample z → new state
        self.action_in = nn.Linear(Z_SIZE + ACTION, HIDDEN) # what i had + what i did -> input to gru
        self.gru = nn.GRUCell(HIDDEN, H_SIZE) # takes the output of action_in
        self.prior = nn.Sequential(nn.Linear(H_SIZE, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 2*Z_SIZE))
        self.posterior = nn.Sequential(nn.Linear(H_SIZE+EMBED, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 2*Z_SIZE))

    # ------------------------------------------------------------------ pictures
    def encode(self, frames):
        """frames (B, T, 3, 64, 64) -> embeds (B, T, EMBED)"""
        stacked_frames = frames.reshape(frames.size(0) * frames.size(1), 3, 64, 64)
        encoded = self.encoder(stacked_frames) # gives (512, 1024)
        return encoded.reshape(frames.size(0), frames.size(1), -1)

    def decode(self, h, z):
        """h (B, T, H_SIZE), z (B, T, Z_SIZE) -> pictures (B, T, 3, 64, 64)"""
        joined = torch.cat((h,z), dim=-1) # gives (B,T,230)
        merged = joined.reshape(joined.size(0) * joined.size(1), joined.size(2))
        decoded = self.dec_in(merged) # gives (512, 1024)
        decoded = decoded.reshape(decoded.size(0), decoded.size(1), 1,1)
        decoded = self.decoder(decoded)
        return decoded.reshape(h.size(0), h.size(1), 3, 64, 64)

    # ------------------------------------------------------------------ one step
    def split_stats(self, x):
        """x (B, 2 * Z_SIZE) from the prior or posterior -> mean (B, Z_SIZE), spread (B, Z_SIZE)"""
        mean, raw_spread = torch.split(x, Z_SIZE, dim=-1)
        return mean, F.softplus(raw_spread) + MIN_SPREAD

    def step(self, h, z, action, embed=None):
        """One step forward.
        h (B, H_SIZE), z (B, Z_SIZE): the previous state
        action (B, ACTION): the action taken between the previous frame and this one
        embed (B, EMBED) or None: this frame, encoded. None means imagining (no frame).
        Returns: new h, new z, (prior mean, prior spread), (post mean, post spread) or None
        """
        z_and_action = torch.cat((z, action), dim=-1)
        gru_in = F.relu(self.action_in(z_and_action))
        h_new = self.gru(gru_in, h)
        prior_mean, prior_spread = self.split_stats(self.prior(h_new))
        if embed is None:
            z_new = prior_mean + prior_spread * torch.randn_like(prior_mean) # reparam trick: z=m+s*epsilon
            post = None
        else:
            posterior_mean, posterior_spread = self.split_stats(self.posterior(torch.cat((h_new, embed), dim=-1)))
            z_new = posterior_mean + posterior_spread * torch.randn_like(posterior_mean)
            post = (posterior_mean, posterior_spread)
        return h_new, z_new, (prior_mean, prior_spread), post

    # ------------------------------------------------------------------ many steps
    def observe(self, frames, actions):
        """Watch real frames: z comes from the posterior at every step.
        frames (B, T, 3, 64, 64), actions (B, T, 3)
        actions[:, t] is the action taken ON frame t, which leads to frame t+1.
        Returns a dict of tensors, each stacked over time:
            "h" (B, T, H_SIZE), "z" (B, T, Z_SIZE),
            "prior_mean", "prior_spread", "post_mean", "post_spread" (B, T, Z_SIZE)
        """
        encoded_frames = self.encode(frames)
        h = torch.zeros(frames.size(0), H_SIZE).to(encoded_frames.device)
        z = torch.zeros(frames.size(0), Z_SIZE).to(encoded_frames.device)

        lists = {"h": [], "z": [], "prior_mean": [], "prior_spread": [], "post_mean": [], "post_spread": []}
        for t in range(frames.size(1)):
            if t == 0:
                current_action = torch.zeros_like(actions[:, 0])
            else:
                current_action = actions[:,t-1]

            h, z, (prior_mean, prior_spread), (post_mean, post_spread) = self.step(h, z, current_action, encoded_frames[:, t])
            lists["h"].append(h)
            lists["z"].append(z)
            lists["prior_mean"].append(prior_mean)
            lists["prior_spread"].append(prior_spread)
            lists["post_mean"].append(post_mean)
            lists["post_spread"].append(post_spread)

        return {key: torch.stack(values, dim=1) for key, values in lists.items()}


    def imagine(self, h, z, actions):
        """Imagine without frames: z comes from the prior at every step.
        h (B, H_SIZE), z (B, Z_SIZE): the state to start from (the last watched one)
        actions (B, K, 3): actions[:, k] leads to the k-th imagined frame
        Returns: hs (B, K, H_SIZE), zs (B, K, Z_SIZE)
        """
        hs, zs = [], []
        for k in range(actions.size(1)):
            h, z, _, _ = self.step(h, z, actions[:, k])
            hs.append(h)
            zs.append(z)
        return torch.stack(hs, dim=1), torch.stack(zs, dim=1)


def rssm_loss(pictures, frames, out):
    """pictures, frames (B, T, 3, 64, 64); out: the dict from observe.
    Returns total loss, reconstruction part, KL part (three one-number tensors)."""
    reconstruction = ((pictures-frames) ** 2).sum(dim=(2, 3, 4)).mean() # (B,T,3,64,64) -> (B,T)
    d_prior = Normal(out["prior_mean"], out["prior_spread"])
    d_post = Normal(out["post_mean"], out["post_spread"])
    kl_loss = kl_divergence(d_post, d_prior).sum(dim=-1).clamp(min=FREE_NATS).mean()
    return reconstruction+kl_loss, reconstruction, kl_loss


if __name__ == "__main__":
    model = RSSM()
    frames = torch.rand(2, 32, 3, 64, 64)
    actions = torch.rand(2, 32, 3)
    print(f"{sum(p.numel() for p in model.parameters()):,} weights")

    # test 1 (after TODOs 1-3): encode and decode
    embeds = model.encode(frames)
    print("embeds", tuple(embeds.shape), "should be (2, 32, 1024)")
    pictures = model.decode(torch.zeros(2, 32, H_SIZE), torch.zeros(2, 32, Z_SIZE))
    print("pictures", tuple(pictures.shape), "should be (2, 32, 3, 64, 64)")

    # test 2 (after TODOs 4-7): watch a whole window
    out = model.observe(frames, actions)
    for k, v in out.items():
        print(k, tuple(v.shape))

    # test 3 (after TODO 8): watch 5, imagine 50
    out = model.observe(frames[:, :5], actions[:, :5])
    hs, zs = model.imagine(out["h"][:, -1], out["z"][:, -1], torch.rand(2, 50, 3))
    print("imagined", tuple(hs.shape), tuple(zs.shape), "should be (2, 50, 200) (2, 50, 30)")

    # test 4 (after TODO 9): the loss
    out = model.observe(frames, actions)
    total, recon, kl = rssm_loss(model.decode(out["h"], out["z"]), frames, out)
    print(f"total {total.item():.1f} = reconstruction {recon.item():.1f} + KL {kl.item():.2f}")
