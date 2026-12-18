"""Model A: a ConvLSTM that predicts the next frame in pixels"""
import torch
import torch.nn as nn


class ConvLSTMCell(nn.Module):
    """One step of a ConvLSTM
    input, h and c are all grids of shape (channels, 16, 16)."""

    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.hidden_channels = hidden_channels
        # one convolution computes all 4 gates at once, from the input and the old h together.
        self.conv = nn.Conv2d(in_channels + hidden_channels, 4 * hidden_channels,
                              kernel_size=3, padding=1)

    def forward(self, x, h, c):
        xandh = torch.cat((x,h), dim=1)
        i,f,o,g = torch.chunk(self.conv(xandh), 4, dim=1)
        c_new = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h_new = torch.sigmoid(o) * torch.tanh(c_new)
        return h_new, c_new


class ConvLSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
                                     nn.ReLU(),
                                     nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
                                     nn.ReLU())
        self.decoder = nn.Sequential(nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
                                     nn.ReLU(),
                                     nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
                                     nn.Sigmoid())
        self.cell = ConvLSTMCell(67, 64)

    def forward(self, frames, actions, n_context=None):
        batch_size, timesteps = frames.shape[:2]
        h = torch.zeros(batch_size, self.cell.hidden_channels, 16, 16, device=frames.device)
        c = torch.zeros(batch_size, self.cell.hidden_channels, 16, 16, device=frames.device)
        predictions = []
        for t in range(timesteps-1):
            if n_context is None or t < n_context: # range of real frames to train on
                frame_t = frames[:,t]
            else:
                frame_t = predictions[-1]

            actions_t = actions[:, t]  # (B, 3)
            actions_t = actions_t[:, :, None, None].expand(-1, -1, 16, 16)  # (B, 3, 16, 16)
            encoded = self.encoder(frame_t)
            x = torch.cat((encoded,actions_t), dim=1)
            h, c = self.cell(x, h, c)
            predictions.append(self.decoder(h))
        predictions_stack = torch.stack(predictions, dim=1) # (B, 3, 64, 64) x t-1 -> (B, t-1, 3, 64, 64)
        return predictions_stack

if __name__ == "__main__":
    cell = ConvLSTMCell(in_channels=67, hidden_channels=64) # 64 picture features + 3 action channels
    x = torch.rand(16, 67, 16, 16) # a batch of 16 inputs
    h = torch.zeros(16, 64, 16, 16)
    c = torch.zeros(16, 64, 16, 16)
    h, c = cell(x, h, c)
    print(h.shape, c.shape)

    model = ConvLSTMModel()
    frames = torch.rand(2, 32, 3, 64, 64)
    actions = torch.rand(2, 32, 3)
    predictions_n = model(frames, actions, n_context=None)
    predictions_5 = model(frames, actions, n_context=5)
    print(predictions_n.shape, predictions_5.shape)
    first5 = (predictions_n[:, :5] - predictions_5[:, :5]).abs().max().item()
    after5 = (predictions_n[:, 5:] - predictions_5[:, 5:]).abs().max().item()
    print(f"first 5 steps differ by {first5:.6f} (should be 0)")
    print(f"later steps differ by {after5:.6f} (should be above 0)")
    print(f"{sum(p.numel() for p in model.parameters()):,} weights")

