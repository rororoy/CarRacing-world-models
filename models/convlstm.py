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

if __name__ == "__main__":
    cell = ConvLSTMCell(in_channels=67, hidden_channels=64) # 64 picture features + 3 action channels
    x = torch.rand(16, 67, 16, 16) # a batch of 16 inputs
    h = torch.zeros(16, 64, 16, 16)
    c = torch.zeros(16, 64, 16, 16)
    h, c = cell(x, h, c)
    print(h.shape, c.shape)