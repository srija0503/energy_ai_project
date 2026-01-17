import torch
import torch.nn as nn

class LoadPredictor(nn.Module):
    def __init__(self, input_size=1, hidden_size=32):
        super().__init__()  # VERY IMPORTANT

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x shape: (batch, time_steps, features)
        out, _ = self.gru(x)          # (batch, time, hidden)
        out = out[:, -1, :]           # last timestep
        out = self.fc(out)            # (batch, 1)
        return out
