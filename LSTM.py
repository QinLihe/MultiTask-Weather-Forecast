import torch
import torch.nn as nn

class LSTM(nn.Module):
    def __init__(self,dropout=0.5):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=11,
            hidden_size=256,
            num_layers=3,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout),

            nn.Linear(256, 41),
        )

    def forward(self, x, h=None, c=None):
        if h is None or c is None:
            state = None
        else:
            state = (h, c)
        x, (h, c) = self.lstm(x, state)
        y = self.fc(x)
        return y, h, c

if __name__ == '__main__':
    x = torch.rand(7, 12, 11)
    model = LSTM()
    y, h, c = model(x)
    print(y.shape)
    print(c.shape)
    print(h.shape)