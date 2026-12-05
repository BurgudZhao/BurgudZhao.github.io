"""v2 架构快照（宽度 4x 下采样），仅用于复现旧检查点的推理与对比。"""
import torch
import torch.nn as nn


class CRNNv2(nn.Module):
    def __init__(self, n_classes, img_h=48, nc=1, hidden=256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(nc, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(), nn.MaxPool2d((2, 1), (2, 1)),
        )
        self.rnn = nn.LSTM(512, hidden, bidirectional=True, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Linear(hidden * 2, n_classes)

    def forward(self, x):
        f = self.cnn(x)
        f = torch.nn.functional.adaptive_avg_pool2d(f, (1, f.size(3)))
        f = f.squeeze(2).permute(0, 2, 1)
        t, _ = self.rnn(f)
        return self.head(t).permute(1, 0, 2)
