#!/usr/bin/env python3
"""CRNN + CTC 蒙古文文本行识别模型（v3）。

相对 v2 的改动（针对实测失败点）：
1. 宽度下采样 4x -> 2x。竖排词条长度方向信息密度高，2 个字母的短词
   在 4x 下只有 5 帧，CTC 会把相邻字母峰合并，表现为「漏字」
   （ᠳᠤ -> ᠳ）。2x 后帧数翻倍，短词才够分。
2. 加入 SE（通道注意力）模块，强化「哪一列有笔画」的判别。
3. img_h 默认 56，给上伸/下伸部留余量。
4. 分类头前加 dropout，抑制在 2 万级数据上的过拟合。

输入：旋转后的横排文本行（H=img_h，宽度可变）
输出：(T,B,C) 的 logits，配合 CTCLoss。
"""
import torch
import torch.nn as nn


class SEBlock(nn.Module):
    """通道注意力：按全局池化后的响应重标定每个卷积通道。"""

    def __init__(self, ch, r=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(ch, max(8, ch // r)), nn.ReLU(inplace=True),
            nn.Linear(max(8, ch // r), ch), nn.Sigmoid(),
        )

    def forward(self, x):
        w = x.mean(dim=(2, 3))
        w = self.fc(w).view(x.size(0), -1, 1, 1)
        return x * w


def _block(cin, cout, pool, se=False):
    layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False),
              nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    if se:
        layers.append(SEBlock(cout))
    if pool is not None:
        layers.append(nn.MaxPool2d(pool, pool))
    return layers


class CRNN(nn.Module):
    def __init__(self, n_classes, img_h=56, nc=1, hidden=256, width_stride=2):
        super().__init__()
        self.img_h = img_h
        # 高度：56 -> 28 -> 14 -> 7 -> 4 -> 2（最后自适应压到 1）
        # 宽度：仅第一层下采样 2x，其余 (2,1) 不再压宽度
        self.cnn = nn.Sequential(
            *_block(nc, 64, (2, 2)),
            *_block(64, 128, (2, 1)),
            *_block(128, 256, (2, 1), se=True),
            *_block(256, 256, (2, 1)),
            *_block(256, 512, (2, 1), se=True),
            *_block(512, 512, None, se=True),   # 最后一层不再降高，避免 1px 被池化掉
        )
        self.rnn = nn.LSTM(512, hidden, bidirectional=True, num_layers=2,
                           batch_first=True, dropout=0.2)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(hidden * 2, n_classes)
        self.width_stride = width_stride

    def forward(self, x):
        # x: (B, 1, H, W)
        f = self.cnn(x)                                              # (B,512,H',W')
        f = torch.nn.functional.adaptive_avg_pool2d(f, (1, f.size(3)))  # (B,512,1,W')
        f = f.squeeze(2).permute(0, 2, 1)                             # (B,W',512)
        t, _ = self.rnn(f)                                            # (B,W',2H)
        out = self.head(self.drop(t))                                 # (B,W',C)
        return out.permute(1, 0, 2)                                   # (T,B,C)


def ctc_decode(logits, idx2char, blank=0):
    """贪心解码（推理用），直接输出含控制符的 Unicode 字符串。"""
    _, pred = logits.max(dim=-1)
    out, prev = [], -1
    for i in pred.tolist():
        if i != prev and i != blank:
            out.append(idx2char.get(i, ""))
        prev = i
    return "".join(out)
