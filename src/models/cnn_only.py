# CNN.py
"""
OAON-CNN-Only：在 OAON（CNN-LSTM-Attention-OAON）基础上【同时去除三样】：
  1) 前端 FrequencyAttention（freq_attn）—— 前端通道注意力
  2) BiLSTM（row_lstm / col_lstm）
  3) row_attn / col_attn
仅保留：纯 CNN 卷积前端 + mean pooling + fc1/fc2/dropout。

保留：
  - conv1/bn1/pool + freq_conv1d_* + freq_conv3/5/7（无 freq_attn）
  - freq_weight / amp_weight / fc1(1536→384) / fc2(384→2) / dropout

随机参数一致性（关键）：
按 OAON 的构造顺序，依次构造占位层（构造后立即丢弃，不入 state_dict）：
  1) 占位 FrequencyAttention(96)   —— 对齐 OAON 的 freq_attn（前端注意力）
  2) dummy forward 探测形状
  3) 占位 nn.LSTM(row) + nn.LSTM(col)
  4) 占位 Attention(768) x2
这样 RNG 消耗序列与 OAON 完全相同，fc1/fc2 与 OAON 同名层初始权重逐位一致。
（验证方式见主流程 get_oaon_shared_checksum_cnn，已把 freq_attn.* 也加入排除集。）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    """与 OAON 相同（此处仅用于占位对齐 RNG）。"""
    def __init__(self, hidden_dim):
        super(Attention, self).__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, lstm_output):
        attn_weights = self.attn(lstm_output)
        attn_weights = torch.softmax(attn_weights, dim=1)
        return torch.sum(lstm_output * attn_weights, dim=1)


class FrequencyAttention(nn.Module):
    """与 OAON 相同（此处仅用于占位对齐 RNG）。"""
    def __init__(self, channels, reduction=16):
        super(FrequencyAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Conv1d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels // reduction, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(self.avg_pool(x))


class WaveCNN2D_CNN(nn.Module):
    """OAON-CNN-Only：纯 CNN + mean pooling + fc1/fc2（二分类）。"""

    def __init__(self):
        super(WaveCNN2D_CNN, self).__init__()

        # ---------- CNN 前端（无 freq_attn）----------
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool = nn.MaxPool2d(2)

        self.freq_conv1d_1 = nn.Conv1d(16, 32, kernel_size=5, padding=2)
        self.freq_bn1d_1 = nn.BatchNorm1d(32)
        self.freq_conv1d_2 = nn.Conv1d(32, 64, kernel_size=5, padding=2)
        self.freq_bn1d_2 = nn.BatchNorm1d(64)
        self.freq_conv1d_3 = nn.Conv1d(64, 96, kernel_size=5, padding=2)
        self.freq_bn1d_3 = nn.BatchNorm1d(96)

        self.freq_conv3 = nn.Conv1d(96, 96, kernel_size=3, padding=1)
        self.freq_conv5 = nn.Conv1d(96, 96, kernel_size=5, padding=2)
        self.freq_conv7 = nn.Conv1d(96, 96, kernel_size=7, padding=3)

        # ---------- 占位 FrequencyAttention：对齐 RNG 后丢弃 ----------
        _ = FrequencyAttention(96)

        # dummy forward 探测形状（与 OAON 顺序一致：在 freq_attn 之后）
        dummy = torch.zeros(1, 1, 16, 16)
        out = self._forward_cnn(dummy)
        b, c, h, w = out.shape
        row_lstm_input = w * c   # 768
        col_lstm_input = h * c   # 768

        # ---------- 占位 LSTM：对齐 RNG 后丢弃 ----------
        _ = nn.LSTM(row_lstm_input, 384, 2, bidirectional=True,
                    batch_first=True, dropout=0.5)
        _ = nn.LSTM(col_lstm_input, 384, 2, bidirectional=True,
                    batch_first=True, dropout=0.5)

        # ---------- 占位 Attention：对齐 RNG 后丢弃 ----------
        _ = Attention(768)
        _ = Attention(768)

        # ---------- 超参与分类头（与 OAON 完全相同）----------
        self.freq_weight = 1.5
        self.amp_weight = 1.0

        self.fc1 = nn.Linear(768 * 2, 384)
        self.fc2 = nn.Linear(384, 2)
        self.dropout = nn.Dropout(0.5)

    def _forward_cnn(self, x):
        """纯 CNN 前端（无 freq_attn）。"""
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        b, c, h, w = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(b * w, c, h)

        x = F.relu(self.freq_bn1d_1(self.freq_conv1d_1(x)))
        x = F.relu(self.freq_bn1d_2(self.freq_conv1d_2(x)))
        x = F.relu(self.freq_bn1d_3(self.freq_conv1d_3(x)))

        x3 = F.relu(self.freq_conv3(x))
        x5 = F.relu(self.freq_conv5(x))
        x7 = F.relu(self.freq_conv7(x))
        x = x + x3 + x5 + x7
        # 无 freq_attn（前端通道注意力已去除）

        x = x.view(b, w, 96, h).permute(0, 2, 3, 1).contiguous()
        return x

    def forward(self, x):
        x = self._forward_cnn(x)
        b, c, h, w = x.shape

        # 无 LSTM + 无 Attention：直接对 CNN 输出的 row/col 序列做 mean pooling
        row_seq = x.permute(0, 2, 1, 3).contiguous().view(b, h, -1)   # [b, h, 768]
        row_feat = row_seq.mean(dim=1)                                # [b, 768]

        col_seq = x.permute(0, 3, 1, 2).contiguous().view(b, w, -1)   # [b, w, 768]
        col_feat = col_seq.mean(dim=1)                                # [b, 768]

        row_feat = row_feat * self.freq_weight
        col_feat = col_feat * self.amp_weight

        feat = torch.cat([row_feat, col_feat], dim=1)                 # [b, 1536]
        x = F.relu(self.fc1(feat))
        x = self.dropout(x)
        x = self.fc2(x)                                               # [b, 2]
        return x