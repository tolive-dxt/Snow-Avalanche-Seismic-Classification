# ANN-ReAttention.py
"""
OAON-ReAttention：在 OAON 基础上移除 Attention。
保留：CNN 前端 + row_lstm/col_lstm(BiLSTM) + fc1/fc2/dropout
移除：row_attn / col_attn（用 mean pooling 代替）

随机参数一致性：
按 OAON 构造顺序，先用 Attention(768) 构造两个"占位 Attention"（构造后丢弃，
不入 state_dict），消耗与 OAON 相同的 RNG，从而使后续构造的
fc1 / fc2 与 OAON 同名层初始权重逐位一致。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    """结构与 OAON 相同（此处仅用于占位对齐 RNG）。"""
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


class WaveCNN2D_ReAttention(nn.Module):
    def __init__(self):
        super(WaveCNN2D_ReAttention, self).__init__()

        # ---------- 与 OAON 完全相同的 CNN 前端 ----------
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

        self.freq_attn = FrequencyAttention(96)

        dummy = torch.zeros(1, 1, 16, 16)
        out = self._forward_cnn(dummy)
        b, c, h, w = out.shape
        self.row_lstm_input = w * c
        self.col_lstm_input = h * c

        # ---------- 与 OAON 完全相同的 LSTM ----------
        self.row_lstm = nn.LSTM(self.row_lstm_input, 384, 2,
                                bidirectional=True, batch_first=True, dropout=0.5)
        self.col_lstm = nn.LSTM(self.col_lstm_input, 384, 2,
                                bidirectional=True, batch_first=True, dropout=0.5)

        # ---------- 占位 Attention：对齐 RNG 后丢弃 ----------
        _ = Attention(768)
        _ = Attention(768)

        self.freq_weight = 1.5
        self.amp_weight = 1.0

        # ---------- 与 OAON 完全相同的分类头 ----------
        self.fc1 = nn.Linear(768 * 2, 384)
        self.fc2 = nn.Linear(384, 2)
        self.dropout = nn.Dropout(0.5)

    def _forward_cnn(self, x):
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
        x = self.freq_attn(x)

        x = x.view(b, w, 96, h).permute(0, 2, 3, 1).contiguous()
        return x

    def forward(self, x):
        x = self._forward_cnn(x)
        b, c, h, w = x.shape

        row_seq = x.permute(0, 2, 1, 3).contiguous().view(b, h, -1)
        row_out, _ = self.row_lstm(row_seq)         # [b, h, 768]
        row_feat = row_out.mean(dim=1)              # mean pooling 代替 Attention

        col_seq = x.permute(0, 3, 1, 2).contiguous().view(b, w, -1)
        col_out, _ = self.col_lstm(col_seq)         # [b, w, 768]
        col_feat = col_out.mean(dim=1)

        row_feat = row_feat * self.freq_weight
        col_feat = col_feat * self.amp_weight

        feat = torch.cat([row_feat, col_feat], dim=1)
        x = F.relu(self.fc1(feat))
        x = self.dropout(x)
        x = self.fc2(x)
        return x