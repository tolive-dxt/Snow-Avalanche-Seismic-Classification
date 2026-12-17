#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
TAE_origin.py
=============================================================================
为 origin 数据（每个样本 = 单列 256 点时序信号）专门适配的
Temporal AutoEncoder (TAE)。

为什么需要这个文件？
    作者原版 models/TAE.py + models/TAE_Modules.py 的默认结构是
    Conv1d(kernel=20, stride=10) × 3 层 + LSTM。该结构对输入长度有很高
    的下限要求：256 点经过 3 次 stride=10 卷积后长度会被压缩到 0，
    无法前向传播（即 "Calculated padded input size per channel" 报错）。
    原脚本被迫把 256 点补零到 1000/2000，导致 ~87% 输入是零、模型主要
    在学重建零 —— 这是错误的。

    本模块按用户要求“以 256 点真实样本为准”重新设计结构：
      - 小卷积核、小步长，使 256 点能正常通过 3 层卷积
        256 -> 128 -> 64 -> 32
      - 保留论文精髓：时序卷积提取 + LSTM 瓶颈 + 自重建 + 随机森林分类
      - 对称转置卷积，精确重建回 256 长度（不做任何补零）
      - 接口与原 TAE 一致：fit(sample) / forward(sample)->(recon,feat,target)
        / predict(sample)，并暴露 .encoder / .decoder 供结构说明打印

超参数（尽量沿用 selected_tae 的精神，仅调整与“序列长度”强相关的部分）：
    lr=1e-4, batch=128, epochs=120, feature_dim=32, activation='leaky_relu',
    batch_dist=0.6, aug=0(256点无法窗口平移增广),
    kernel_size=7, stride=2, padding=3   <- 为适配 256 点而设（原版为 20/10）
    通道基宽 base=16 -> 编码器通道 [16, 32, 64]（原版为 [32,64,128]，因
    原版 stride=10 时通道基宽被 st_lay_map 放大到 32）
=============================================================================
"""

import torch
from torch import nn


class _LSTMWrap(nn.Module):
    """把 Conv1d 输出 (batch, channels, length) 送进 LSTM，返回最后时刻隐状态。

    等价于作者 TAE_Modules.LSTM(type='output')：在内部做维度转置，
    对自身 forward 的输入形状透明，因此可直接放进 nn.Sequential。
    """

    def __init__(self, in_channels, out_channels, device=None):
        super().__init__()
        self.in_channels = in_channels
        self.lstm = nn.LSTM(input_size=in_channels, hidden_size=out_channels,
                           batch_first=True)
        self.out_channels = out_channels

    def forward(self, x):
        # x: (batch, channels, length)
        if x.shape[1] == self.in_channels:
            x = torch.transpose(x, 1, 2)          # -> (batch, length, channels)
        out, (h_n, _) = self.lstm(x)
        return h_n[-1, :, :]                       # -> (batch, out_channels)


def _conv_out_len(L, k, s, p):
    """Conv1d / ConvTranspose1d(output_padding=0) 的输出长度。"""
    return (L + 2 * p - k) // s + 1


class TAE256(nn.Module):
    def __init__(self, hidden_dim=1.0, feature_dim=32, kernel_size=7, stride=2,
                 activation_fct='leaky_relu', learning_rate=1e-4,
                 in_length=256, device=None):
        super().__init__()
        self.feature_dim = feature_dim
        self.in_length = in_length

        # 激活函数
        if activation_fct == 'leaky_relu':
            act = nn.LeakyReLU()
        elif activation_fct == 'tanh':
            act = nn.Tanh()
        else:
            act = nn.ReLU()

        k, s = kernel_size, stride
        p = (k - 1) // 2            # 使卷积在 stride=2 时大致“减半”长度
        self.kernel_size = k
        self.stride = s
        self.padding = p

        # 通道基宽：原 selected_tae 的 hidden_dim=1.0 在 stride=10 时被
        # st_lay_map[10][1]=32 放大为 32；此处对 256 点用 16 作为基宽，
        # 三层通道 [16, 32, 64]，规模与原版 [32,64,128] 同量级。
        base = max(8, int(16 * hidden_dim))
        self.filters = [base * (2 ** i) for i in range(3)]   # [16, 32, 64]

        # ---------------- 编码器 ----------------
        enc_modules = []
        ch = 1
        cur_len = in_length
        self.enc_lengths = [cur_len]
        for c in self.filters:
            enc_modules.append(nn.Sequential(
                nn.Conv1d(ch, c, kernel_size=k, stride=s, padding=p),
                nn.BatchNorm1d(c),
                act,
            ))
            ch = c
            cur_len = _conv_out_len(cur_len, k, s, p)
            self.enc_lengths.append(cur_len)
        self.enc_lengths = self.enc_lengths[1:]      # 每层卷积后的长度: [128,64,32]
        self.latent_length = self.enc_lengths[-1]    # 32
        enc_modules.append(_LSTMWrap(self.filters[-1], feature_dim))
        self.encoder = nn.Sequential(*enc_modules)

        # ---------------- 解码器 ----------------
        # 目标长度：编码器各层长度的镜像（不含 LSTM 那层）
        target_lengths = self.enc_lengths[::-1]      # [32, 64, 256]? 见下
        # 注意：enc_lengths = [L1, L2, L3]，对应 3 个卷积层后长度。
        # 解码器 Transpose 的“目标长度”应为反向的卷积前长度：
        #   Transpose0 输入 latent(=L3=32) -> 目标 L2(=64)
        #   Transpose1 输入 L2(=64)          -> 目标 L1(=128)
        #   Transpose2 输入 L1(=128)         -> 目标 in_length(=256)
        dec_targets = [self.enc_lengths[-2], self.enc_lengths[-3], in_length]
        # 计算每层 ConvTranspose1d 的 output_padding，使其精确达到目标长度
        opads = []
        prev = self.latent_length
        for tgt in dec_targets:
            # out_len = (prev-1)*s - 2p + k + opad  ==  tgt
            opad = tgt - ((prev - 1) * s - 2 * p + k)
            assert 0 <= opad < s, f'output_padding={opad} 超出 [0,{s})，结构不兼容'
            opads.append(int(opad))
            prev = tgt

        dec_channels = self.filters[::-1]            # [64, 32, 16]
        dec_modules = []
        ch = feature_dim
        for i, c in enumerate(dec_channels):
            dec_modules.append(nn.Sequential(
                nn.ConvTranspose1d(ch, c, kernel_size=k, stride=s, padding=p,
                                   output_padding=opads[i]),
                nn.BatchNorm1d(c),
                act,
            ))
            ch = c
        dec_modules.append(nn.Sequential(
            nn.Conv1d(ch, 1, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
        ))
        self.decoder = nn.Sequential(*dec_modules)

        self.criterion = nn.MSELoss()
        params = list(self.encoder.parameters()) + list(self.decoder.parameters())
        self.optimizer = torch.optim.Adam(params, lr=learning_rate)

        if device is not None and torch.cuda.is_available():
            self.encoder.cuda(device)
            self.decoder.cuda(device)
            self.criterion.cuda(device)

    # ---------------- 与原 TAE 一致的接口 ----------------
    def unwrap_sample(self, sample):
        x = sample['temporal input']
        return x, x

    def forward(self, sample):
        x, target = self.unwrap_sample(sample)
        feat = self.encoder(x)                       # (batch, feature_dim)
        decoder_input = feat.unsqueeze(-1).repeat(1, 1, self.latent_length)
        x_hat = self.decoder(decoder_input)
        return x_hat, feat, target

    def fit(self, sample):
        recon, feat, target = self.forward(sample)
        loss = self.criterion(recon, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss

    def predict(self, sample):
        recon, feat, target = self.forward(sample)
        loss = self.criterion(recon, target)
        return loss, recon, feat, target
