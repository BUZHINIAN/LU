"""Small, independent 1D adaptations for the catalog-module screening."""
from types import SimpleNamespace

import torch
from torch import nn
from catalog_sources import Adaptive_Spectral_Block, AdpWaveletBlock, ICB, OS_block


def pooled_energy(x):
    return x.reshape(x.shape[0], x.shape[1], 4, -1).square().mean(-1).flatten(1)


class SpectralGate(nn.Module):
    """ASB-inspired learned soft threshold on the waveform magnitude spectrum."""
    width = 26

    def __init__(self):
        super().__init__()
        self.threshold = nn.Parameter(torch.tensor(-3.0))
        self.gain = nn.Parameter(torch.ones(self.width))
        self.register_buffer("window", torch.hann_window(512, periodic=False))

    def forward(self, x):
        # At the fixed 130 ns analysis length, bins 10–35 span roughly 77–269 MHz.
        amplitude = torch.fft.rfft(x[:, 0]*self.window).abs()
        amplitude = amplitude[:, 10:36]
        relative = amplitude/amplitude.amax(-1, keepdim=True).clamp_min(1e-8)
        gate = torch.sigmoid(16*(relative-self.threshold.sigmoid()))
        return relative*gate*self.gain


class MultiKernel(nn.Module):
    """OS-inspired parallel 1D filters on short and long parts of the wave packet."""
    width = 24

    def __init__(self):
        super().__init__()
        self.bank = nn.ModuleList(nn.Conv1d(1, 2, k, padding=k//2) for k in (3, 15, 31))

    def forward(self, x):
        return pooled_energy(torch.cat([torch.tanh(conv(x)) for conv in self.bank], dim=1))


class Lifting(nn.Module):
    """Two levels of learned predict/update lifting, inspired by AdaWaveNet."""
    width = 12

    def __init__(self):
        super().__init__()
        self.predictors = nn.ModuleList(nn.Conv1d(1, 1, 3, padding=1, bias=False) for _ in range(2))
        self.updaters = nn.ModuleList(nn.Conv1d(1, 1, 3, padding=1, bias=False) for _ in range(2))
        with torch.no_grad():
            for predict, update in zip(self.predictors, self.updaters):
                predict.weight.zero_()
                update.weight.zero_()
                predict.weight[0, 0, 1] = 1
                update.weight[0, 0, 1] = .5

    def forward(self, x):
        energies = []
        for predict, update in zip(self.predictors, self.updaters):
            even, odd = x[..., ::2], x[..., 1::2]
            detail = odd-predict(even)
            x = even+update(detail)
            energies.append(pooled_energy(detail))
        return torch.cat([*energies, pooled_energy(x)], dim=1)


class TSLAAttachment(nn.Module):
    width = 32

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv1d(1, 8, 5, padding=2)
        self.input_norm = nn.LayerNorm(8)
        self.spectral = Adaptive_Spectral_Block(8)
        self.spectral_norm = nn.LayerNorm(8)
        self.convolution = ICB(8, 16)

    def forward(self, x):
        z = self.stem(x).transpose(1, 2)
        filtered = self.spectral(self.input_norm(z))
        mixed = self.convolution(self.spectral_norm(filtered))
        return pooled_energy((z+mixed).transpose(1, 2))


class OSAttachment(nn.Module):
    width = 32

    def __init__(self):
        super().__init__()
        self.block = OS_block([[(1, 2, k) for k in (1, 3, 7, 17)],
                               [(8, 2, k) for k in (1, 3, 7, 17)],
                               [(8, 4, 1), (8, 4, 2)]])

    def forward(self, x):
        return pooled_energy(self.block(x))


class WaveletAttachment(nn.Module):
    width = 32

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv1d(1, 4, 5, padding=2)
        cfg = SimpleNamespace(enc_in=4, lifting_kernel_size=4, regu_details=0., regu_approx=0.)
        self.block = AdpWaveletBlock(cfg, input_size=512)

    def forward(self, x):
        approximation, _, detail = self.block(self.stem(x))
        return pooled_energy(torch.cat((approximation, detail), dim=1))


ENCODERS = {
    "asb_residual": SpectralGate, "os_residual": MultiKernel, "wavelet_residual": Lifting,
    "tsla_attachment": TSLAAttachment, "os_attachment": OSAttachment, "wavelet_attachment": WaveletAttachment,
}


def make_catalog_regressor(method):
    encoder = ENCODERS[method]()
    return nn.Sequential(encoder, nn.Linear(encoder.width, 12), nn.GELU(), nn.Linear(12, 1), nn.Flatten(0))
