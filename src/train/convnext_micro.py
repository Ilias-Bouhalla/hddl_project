from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class RunConfig:
    run_id: str
    kernel_size: int
    dilation: int
    depthwise: bool
    description: str


RUN_CONFIGS: dict[str, RunConfig] = {
    "R1": RunConfig("R1", kernel_size=3,  dilation=1, depthwise=True,  description="Baseline 3x3 DW"),
    "R2": RunConfig("R2", kernel_size=7,  dilation=1, depthwise=True,  description="Noyau 7x7 DW"),
    "R3": RunConfig("R3", kernel_size=13, dilation=1, depthwise=True,  description="Noyau 13x13 DW"),
    "R4": RunConfig("R4", kernel_size=31, dilation=1, depthwise=True,  description="Noyau 31x31 DW"),
    "R5": RunConfig("R5", kernel_size=3,  dilation=6, depthwise=True,  description="3x3 DW dilaté (d=6, RF=R3)"),
    "R6": RunConfig("R6", kernel_size=3,  dilation=1, depthwise=False, description="3x3 Dense (vs R1 DW)"),
}


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvNeXtMicroBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        kernel_size: int = 3,
        dilation: int = 1,
        depthwise: bool = True,
        mlp_ratio: int = 4,
    ) -> None:
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        groups = dim if depthwise else 1
        self.spatial_conv = nn.Conv2d(
            dim, dim, kernel_size=kernel_size, padding=padding, dilation=dilation, groups=groups
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, dim * mlp_ratio)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(dim * mlp_ratio, dim)
        self.gamma = nn.Parameter(1e-6 * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.spatial_conv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pwconv2(self.act(self.pwconv1(x)))
        x = self.gamma * x
        return residual + x.permute(0, 3, 1, 2)


class ConvNeXtMicro(nn.Module):
    def __init__(
        self,
        num_classes: int = 100,
        depths: tuple[int, ...] = (2, 2, 4, 2),
        dims: tuple[int, ...] = (48, 96, 192, 384),
        kernel_size: int = 3,
        dilation: int = 1,
        depthwise: bool = True,
    ) -> None:
        super().__init__()
        self.depths = depths
        self.dims = dims
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.depthwise = depthwise

        self.downsample_layers = nn.ModuleList()
        self.downsample_layers.append(
            nn.Sequential(nn.Conv2d(3, dims[0], kernel_size=4, stride=4), LayerNorm2d(dims[0]))
        )
        for i in range(3):
            self.downsample_layers.append(
                nn.Sequential(LayerNorm2d(dims[i]), nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2))
            )

        self.stages = nn.ModuleList(
            [
                nn.Sequential(
                    *[
                        ConvNeXtMicroBlock(dims[i], kernel_size=kernel_size, dilation=dilation, depthwise=depthwise)
                        for _ in range(depths[i])
                    ]
                )
                for i in range(4)
            ]
        )
        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)
        self.head = nn.Linear(dims[-1], num_classes)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_features(x)
        x = self.norm(x.mean(dim=(-2, -1)))
        return self.head(x)


def theoretical_rf(cfg: RunConfig, depths: tuple[int, ...] = (2, 2, 4, 2)) -> int:
    rf = 1
    stride = 1
    # Stem: 4x4, stride 4
    rf += (4 - 1) * stride
    stride *= 4
    eff_k = cfg.dilation * (cfg.kernel_size - 1) + 1
    for stage_idx, n_blocks in enumerate(depths):
        if stage_idx > 0:
            rf += (2 - 1) * stride
            stride *= 2
        for _ in range(n_blocks):
            rf += (eff_k - 1) * stride
    return rf


def build_convnext_micro(run_id: str, num_classes: int = 100) -> ConvNeXtMicro:
    if run_id not in RUN_CONFIGS:
        raise ValueError(f"Run inconnu '{run_id}'. Choix: {list(RUN_CONFIGS)}")
    cfg = RUN_CONFIGS[run_id]
    return ConvNeXtMicro(
        num_classes=num_classes,
        kernel_size=cfg.kernel_size,
        dilation=cfg.dilation,
        depthwise=cfg.depthwise,
    )
