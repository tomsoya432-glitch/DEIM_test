import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval
from ..decoder.utils import get_activation

__all__ = ["HybridEncoder", "CrossGateFormer", "BrightnessPrior", "BrightnessGuidedFusion", "MeanFusion"]

def project_channels(c_in, c_out):
    if c_in == c_out:
        return nn.Identity()
    return nn.Conv2d(c_in, c_out, kernel_size=1, bias=False)


# ----------------------------------------------------------------------
# 跨尺度融合模块：保留原 D-FINE 编码器的基本结构
# ----------------------------------------------------------------------
class ConvNormAct(nn.Module):
    def __init__(self, c_in, c_out, k, stride=1, groups=1, act=None):
        super().__init__()
        self.conv = nn.Conv2d(
            c_in, c_out, k, stride=stride, padding=k // 2,
            groups=groups, bias=False,
        )
        self.norm = nn.BatchNorm2d(c_out)
        self.act = get_activation(act)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))

    @torch.no_grad()
    def convert_to_deploy(self):
        if isinstance(self.norm, nn.BatchNorm2d):
            self.conv = fuse_conv_bn_eval(self.conv, self.norm)
            self.norm = nn.Identity()


class VGGBlock(nn.Module):
    def __init__(self, channels, act="silu"):
        super().__init__()
        self.branch3 = ConvNormAct(channels, channels, 3)
        self.branch1 = ConvNormAct(channels, channels, 1)
        self.act = get_activation(act)
        self.reparam = None

    def forward(self, x):
        if self.reparam is not None:
            return self.act(self.reparam(x))
        return self.act(self.branch3(x) + self.branch1(x))

    @torch.no_grad()
    def convert_to_deploy(self):
        if self.reparam is not None:
            return

        self.branch3.convert_to_deploy()
        self.branch1.convert_to_deploy()
        conv3, conv1 = self.branch3.conv, self.branch1.conv

        conv3.weight.add_(F.pad(conv1.weight, (1, 1, 1, 1)))
        conv3.bias.add_(conv1.bias)
        self.reparam = conv3
        del self.branch3, self.branch1


class CSPLayer(nn.Module):
    def __init__(self, c_in, c_out, n, act="silu"):
        super().__init__()
        self.path1 = ConvNormAct(c_in, c_out, 1, act=act)
        self.path2 = ConvNormAct(c_in, c_out, 1, act=act)
        self.blocks = nn.Sequential(
            *(VGGBlock(c_out, act) for _ in range(n))
        )

    def forward(self, x):
        return self.blocks(self.path1(x)) + self.path2(x)


class RepNCSPELAN4(nn.Module):
    def __init__(self, c_in, c_out, c_split, c_mid, n, act="silu"):
        super().__init__()
        self.cv1 = ConvNormAct(c_in, c_split, 1, act=act)
        self.cv2 = nn.Sequential(
            CSPLayer(c_split // 2, c_mid, n, act),
            ConvNormAct(c_mid, c_mid, 3, act=act),
        )
        self.cv3 = nn.Sequential(
            CSPLayer(c_mid, c_mid, n, act),
            ConvNormAct(c_mid, c_mid, 3, act=act),
        )
        self.cv4 = ConvNormAct(c_split + 2 * c_mid, c_out, 1, act=act)

    def forward(self, x):
        a, b = self.cv1(x).chunk(2, dim=1)
        c = self.cv2(b)
        d = self.cv3(c)
        return self.cv4(torch.cat((a, b, c, d), dim=1))


class SCDown(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.pointwise = ConvNormAct(channels, channels, 1)
        self.depthwise = ConvNormAct(
            channels, channels, 3, stride=2, groups=channels
        )

    def forward(self, x):
        return self.depthwise(self.pointwise(x))


# ----------------------------------------------------------------------
# 亮度引导融合：仅替换低层 DBAF，CrossGateFormer 保持不变
# ----------------------------------------------------------------------
class BrightnessPrior(nn.Module):
    """VIS 亮度先验：局部(灰度+局部对比度) 与 全局(均值/方差) 双尺度，输出 [0,1] 的 VIS 可靠图。"""
    def __init__(self, hidden=32, beta=0.6, downsample=8):
        super().__init__()
        self.downsample = downsample
        self.beta_logit = nn.Parameter(torch.tensor(math.log(beta / (1 - beta))))
        self.local = nn.Sequential(
            nn.Conv2d(2, hidden, 3, padding=1, bias=False), nn.BatchNorm2d(hidden), nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False), nn.BatchNorm2d(hidden), nn.SiLU(inplace=True),
        )
        self.global_mlp = nn.Sequential(nn.Linear(2, hidden), nn.SiLU(inplace=True), nn.Linear(hidden, hidden))
        self.global_head = nn.Linear(hidden, 1)
        self.to_map = nn.Sequential(
            nn.Conv2d(hidden * 2, hidden, 1, bias=False), nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, 1), nn.Sigmoid(),
        )
        nn.init.zeros_(self.global_head.weight)   # 全局先验中性初始化 → 0.5
        nn.init.zeros_(self.global_head.bias)

    @torch.no_grad()
    def convert_to_deploy(self):
        if getattr(self, "deployed", False):
            return
        for conv_index in (0, 3):
            self.local[conv_index] = fuse_conv_bn_eval(
                self.local[conv_index], self.local[conv_index + 1]
            )
            self.local[conv_index + 1] = nn.Identity()
        self.deployed = True

    def forward(self, x_rgb, base_size=None):
        gray = 0.2989 * x_rgb[:, :1] + 0.5870 * x_rgb[:, 1:2] + 0.1140 * x_rgb[:, 2:3]
        g = F.avg_pool2d(gray, self.downsample)
        std = (F.avg_pool2d(gray.square(), self.downsample) - g.square()).clamp_min(1e-6).sqrt()
        m = g.mean((2, 3)); s = g.flatten(2).std(2, unbiased=False).clamp_min(1e-6)
        local_feat = self.local(torch.cat((g, std), 1))
        gemb = self.global_mlp(torch.cat((m, s), 1))
        local_map = self.to_map(torch.cat((local_feat, gemb[:, :, None, None].expand_as(local_feat)), 1))
        global_prior = torch.sigmoid(self.global_head(gemb))[:, :, None, None]
        beta = torch.sigmoid(self.beta_logit)
        return ((1 - beta) * local_map + beta * global_prior).clamp(1e-4, 1 - 1e-4)


class BrightnessGuidedFusion(nn.Module):
    """通道门控(似然) + VIS 亮度先验(对数域注入)"""
    def __init__(self, rgb_channels, ir_channels, dim, reduction=16, prior_strength=1.0):
        super().__init__()
        if reduction < 1:
            raise ValueError("reduction 必须大于等于 1。")
        if prior_strength < 0:
            raise ValueError("prior_strength 必须为非负数。")
        self.rgb_proj = project_channels(rgb_channels, dim)
        self.ir_proj = project_channels(ir_channels, dim)
        mid = max(1, dim // reduction)
        self.weight_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, mid, 1), nn.ReLU(inplace=True),
            nn.Conv2d(mid, 2 * dim, 1),
        )
        init_strength = float(prior_strength)
        raw_strength = math.log(math.expm1(init_strength)) if init_strength > 0 else -20.0
        self.prior_strength = nn.Parameter(torch.tensor(raw_strength))

    def forward(self, rgb, ir, brightness):
        rgb, ir = self.rgb_proj(rgb), self.ir_proj(ir)
        b, c, h, w = rgb.shape
        rgb_logit, ir_logit = self.weight_net(rgb + ir).chunk(2, dim=1)
        p = F.interpolate(brightness, size=(h, w), mode='bilinear', align_corners=False).clamp(1e-4, 1 - 1e-4)
        prior_logit = (p / (1 - p)).log()
        gate = torch.sigmoid(
            rgb_logit - ir_logit
            + F.softplus(self.prior_strength) * prior_logit
        )
        return gate * rgb + (1 - gate) * ir, gate


class MeanFusion(nn.Module):
    """消融用融合：仅做通道对齐后取均值，不含可学习门控或注意力。"""
    def __init__(self, rgb_channels, ir_channels, dim):
        super().__init__()
        self.rgb_proj = project_channels(rgb_channels, dim)
        self.ir_proj = project_channels(ir_channels, dim)

    def forward(self, rgb, ir):
        return 0.5 * (self.rgb_proj(rgb) + self.ir_proj(ir))


# ----------------------------------------------------------------------
class CrossGateFormer(nn.Module):
    def __init__(
        self, rgb_channels, ir_channels, dim,
        nhead=8, ffn_dim=1024, dropout=0.0, temperature=10000.0,
    ):
        super().__init__()
        if nhead < 1 or dim < 4 or dim % 4 or dim % nhead:
            raise ValueError("dim 必须为正，且能同时被 4 和 nhead 整除。")

        self.dim = dim
        self.rgb_proj = project_channels(rgb_channels, dim)
        self.ir_proj = project_channels(ir_channels, dim)

        # 两路温度同值初始化，随后独立学习。
        self.log_temperature = nn.Parameter(
            torch.full((2,), math.log(temperature), dtype=torch.float32)
        )

        # pre-norm LayerNorm，两路独立以适配各自的分布统计。
        self.ln_attn_rgb = nn.LayerNorm(dim)
        self.ln_attn_ir = nn.LayerNorm(dim)
        self.ln_ffn_rgb = nn.LayerNorm(dim)
        self.ln_ffn_ir = nn.LayerNorm(dim)

        self.to_rgb = nn.MultiheadAttention(dim, nhead, dropout=dropout, batch_first=True)
        self.to_ir = nn.MultiheadAttention(dim, nhead, dropout=dropout, batch_first=True)

        def make_ffn():
            return nn.Sequential(
                nn.Linear(dim, ffn_dim),
                nn.ReLU(),
                nn.Linear(ffn_dim, dim),
            )

        self.rgb_ffn = make_ffn()
        self.ir_ffn = make_ffn()
        self.residual_dropout = nn.Dropout(dropout)

        # 门控 MLP 化 + 零初始化最后一层 → 初始 gate ≡ 0.5
        self.gate = nn.Sequential(
            nn.Linear(2 * dim, dim, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(dim, dim),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def position_embedding(self, h, w, modality, ref):
        # flatten(2) 按行展开：列索引变化最快。
        y, x = torch.meshgrid(
            torch.arange(h, device=ref.device, dtype=torch.float32),
            torch.arange(w, device=ref.device, dtype=torch.float32),
            indexing="ij",
        )
        k = self.dim // 4
        bands = torch.arange(k, device=ref.device, dtype=torch.float32) / k
        omega = torch.exp(-self.log_temperature[modality].float() * bands)

        x = x.reshape(-1, 1) * omega
        y = y.reshape(-1, 1) * omega
        pos = torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim=-1)
        return pos.unsqueeze(0).to(dtype=ref.dtype)  # [1, H*W, C]

    def forward(self, rgb, ir):
        rgb = self.rgb_proj(rgb)
        ir = self.ir_proj(ir)
        b, c, h, w = rgb.shape

        xr = rgb.flatten(2).transpose(1, 2)  # [B, H*W, C]
        xi = ir.flatten(2).transpose(1, 2)

        # pre-norm：先归一化 token，再加位置编码作为 Q/K。
        qr = self.ln_attn_rgb(xr) + self.position_embedding(h, w, 0, xr)
        qi = self.ln_attn_ir(xi) + self.position_embedding(h, w, 1, xi)

        # Q/K 加位置编码，V 使用原始特征。
        # RGB 查询从 IR 取值；IR 查询从 RGB 取值。
        dr = self.to_rgb(qr, qi, xi, need_weights=False)[0]
        di = self.to_ir(qi, qr, xr, need_weights=False)[0]

        # 注意力输出与查询网格一一对应，因此残差加回查询分支。
        xr = xr + self.rgb_ffn(self.ln_ffn_rgb(xr + self.residual_dropout(dr)))
        xi = xi + self.ir_ffn(self.ln_ffn_ir(xi + self.residual_dropout(di)))

        gate = self.gate(torch.cat((xr, xi), dim=-1)).sigmoid()
        fused = gate * xr + (1.0 - gate) * xi
        return fused.transpose(1, 2).reshape(b, c, h, w).contiguous()


# ----------------------------------------------------------------------
# 双分支混合编码器：亮度引导融合 / CrossGateFormer → FPN → PAN
# ----------------------------------------------------------------------
class HybridEncoder(nn.Module):
    """输入两路 [S3, S4, S5]，输出一路 [P3, P4, P5]。"""

    def __init__(
        self,
        in_channels=(512, 1024, 2048),
        feat_strides=(8, 16, 32),
        hidden_dim=256,
        nhead=8,
        dim_feedforward=1024,
        dropout=0.0,
        pe_temperature=10000.0,
        expansion=1.0,
        depth_mult=1.0,
        act="silu",
        ir_in_channels=None,
        bgf_reduction=16,
        brightness_hidden=32,
        brightness_beta=0.6,
        prior_strength=1.0,
        low_fusion="bgf",
        high_fusion="cgf",
    ):
        super().__init__()
        if ir_in_channels is None:
            ir_in_channels = in_channels
        if not (len(in_channels) == len(ir_in_channels) == len(feat_strides) == 3):
            raise ValueError("RGB、IR 和 feat_strides 均须对应三个特征尺度。")
        if low_fusion not in ("bgf", "mean"):
            raise ValueError("low_fusion 必须为 'bgf' 或 'mean'。")
        if high_fusion not in ("cgf", "mean"):
            raise ValueError("high_fusion 必须为 'cgf' 或 'mean'。")

        self.low_fusion = low_fusion
        self.high_fusion = high_fusion
        self.in_channels = list(in_channels)
        self.ir_in_channels = list(ir_in_channels)
        self.feat_strides = list(feat_strides)
        self.hidden_dim = hidden_dim
        self.out_channels = [hidden_dim] * 3
        self.out_strides = list(feat_strides)

        if low_fusion == "bgf":
            self.brightness = BrightnessPrior(brightness_hidden, brightness_beta, feat_strides[0])
            self.bgf = nn.ModuleList([
                BrightnessGuidedFusion(
                    in_channels[i], ir_in_channels[i], hidden_dim,
                    bgf_reduction, prior_strength,
                )
                for i in (0, 1)
            ])
        else:
            self.brightness = None
            self.bgf = nn.ModuleList([
                MeanFusion(in_channels[i], ir_in_channels[i], hidden_dim)
                for i in (0, 1)
            ])
        self.cgformer = (
            CrossGateFormer(
                in_channels[2], ir_in_channels[2], hidden_dim,
                nhead=nhead, ffn_dim=dim_feedforward,
                dropout=dropout, temperature=pe_temperature,
            )
            if high_fusion == "cgf"
            else MeanFusion(in_channels[2], ir_in_channels[2], hidden_dim)
        )

        c = hidden_dim
        c_mid = round(expansion * c // 2)
        n = round(3 * depth_mult)
        if c_mid < 1 or n < 0:
            raise ValueError("expansion 或 depth_mult 导致无效的融合块配置。")

        def fusion_block():
            return RepNCSPELAN4(
                c_in=2 * c, c_out=c, c_split=2 * c, c_mid=c_mid, n=n, act=act
            )

        self.lateral_convs = nn.ModuleList([
            ConvNormAct(c, c, 1) for _ in range(2)
        ])
        self.fpn_blocks = nn.ModuleList([fusion_block() for _ in range(2)])
        self.downsample_convs = nn.ModuleList([SCDown(c) for _ in range(2)])
        self.pan_blocks = nn.ModuleList([fusion_block() for _ in range(2)])

    def forward(self, rgb_feats, ir_feats, x_rgb):
        if self.brightness is None:
            s3 = self.bgf[0](rgb_feats[0], ir_feats[0])
            s4 = self.bgf[1](rgb_feats[1], ir_feats[1])
        else:
            brightness = self.brightness(x_rgb)
            brightness_s4 = F.avg_pool2d(
                brightness, self.feat_strides[1] // self.feat_strides[0]
            )
            s3, _ = self.bgf[0](rgb_feats[0], ir_feats[0], brightness)
            s4, _ = self.bgf[1](rgb_feats[1], ir_feats[1], brightness_s4)
        s5 = self.cgformer(rgb_feats[2], ir_feats[2])

        # FPN：从低分辨率到高分辨率。
        inner = [s5]
        for i, fine in enumerate((s4, s3)):
            coarse = self.lateral_convs[i](inner[0])
            inner[0] = coarse
            up = F.interpolate(coarse, size=fine.shape[-2:], mode="nearest")
            inner.insert(0, self.fpn_blocks[i](torch.cat((up, fine), dim=1)))

        # PAN：从高分辨率到低分辨率。
        outputs = [inner[0]]
        for i, coarse in enumerate(inner[1:]):
            down = self.downsample_convs[i](outputs[-1])
            if down.shape[-2:] != coarse.shape[-2:]:
                raise ValueError(
                    "相邻尺度与 PAN 的 stride=2 下采样不兼容："
                    f"{tuple(down.shape[-2:])} != {tuple(coarse.shape[-2:])}"
                )
            outputs.append(self.pan_blocks[i](torch.cat((down, coarse), dim=1)))

        return outputs

    @torch.no_grad()
    def convert_to_deploy(self):
        """先调用 eval()，再融合 Conv-BN 和 VGG 的卷积分支。"""
        if self.training:
            raise RuntimeError("部署转换前请先调用 encoder.eval()。")

        # 先转换复合块，再遍历剩余的 Conv-BN，避免遍历已删除的分支。
        for module in tuple(self.modules()):
            if isinstance(module, BrightnessPrior):
                module.convert_to_deploy()
        for module in tuple(self.modules()):
            if isinstance(module, VGGBlock):
                module.convert_to_deploy()
        for module in tuple(self.modules()):
            if isinstance(module, ConvNormAct):
                module.convert_to_deploy()
        return self


if __name__ == "__main__":
    torch.manual_seed(0)

    encoder = HybridEncoder(
        in_channels=(16, 32, 64),
        ir_in_channels=(24, 48, 96),
        hidden_dim=32,
        nhead=4,
        dim_feedforward=64,
        depth_mult=1 / 3,
    )

    # 使用非方形特征，也检查二维位置编码的展开顺序。
    sizes = [(16, 24), (8, 12), (4, 6)]
    rgb_feats = [
        torch.randn(2, c, h, w, requires_grad=True)
        for c, (h, w) in zip((16, 32, 64), sizes)
    ]
    ir_feats = [
        torch.randn(2, c, h, w, requires_grad=True)
        for c, (h, w) in zip((24, 48, 96), sizes)
    ]
    x_rgb = torch.rand(2, 3, 128, 192, requires_grad=True)

    outputs = encoder(rgb_feats, ir_feats, x_rgb)
    expected = [(2, 32, h, w) for h, w in sizes]
    assert [tuple(x.shape) for x in outputs] == expected

    sum(x.square().mean() for x in outputs).backward()
    for x in [x_rgb, *rgb_feats, *ir_feats]:
        assert x.grad is not None and torch.isfinite(x.grad).all()
    for module in encoder.bgf:
        assert module.weight_net[-1].weight.grad is not None
    assert encoder.brightness.local[0].weight.grad is not None
    assert encoder.brightness.global_head.weight.grad is not None
    assert encoder.cgformer.log_temperature.grad is not None
    assert encoder.cgformer.gate[-1].weight.grad is not None
    assert encoder.cgformer.ln_attn_rgb.weight.grad is not None
    assert encoder.cgformer.ln_attn_ir.weight.grad is not None

    # 零初始化门控：模块首次前向的 gate logits 应为 0（sigmoid 后严格 0.5）。
    gate_probe = []
    hook = encoder.cgformer.gate.register_forward_hook(
        lambda m, i, o: gate_probe.append(o.detach().clone())
    )
    with torch.no_grad():
        encoder.eval()
        encoder(rgb_feats, ir_feats, x_rgb)
    hook.remove()
    assert torch.allclose(gate_probe[0], torch.zeros_like(gate_probe[0])), gate_probe[0].unique()
    encoder.train()

    encoder.eval()
    with torch.no_grad():
        before = encoder(rgb_feats, ir_feats, x_rgb)
        encoder.convert_to_deploy()
        after = encoder(rgb_feats, ir_feats, x_rgb)
        for a, b in zip(before, after):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)

    print("输出形状：", [tuple(x.shape) for x in outputs])
    print("gate 初始值 = 0.5，零初始化检查通过。")
    print("前向、反向与部署转换检查通过。")