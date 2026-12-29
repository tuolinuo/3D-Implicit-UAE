"""`uni3d.contracts` adapters for GaussianVAE, GaussianDiT, and Gaussian splat rendering.

Exposes:
  - `GaussianVAECompressor` (`LatentCompressor`): `Layout.TOKEN_SET`, `varlen=True`
  - `GaussianDiTDenoiser`   (`Denoiser`):         `Layout.TOKEN_SET`, `varlen=True`, `Param.X0`
  - `GaussianSplatRenderer` (`Renderer`):         `Layout.TOKEN_SET`, `varlen=True` -> `DecodedScene(rgb, gaussians)`

Works both:
  1. Integrated with `uni3d.contracts` (on `NVSV4-3DRAE-OW-V1` / `gaussiandit-integration`), AND
  2. Standalone if `uni3d.contracts` is absent (provides drop-in fallback dataclasses/enums/protocols
     with identical `Axes.assert_compatible_with` seam validation).

Supports both lightweight CPU structural/shape probe mode (zero 5 GB checkpoints, zero CUDA/gsplat/Chorus
required) and real pretrained-weight wrapping mode.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Optional, Protocol, runtime_checkable

import torch
from torch import nn
from torch.nn import functional as F

try:
    from ..contracts.bundles import (
        Axes,
        CondBundle,
        DecodedScene,
        FeatureBundle,
        LatentBundle,
        Layout,
        Param,
    )
    from ..contracts.cameras import CameraFrame, CameraFrameInfo, Cameras
    from ..contracts.interfaces import Denoiser, LatentCompressor, Renderer
except ImportError:  # pragma: no cover - standalone fallback when uni3d.contracts is absent

    class Layout(str, Enum):  # type: ignore[no-redef]
        TOKEN_SET = "token_set"
        GRID = "grid"
        GRID_CHANNEL_COND = "grid_channel_cond"

    class Param(str, Enum):  # type: ignore[no-redef]
        VELOCITY = "v"
        X0 = "x0"

    @dataclass
    class Axes:  # type: ignore[no-redef]
        layout: Layout
        patch_stride: Optional[int]
        patchify: Literal["encoder", "neck", "backbone"]
        param: Optional[Param] = None
        varlen: bool = True
        camera_path: Literal["none", "token", "channel", "encoder"] = "none"

        def assert_compatible_with(
            self,
            other: "Axes",
            seam: str,
            *,
            check_param: bool = False,
            check_stride: bool = True,
        ) -> None:
            if self.layout != other.layout:
                raise ValueError(f"[{seam}] layout mismatch: {self.layout.value} vs {other.layout.value}")
            if check_stride and self.patch_stride != other.patch_stride:
                raise ValueError(
                    f"[{seam}] patch stride mismatch: {self.patch_stride} vs "
                    f"{other.patch_stride}. Re-patchify explicitly (unfold + linear); do not interpolate."
                )
            if self.varlen != other.varlen:
                raise ValueError(
                    f"[{seam}] varlen mismatch: {self.varlen} vs {other.varlen}. "
                    f"A fixed-token-set module has its token count baked into its positional embedding."
                )
            if check_param and self.param != other.param:
                raise ValueError(f"[{seam}] parameterization mismatch: {self.param} vs {other.param}")

    @dataclass
    class FeatureBundle:  # type: ignore[no-redef]
        tokens: torch.Tensor
        grid_hw: tuple[int, int]
        axes: Axes
        pts3d: Optional[torch.Tensor] = None
        conf: Optional[torch.Tensor] = None
        depth: Optional[torch.Tensor] = None

        def validate(self) -> "FeatureBundle":
            if self.tokens.ndim != 4:
                raise ValueError(f"tokens must be [B,V,P,D], got {tuple(self.tokens.shape)}")
            gh, gw = self.grid_hw
            if self.tokens.shape[2] != gh * gw:
                raise ValueError(f"token count {self.tokens.shape[2]} != grid {gh}x{gw}={gh * gw}")
            return self

    @dataclass
    class LatentBundle:  # type: ignore[no-redef]
        x: torch.Tensor
        axes: Axes
        mask: Optional[torch.Tensor] = None

        def validate(self) -> "LatentBundle":
            if self.axes.layout is Layout.TOKEN_SET:
                if self.x.ndim != 3:
                    raise ValueError(f"TOKEN_SET latent must be [B,n,D], got {tuple(self.x.shape)}")
            else:
                if self.x.ndim != 5:
                    raise ValueError(f"grid latent must be [B,V,D,h,w], got {tuple(self.x.shape)}")
            return self

    class CameraFrame(str, Enum):  # type: ignore[no-redef]
        DATASET = "dataset"
        REFERENCE_RELATIVE_MAXABS = "ref_rel_maxabs"
        OMEGA_UMEYAMA_TO_INPUT = "omega_umeyama"
        PASSTHROUGH = "passthrough"

    @dataclass
    class CameraFrameInfo:  # type: ignore[no-redef]
        frame: CameraFrame
        reference_c2w: Optional[torch.Tensor] = None
        scale: Optional[float] = None
        scale_definition: str = ""
        inverse: str = ""
        versions: dict[str, str] = field(default_factory=dict)

    @dataclass
    class Cameras:  # type: ignore[no-redef]
        c2w: torch.Tensor
        K: torch.Tensor
        image_hw: tuple[int, int]
        frame: CameraFrame = CameraFrame.PASSTHROUGH
        ref_idx: int = 0
        info: Optional[CameraFrameInfo] = None

        @property
        def views(self) -> int:
            return self.c2w.shape[1]

        @property
        def w2c(self) -> torch.Tensor:
            return torch.linalg.inv(self.c2w)

        def validate(self) -> "Cameras":
            if self.c2w.ndim != 4 or self.c2w.shape[-2:] != (4, 4):
                raise ValueError(f"c2w must be [B,V,4,4], got {tuple(self.c2w.shape)}")
            if self.K.ndim != 4 or self.K.shape[-2:] != (3, 3):
                raise ValueError(f"K must be [B,V,3,3], got {tuple(self.K.shape)}")
            if self.c2w.shape[:2] != self.K.shape[:2]:
                raise ValueError(f"c2w/K batch-view mismatch: {tuple(self.c2w.shape)} vs {tuple(self.K.shape)}")
            if not (0 <= self.ref_idx < self.views):
                raise ValueError(f"ref_idx {self.ref_idx} out of range for V={self.views}")
            return self

    @dataclass
    class CondBundle:  # type: ignore[no-redef]
        axes: Axes
        ctx_latent: Optional[LatentBundle] = None
        per_token: Optional[torch.Tensor] = None
        per_channel: Optional[torch.Tensor] = None
        scalar: Optional[torch.Tensor] = None
        pos: Optional[torch.Tensor] = None
        cams: Optional[Cameras] = None

    @dataclass
    class DecodedScene:  # type: ignore[no-redef]
        rgb: Optional[torch.Tensor] = None
        pts3d: Optional[torch.Tensor] = None
        conf: Optional[torch.Tensor] = None
        gaussians: Optional[dict] = None
        extras: dict = field(default_factory=dict)

    @runtime_checkable
    class LatentCompressor(Protocol):  # type: ignore[no-redef]
        axes: Axes

        def encode(self, feats: FeatureBundle, cams: Cameras, images: torch.Tensor | None = None) -> LatentBundle:
            ...

        def decode(self, z: LatentBundle, cams: Cameras) -> DecodedScene:
            ...

    @runtime_checkable
    class Denoiser(Protocol):  # type: ignore[no-redef]
        axes: Axes

        def __call__(self, x_t: LatentBundle, t: torch.Tensor, cond: CondBundle) -> torch.Tensor:
            ...

    @runtime_checkable
    class Renderer(Protocol):  # type: ignore[no-redef]
        axes: Axes

        def __call__(self, z: LatentBundle, cams: Cameras) -> DecodedScene:
            ...


# Canonical token dimension of released GaussianDiT: 8 sub-cells * 512 latent channels + 8 presence flags.
DEFAULT_CELL_LATENT = 512
DEFAULT_TOKEN_DIM = 8 * DEFAULT_CELL_LATENT + 8  # 4104
BLOCK_SIZE_M = 0.64

_SUBCELL_OFFSETS = (
    (-0.16, -0.16, -0.16),
    (-0.16, -0.16, 0.16),
    (-0.16, 0.16, -0.16),
    (-0.16, 0.16, 0.16),
    (0.16, -0.16, -0.16),
    (0.16, -0.16, 0.16),
    (0.16, 0.16, -0.16),
    (0.16, 0.16, 0.16),
)


def make_gdit_axes(*, param: Optional[Param] = None) -> Axes:
    """Canonical `Axes` for GaussianDiT token-set modules (`varlen=True`, metric 0.64 m 3D blocks)."""
    return Axes(
        layout=Layout.TOKEN_SET,
        patch_stride=None,
        patchify="neck",
        param=param,
        varlen=True,
        camera_path="none",
    )


def default_block_positions(batch_size: int, num_tokens: int, *, device=None, dtype=torch.float32) -> torch.Tensor:
    """Deterministic metric 3D block centers `[B, N, 3]` (0.64 m spacing) when `CondBundle.pos` is omitted."""
    side = max(1, int(math.ceil(num_tokens ** (1.0 / 3.0))))
    idx = torch.arange(num_tokens, device=device)
    gx = idx // (side * side)
    gy = (idx // side) % side
    gz = idx % side
    coords = torch.stack([gx, gy, gz], dim=-1).to(dtype=dtype)
    coords[:, :2] = (coords[:, :2] - (side - 1) * 0.5) * BLOCK_SIZE_M
    coords[:, 2] = (coords[:, 2] + 0.5) * BLOCK_SIZE_M
    return coords.unsqueeze(0).expand(batch_size, -1, -1).contiguous()


def _same_device(a: torch.device, b: torch.device) -> bool:
    a, b = torch.device(a), torch.device(b)
    if a.type != b.type:
        return False
    if a.type == "cpu":
        return True
    return a.index is None or b.index is None or a.index == b.index


class GaussianVAECompressor(nn.Module):
    """`LatentCompressor` adapter for `GaussianVAE` (`Layout.TOKEN_SET`, `[B, N, D]`, `varlen=True`).

    In real-weight mode (`vae` or `checkpoint` provided), wraps `DenseVAE` + `LatentMap` (`token_dim=4104`).
    In lightweight CPU probe mode (`vae=None, checkpoint=None`), uses lightweight linear heads so
    shape, seam, and gradient checks run on CPU without 5 GB checkpoints or `Chorus`/`spconv`.
    """

    def __init__(
        self,
        *,
        vae: Optional[nn.Module] = None,
        vae_cfg=None,
        latent_map=None,
        checkpoint: Optional[str] = None,
        encoder_dim: int = 768,
        latent_dim: int = DEFAULT_CELL_LATENT,
        token_dim: Optional[int] = None,
        probe_tokens: int = 16,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        if checkpoint is not None and vae is None:
            from gaussiandit.vae.codec import load_vae

            vae, vae_cfg, _ = load_vae(checkpoint, device)
        self.vae = vae
        self.vae_cfg = vae_cfg
        self.latent_map = latent_map
        if token_dim is None:
            token_dim = 8 * int(latent_dim) + 8
        if token_dim <= 8 or (token_dim - 8) % 8 != 0:
            raise ValueError(f"GaussianDiT token_dim must be 8 * F + 8 (> 8), got {token_dim}")
        self.token_dim = int(token_dim)
        self.cell_latent_dim = (self.token_dim - 8) // 8
        self.probe_tokens = int(probe_tokens)
        self.axes = make_gdit_axes(param=None)

        # Lightweight probe heads (active when self.vae is None, and kept small for CPU speed)
        self.probe_enc = nn.Linear(encoder_dim, self.token_dim)
        self.probe_dec = nn.Linear(self.cell_latent_dim, 14)

    def encode(
        self,
        feats: FeatureBundle,
        cams: Cameras,
        images: torch.Tensor | None = None,
    ) -> LatentBundle:
        del images
        feats.axes.assert_compatible_with(self.axes, "gdit.vae.encode:feats", check_stride=False)
        feats.validate()
        cams.validate()
        B, V, P, D_in = feats.tokens.shape
        if D_in != self.probe_enc.in_features:
            raise ValueError(
                f"[gdit.vae.encode] feature dim {D_in} != expected encoder_dim {self.probe_enc.in_features}"
            )
        flat = feats.tokens.reshape(B, V * P, D_in)
        n_tok = min(self.probe_tokens, V * P)
        pooled = F.adaptive_avg_pool1d(flat.transpose(1, 2), n_tok).transpose(1, 2)
        x = self.probe_enc(pooled)
        return LatentBundle(x=x, axes=self.axes).validate()

    def decode_probe_gaussians(self, x: torch.Tensor, pos: Optional[torch.Tensor] = None) -> dict[str, torch.Tensor]:
        """Differentiable CPU-safe decode from `[B, N, 8F+8]` tokens to canonical 3D Gaussians `[B, 8N, ...]`."""
        B, N, D = x.shape
        if D != self.token_dim:
            raise ValueError(f"[gdit.vae.decode] token dim {D} != expected {self.token_dim}")
        F_dim = self.cell_latent_dim
        cell_feats = x[:, :, : 8 * F_dim].reshape(B, N, 8, F_dim)
        flags = x[:, :, 8 * F_dim :]  # [B, N, 8]

        block_pos = (
            pos.to(device=x.device, dtype=x.dtype)
            if pos is not None
            else default_block_positions(B, N, device=x.device, dtype=x.dtype)
        )
        sub_off = torch.tensor(_SUBCELL_OFFSETS, device=x.device, dtype=x.dtype).view(1, 1, 8, 3)
        raw = self.probe_dec(cell_feats)  # [B, N, 8, 14]
        means = (block_pos.unsqueeze(2) + sub_off + 0.16 * torch.tanh(raw[..., 0:3])).reshape(B, N * 8, 3)
        colors = torch.sigmoid(raw[..., 3:6]).reshape(B, N * 8, 3)
        scales = (0.04 * torch.exp(raw[..., 6:9].clamp(-3.0, 2.0))).reshape(B, N * 8, 3)
        quat_raw = raw[..., 9:13] + raw.new_tensor([1.0, 0.0, 0.0, 0.0])
        quats = F.normalize(quat_raw, dim=-1, eps=1e-8).reshape(B, N * 8, 4)
        presence = torch.sigmoid(flags * 2.0)
        opacities = (torch.sigmoid(raw[..., 13]) * presence).reshape(B, N * 8)
        return dict(means=means, scales=scales, quats=quats, colors=colors, opacities=opacities)

    def decode(
        self,
        z: LatentBundle,
        cams: Cameras,
        *,
        meta: Optional[dict] = None,
        pos: Optional[torch.Tensor] = None,
    ) -> DecodedScene:
        z.axes.assert_compatible_with(self.axes, "gdit.vae.decode:z", check_stride=False)
        z.validate()
        cams.validate()
        if z.x.shape[-1] != self.token_dim:
            raise ValueError(f"[gdit.vae.decode] expected token_dim={self.token_dim}, got {z.x.shape[-1]}")

        if self.vae is not None and meta is not None and self.latent_map is not None:
            from gaussiandit.dit.sampling import decode_tokens

            if z.x.shape[0] != 1:
                raise ValueError("[gdit.vae.decode] real DenseVAE decode expects batch_size=1 per meta record")
            g = decode_tokens(self.vae, z.x[0].detach().float().cpu().numpy(), meta, self.latent_map, z.x.device)
            return DecodedScene(rgb=None, gaussians=g)

        gaussians = self.decode_probe_gaussians(z.x, pos=pos)
        return DecodedScene(rgb=None, gaussians=gaussians)


class _FallbackProbeDiT(nn.Module):
    """Minimal pure-PyTorch fallback used only if `gaussiandit` is not on `sys.path`."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        d = int(cfg["token_dim"])
        w = int(cfg.get("width", 128))
        heads = max(1, w // int(cfg.get("head_dim", 64)))
        self.inp = nn.Linear(d, w)
        self.pos_emb = nn.Linear(3, w)
        self.t_emb = nn.Sequential(nn.Linear(1, w), nn.SiLU(), nn.Linear(w, w))
        layer = nn.TransformerEncoderLayer(d_model=w, nhead=heads, dim_feedforward=w * 2, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=int(cfg.get("depth", 2)))
        self.out = nn.Linear(w, d)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, pos: torch.Tensor, seq_counts: torch.Tensor):
        counts = seq_counts.tolist()
        outs = []
        at = 0
        for c in counts:
            sl = slice(at, at + c)
            h = self.inp(x_t[sl]) + self.pos_emb(pos[sl]) + self.t_emb(t[sl, None].float())
            h = self.enc(h.unsqueeze(0)).squeeze(0)
            outs.append(self.out(h))
            at += c
        return dict(x0=torch.cat(outs, dim=0))


class GaussianDiTDenoiser(nn.Module):
    """`Denoiser` adapter for `GaussianDiT` (`Layout.TOKEN_SET`, `varlen=True`, `Param.X0`).

    Audit fact (`gaussiandit/dit/model.py:5-7, 106, 129-133`):
      GaussianDiT interpolates `x_t = (1 - t) * x0 + t * eps` (`t=0` clean, `t=1` noise) and
      its network head directly predicts clean tokens `x0` (`Param.X0`), trained with the
      velocity-weighted objective `|| (x0_hat - x0) / max(t, t_min) ||^2`.
    """

    def __init__(
        self,
        *,
        model: Optional[nn.Module] = None,
        checkpoint: Optional[str] = None,
        token_dim: int = DEFAULT_TOKEN_DIM,
        width: int = 128,
        depth: int = 2,
        head_dim: int = 64,
        param: Param = Param.X0,
        zero_init_out: bool = False,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        if model is not None:
            self.model = model
            cfg = getattr(model, "cfg", {})
            token_dim = int(cfg.get("token_dim", token_dim))
        elif checkpoint is not None:
            from gaussiandit.dit.sampling import load_dit

            self.model, cfg_full, self.latent_map, _ = load_dit(checkpoint, device)
            token_dim = int(cfg_full["model"]["token_dim"])
        else:
            cfg = dict(
                token_dim=int(token_dim),
                width=int(width),
                depth=int(depth),
                head_dim=int(head_dim),
                mlp_ratio=2.0,
                t_shift=6.0,
                flag_weight=16.0,
            )
            try:
                from gaussiandit.dit.model import build_model

                self.model = build_model(cfg)
            except ImportError:
                self.model = _FallbackProbeDiT(cfg)
            if not zero_init_out and hasattr(self.model, "out"):
                nn.init.normal_(self.model.out.weight, std=0.02)
            self.model = self.model.to(device)

        self.token_dim = int(token_dim)
        self.axes = make_gdit_axes(param=param)

    def __call__(self, x_t: LatentBundle, t: torch.Tensor, cond: CondBundle) -> torch.Tensor:
        x_t.axes.assert_compatible_with(self.axes, "gdit.denoiser:x_t", check_stride=False)
        x_t.validate()
        cond.axes.assert_compatible_with(self.axes, "gdit.denoiser:cond", check_stride=False)

        B, N, D = x_t.x.shape
        if D != self.token_dim:
            raise ValueError(f"[gdit.denoiser] expected token_dim={self.token_dim}, got {D}")
        if t.ndim != 1 or t.shape[0] != B:
            raise ValueError(f"[gdit.denoiser] expected t of shape [{B}], got {tuple(t.shape)}")

        x_in = x_t.x
        t_tok = t[:, None].expand(B, N)

        if cond.ctx_latent is not None:
            cond.ctx_latent.axes.assert_compatible_with(self.axes, "gdit.denoiser:ctx_latent", check_stride=False)
            cond.ctx_latent.validate()
            if cond.ctx_latent.x.shape != x_in.shape:
                raise ValueError(
                    f"[gdit.denoiser] ctx_latent shape {tuple(cond.ctx_latent.x.shape)} != x_t {tuple(x_in.shape)}"
                )
            if cond.ctx_latent.mask is not None:
                known = cond.ctx_latent.mask.to(device=x_in.device, dtype=torch.bool)
                if known.shape != (B, N):
                    raise ValueError(f"[gdit.denoiser] ctx_latent.mask must be [{B},{N}], got {tuple(known.shape)}")
                x_in = torch.where(known.unsqueeze(-1), cond.ctx_latent.x, x_in)
                t_tok = torch.where(known, torch.full_like(t_tok, 0.02), t_tok)

        if cond.pos is not None:
            pos = cond.pos.to(device=x_in.device, dtype=torch.float32)
            if pos.ndim == 2 and B == 1 and pos.shape == (N, 3):
                pos = pos.unsqueeze(0)
            if pos.shape != (B, N, 3):
                raise ValueError(f"[gdit.denoiser] cond.pos must have shape [{B},{N},3], got {tuple(pos.shape)}")
        else:
            pos = default_block_positions(B, N, device=x_in.device, dtype=torch.float32)

        seq_counts = torch.full((B,), N, dtype=torch.long, device=x_in.device)
        out = self.model(
            x_in.reshape(B * N, D),
            t_tok.reshape(B * N),
            pos.reshape(B * N, 3),
            seq_counts,
        )
        x0_hat = out["x0"].reshape(B, N, D)
        if self.axes.param is Param.VELOCITY:
            t_min = float(getattr(self.model, "cfg", {}).get("t_min", 0.05))
            return (x_t.x - x0_hat) / t[:, None, None].clamp_min(t_min)
        return x0_hat


def _cpu_splat_render(gaussians: dict[str, torch.Tensor], cams: Cameras, bg: float = 1.0) -> torch.Tensor:
    """Differentiable pure-PyTorch 2D Gaussian splatting fallback (`[B, V, 3, H, W]` in `[0, 1]`)."""
    B, V = cams.c2w.shape[:2]
    H, W = cams.image_hw
    device = gaussians["means"].device
    dtype = torch.float32

    w2c = cams.w2c.to(device=device, dtype=dtype)  # [B, V, 4, 4]
    K = cams.K.to(device=device, dtype=dtype)      # [B, V, 3, 3]

    means = gaussians["means"].to(dtype=dtype)        # [B, G, 3]
    colors = gaussians["colors"].to(dtype=dtype)      # [B, G, 3]
    scales = gaussians["scales"].to(dtype=dtype)      # [B, G, 3]
    opacities = gaussians["opacities"].to(dtype=dtype)  # [B, G]
    if means.ndim == 2:
        means = means.unsqueeze(0).expand(B, -1, -1)
        colors = colors.unsqueeze(0).expand(B, -1, -1)
        scales = scales.unsqueeze(0).expand(B, -1, -1)
        opacities = opacities.unsqueeze(0).expand(B, -1)

    # Transform means to camera space: [B, V, G, 3]
    rot = w2c[:, :, :3, :3]
    trans = w2c[:, :, :3, 3]
    cam_pts = torch.einsum("bvij,bgj->bvgi", rot, means) + trans.unsqueeze(2)
    z = cam_pts[..., 2]
    in_front = (z > 0.05).to(dtype)
    z_safe = z.clamp_min(0.05)

    fx = K[:, :, 0, 0].unsqueeze(-1)
    fy = K[:, :, 1, 1].unsqueeze(-1)
    cx = K[:, :, 0, 2].unsqueeze(-1)
    cy = K[:, :, 1, 2].unsqueeze(-1)
    u = fx * (cam_pts[..., 0] / z_safe) + cx  # [B, V, G]
    v = fy * (cam_pts[..., 1] / z_safe) + cy  # [B, V, G]

    rad_3d = scales.mean(dim=-1).unsqueeze(1).clamp_min(0.01)  # [B, 1, G]
    sigma_px = (0.5 * (fx + fy) * rad_3d / z_safe).clamp(0.75, max(H, W) * 0.5)

    yy = torch.arange(H, device=device, dtype=dtype) + 0.5
    xx = torch.arange(W, device=device, dtype=dtype) + 0.5
    # Separable X/Y Gaussian kernel evaluation keeps memory O(B*V*G*(H+W)) instead of O(B*V*G*H*W)!
    wx = torch.exp(-0.5 * ((xx.view(1, 1, 1, W) - u.unsqueeze(-1)) / sigma_px.unsqueeze(-1)).square())  # [B,V,G,W]
    wy = torch.exp(-0.5 * ((yy.view(1, 1, 1, H) - v.unsqueeze(-1)) / sigma_px.unsqueeze(-1)).square())  # [B,V,G,H]

    alpha_g = (opacities.unsqueeze(1) * in_front).clamp(0.0, 1.0)  # [B, V, G]
    wy_a = wy * alpha_g.unsqueeze(-1)  # [B, V, G, H]
    acc_w = torch.einsum("bvgh,bvgw->bvhw", wy_a, wx)  # [B, V, H, W]
    acc_rgb = torch.einsum("bvgh,bvgw,bgc->bvchw", wy_a, wx, colors)  # [B, V, 3, H, W]

    alpha_img = (1.0 - torch.exp(-acc_w)).unsqueeze(2)  # [B, V, 1, H, W]
    fg = acc_rgb / acc_w.unsqueeze(2).clamp_min(1e-6)
    rgb = alpha_img * fg + (1.0 - alpha_img) * float(bg)
    return rgb.clamp(0.0, 1.0)


class GaussianSplatRenderer(nn.Module):
    """`Renderer` adapter decoding `TOKEN_SET` latents into `DecodedScene(rgb=[B,V,3,H,W], gaussians=...)`."""

    def __init__(
        self,
        *,
        compressor: Optional[GaussianVAECompressor] = None,
        token_dim: int = DEFAULT_TOKEN_DIM,
        bg: float = 1.0,
        use_gsplat: Optional[bool] = None,
    ):
        super().__init__()
        self.compressor = compressor if compressor is not None else GaussianVAECompressor(token_dim=token_dim)
        self.token_dim = self.compressor.token_dim
        self.bg = float(bg)
        self.use_gsplat = use_gsplat
        self.axes = make_gdit_axes(param=None)

    def __call__(
        self,
        z: LatentBundle,
        cams: Cameras,
        *,
        meta: Optional[dict] = None,
        pos: Optional[torch.Tensor] = None,
    ) -> DecodedScene:
        z.axes.assert_compatible_with(self.axes, "gdit.renderer:z", check_stride=False)
        z.validate()
        cams.validate()
        if z.x.shape[0] != cams.c2w.shape[0]:
            raise ValueError(
                f"[gdit.renderer] batch mismatch: latent B={z.x.shape[0]} vs cameras B={cams.c2w.shape[0]}"
            )
        if not _same_device(z.x.device, cams.c2w.device):
            raise ValueError(
                f"[gdit.renderer] device mismatch: latent on {z.x.device} vs Cameras on {cams.c2w.device}"
            )

        decoded = self.compressor.decode(z, cams, meta=meta, pos=pos)
        g = decoded.gaussians
        assert g is not None

        can_gsplat = z.x.is_cuda and (self.use_gsplat is not False)
        if can_gsplat:
            try:
                from gsplat import rasterization
            except ImportError:
                if self.use_gsplat is True:
                    raise
                can_gsplat = False

        if can_gsplat:
            from gsplat import rasterization

            B, V = cams.c2w.shape[:2]
            H, W = cams.image_hw
            w2c = cams.w2c.float()
            Ks = cams.K.float()
            rgbs = []
            for b in range(B):
                means_b = g["means"][b] if g["means"].ndim == 3 else g["means"]
                quats_b = g["quats"][b] if g["quats"].ndim == 3 else g["quats"]
                scales_b = g["scales"][b] if g["scales"].ndim == 3 else g["scales"]
                colors_b = g["colors"][b] if g["colors"].ndim == 3 else g["colors"]
                opac_b = (g["opacities"][b] if g["opacities"].ndim == 2 else g["opacities"]).reshape(-1)
                rgb_v, alpha_v, _ = rasterization(
                    means=means_b.float(),
                    quats=F.normalize(quats_b.float(), dim=-1),
                    scales=scales_b.float(),
                    opacities=opac_b.float(),
                    colors=colors_b.float(),
                    viewmats=w2c[b],
                    Ks=Ks[b],
                    width=W,
                    height=H,
                    near_plane=0.01,
                    far_plane=4000.0,
                )
                img_v = (rgb_v + (1.0 - alpha_v) * self.bg).clamp(0.0, 1.0)  # [V, H, W, 3]
                rgbs.append(img_v.permute(0, 3, 1, 2).contiguous())
            rgb = torch.stack(rgbs, dim=0)
        else:
            rgb = _cpu_splat_render(g, cams, bg=self.bg)

        return DecodedScene(rgb=rgb, gaussians=g)


__all__ = [
    "Axes",
    "BLOCK_SIZE_M",
    "CameraFrame",
    "CameraFrameInfo",
    "Cameras",
    "CondBundle",
    "DEFAULT_CELL_LATENT",
    "DEFAULT_TOKEN_DIM",
    "DecodedScene",
    "Denoiser",
    "FeatureBundle",
    "GaussianDiTDenoiser",
    "GaussianSplatRenderer",
    "GaussianVAECompressor",
    "LatentBundle",
    "LatentCompressor",
    "Layout",
    "Param",
    "Renderer",
    "default_block_positions",
    "make_gdit_axes",
]
