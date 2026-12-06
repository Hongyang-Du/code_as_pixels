"""White-box Flow Matching backbones (FLUX.1-dev, Qwen-Image, LongCat-Image, MiniMax-H3-Image) with checkpoint access and re-entry.

Convention:
    sigma in [0, 1], sigma = 1 is pure noise, x_t = (1 - sigma) * x_0 + sigma * eps, v = eps - x_0.
    Latents are kept unpacked [1, C, H/spatial_ratio, W/spatial_ratio] in float32 (or bfloat16 for exact scheduler parity).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_MODEL_REPOS: dict[str, str] = {
    "flux": "black-forest-labs/FLUX.1-dev",
    "qwen": "Qwen/Qwen-Image",
    "longcat": "meituan-longcat/LongCat-Image",
    "h3": "MiniMaxAI/MiniMax-H3-Image",
}


@dataclass
class ReinjectPolicy:
    eps_mode: str = "fresh_masked"  # reuse | fresh_global | fresh_masked | mix_zeta
    mix_zeta: float = 0.5
    mask_preserve_latent: bool = True
    mask_dilate_latent_cells: int = 1


@dataclass
class TrajectoryState:
    step_idx: int
    total_steps: int
    sigma: float
    x_t: torch.Tensor
    v_pred: torch.Tensor
    x0_hat: torch.Tensor
    eps_orig: torch.Tensor


# hook(state) -> None (no edit) or (x0_edit latent, pixel mask float [H,W] or None, ReinjectPolicy)
Hook = Callable[[TrajectoryState], Optional[tuple]]


def resolve_model_source(kind: str, model_path: str | None = None) -> str:
    """Resolve model repo ID or local directory from explicit arg, env var, or HuggingFace default."""
    if model_path:
        return model_path
    env_specific = os.environ.get(f"CAP_MODEL_{kind.upper()}")
    if env_specific:
        return env_specific
    env_generic = os.environ.get("LOCAL_MODEL_DIR")
    if env_generic:
        return env_generic
    if kind not in DEFAULT_MODEL_REPOS:
        raise ValueError(f"Unknown backbone kind: {kind!r}. Choose from {sorted(DEFAULT_MODEL_REPOS)}.")
    return DEFAULT_MODEL_REPOS[kind]


def downsample_mask(mask_px: np.ndarray, hw: tuple[int, int], dilate: int = 0) -> torch.Tensor:
    """Max-pool pixel mask [H, W] to latent grid `hw`, with optional latent-cell dilation."""
    m = torch.from_numpy(mask_px.astype(np.float32))[None, None]
    m = F.adaptive_max_pool2d(m, hw)  # any edited pixel marks its latent cell
    if dilate > 0:
        m = F.max_pool2d(m, 2 * dilate + 1, stride=1, padding=dilate)
    return (m > 0).float()


@torch.no_grad()
def vel_cfg(bb: "FlowBackbone", x: torch.Tensor, sigma: float, cond: dict, cfg: float) -> torch.Tensor:
    """Evaluate backbone velocity with a temporary guidance/CFG scale."""
    old_cfg = bb.cfg
    bb.cfg = float(cfg)
    try:
        return bb.velocity(x, sigma, cond)
    finally:
        bb.cfg = old_cfg


def encode_text_lowvram(bb: "FlowBackbone", prompt: str) -> dict:
    """Encode prompt while keeping heavy T5 text encoders on CPU between calls (saves ~10GB VRAM on FLUX)."""
    tes = [getattr(bb.pipe, name, None) for name in ("text_encoder_2", "text_encoder_3")]
    tes = [m for m in tes if m is not None]
    for m in tes:
        m.to(bb.device)
    try:
        return bb.encode_text(prompt)
    finally:
        for m in tes:
            m.to("cpu")
        if tes:
            torch.cuda.empty_cache()


def offload_heavy_text_encoders(bb: "FlowBackbone") -> None:
    """Offload secondary/tertiary text encoders (e.g. FLUX T5-XXL) to CPU."""
    moved = False
    for name in ("text_encoder_2", "text_encoder_3"):
        m = getattr(bb.pipe, name, None)
        if m is not None:
            m.to("cpu")
            moved = True
    if moved:
        torch.cuda.empty_cache()


class FlowBackbone:
    """White-box wrapper around frozen FLUX.1-dev (and base class for Qwen-Image & LongCat-Image)."""

    def __init__(
        self,
        kind: str = "flux",
        device: str = "cuda",
        height: int = 1024,
        width: int = 1024,
        model_path: str | None = None,
        load_text_encoders: bool = True,
        load_denoiser: bool = True,
    ):
        self.kind = kind
        self.spatial_ratio = 8
        self.device = device
        self.h, self.w = height, width
        dt = torch.bfloat16
        model_src = resolve_model_source(kind, model_path)

        skip: dict[str, None] = {}
        if not load_denoiser:
            skip.update(transformer=None, vae=None)

        if kind == "flux":
            from diffusers import FluxPipeline

            if not load_text_encoders:
                skip.update(text_encoder=None, text_encoder_2=None)
            self.pipe = FluxPipeline.from_pretrained(model_src, torch_dtype=dt, **skip).to(device)
            self.default_steps, self.cfg = 28, 3.5
        else:
            raise ValueError(f"Unsupported FlowBackbone kind: {kind!r}. Choose from: flux, qwen, longcat, h3.")

        self.pipe.set_progress_bar_config(disable=True)
        self.vae = self.pipe.vae
        if self.vae is not None:
            self.sf = self.vae.config.scaling_factor
            self.shift = self.vae.config.shift_factor or 0.0
        else:
            self.sf, self.shift = 1.0, 0.0
        self.lat_hw = (height // 8, width // 8)

    def set_size(self, height: int, width: int) -> None:
        """Change output resolution (multiples of 16)."""
        assert height % 16 == 0 and width % 16 == 0, f"Resolution must be multiples of 16, got {height}x{width}"
        self.h, self.w = height, width
        self.lat_hw = (height // 8, width // 8)

    @classmethod
    def create(cls, kind: str, **kw) -> "FlowBackbone":
        if kind == "qwen":
            return QwenImageBackbone(**kw)
        if kind == "longcat":
            return LongCatImageBackbone(**kw)
        if kind == "h3":
            return MiniMaxH3ImageBackbone(**kw)
        return cls(kind, **kw)

    # ---------- conditioning / schedule ----------
    @torch.no_grad()
    def encode_text(self, prompt: str) -> dict:
        p = self.pipe
        pe, ppe, tids = p.encode_prompt(prompt=prompt, prompt_2=None, device=self.device)
        return dict(pe=pe, ppe=ppe, tids=tids)

    def sigmas(self, T: int) -> list[float]:
        from diffusers.pipelines.flux.pipeline_flux import calculate_shift

        sch = self.pipe.scheduler
        seq = (self.lat_hw[0] // 2) * (self.lat_hw[1] // 2)
        mu = calculate_shift(
            seq,
            sch.config.get("base_image_seq_len", 256),
            sch.config.get("max_image_seq_len", 4096),
            sch.config.get("base_shift", 0.5),
            sch.config.get("max_shift", 1.15),
        )
        sch.set_timesteps(sigmas=np.linspace(1.0, 1 / T, T), mu=mu, device=self.device)
        return [float(s) for s in sch.sigmas.cpu()]  # length T+1, last = 0

    def init_noise(self, seed: int) -> torch.Tensor:
        g = torch.Generator("cpu").manual_seed(int(seed) & 0xFFFFFFFF)
        return torch.randn((1, 16, *self.lat_hw), generator=g, dtype=torch.float32).to(self.device)

    def pipeline_noise(self, n: int = 1, seed: int = 42) -> torch.Tensor:
        """Initial latents matching diffusers' pipeline noise generator: [n, 16, H/8, W/8] float32."""
        from diffusers.utils.torch_utils import randn_tensor

        g = torch.Generator(self.device).manual_seed(int(seed))
        z = randn_tensor((n, 16, *self.lat_hw), generator=g, device=torch.device(self.device), dtype=torch.bfloat16)
        return z.float()

    # ---------- model call ----------
    @torch.no_grad()
    def velocity(self, x: torch.Tensor, sigma: float, cond: dict) -> torch.Tensor:
        p, dt = self.pipe, torch.bfloat16
        H, W = self.lat_hw
        packed = p._pack_latents(x.to(dt), 1, 16, H, W)
        ids = p._prepare_latent_image_ids(1, H // 2, W // 2, self.device, dt)
        t = torch.full((1,), sigma, device=self.device, dtype=dt)
        g = torch.full((1,), self.cfg, device=self.device, dtype=torch.float32)
        out = p.transformer(
            hidden_states=packed,
            timestep=t,
            guidance=g,
            pooled_projections=cond["ppe"],
            encoder_hidden_states=cond["pe"],
            txt_ids=cond["tids"],
            img_ids=ids,
            return_dict=False,
        )[0]
        return p._unpack_latents(out, self.h, self.w, 8).float()

    def euler_step(self, x: torch.Tensor, v: torch.Tensor, s: float, sn: float) -> torch.Tensor:
        return x + (sn - s) * v

    # ---------- sampling ----------
    @torch.no_grad()
    def run(
        self,
        cond: dict,
        x_start: torch.Tensor,
        T: int,
        from_step: int = 0,
        checkpoint_steps=(),
        hook: Optional[Hook] = None,
        edit_seed: int = 1234,
        keep: Optional[dict] = None,
    ) -> dict:
        """Euler ODE from step `from_step` (x_start is x at sigmas[from_step])."""
        sig = self.sigmas(T)
        x = x_start.clone()
        if keep is not None:
            m = keep["m_lat"]
            x = m * x + (1 - m) * ((1 - sig[from_step]) * keep["x_src"] + sig[from_step] * keep["eps"])
        states, nfe, edited = {}, 0, None
        t0 = time.time()
        for i in range(from_step, T):
            s = sig[i]
            v = self.velocity(x, s, cond)
            nfe += 1
            if i in checkpoint_steps or (hook is not None and i in getattr(hook, "steps", ())):
                st = TrajectoryState(i, T, s, x.clone(), v.clone(), x - s * v, x + (1 - s) * v)
                states[i] = st
                if hook is not None and i in getattr(hook, "steps", ()):
                    res = hook(st)
                    if res is not None:
                        x0_edit, mask_px, pol = res
                        g = torch.Generator(self.device).manual_seed(edit_seed + i)
                        x, m_lat = self.reinject(st, x0_edit, mask_px, pol, g)
                        edited = dict(step=i, sigma=s, mask_lat_frac=float(m_lat.mean()) if m_lat is not None else 1.0)
                        v = self.velocity(x, s, cond)
                        nfe += 1
            x = self.euler_step(x, v, s, sig[i + 1])
            if keep is not None:
                sn = sig[i + 1]
                x = m * x + (1 - m) * ((1 - sn) * keep["x_src"] + sn * keep["eps"])
        return dict(final_latent=x, states=states, nfe=nfe, edited=edited, seconds=time.time() - t0)

    def reinject(self, st: TrajectoryState, x0_edit: torch.Tensor, mask_px, pol: ReinjectPolicy, g):
        t = st.sigma
        m_lat = None
        if mask_px is not None:
            m_lat = downsample_mask(mask_px, st.x0_hat.shape[-2:], pol.mask_dilate_latent_cells).to(x0_edit.device)
        x0_new = m_lat * x0_edit + (1 - m_lat) * st.x0_hat if (pol.mask_preserve_latent and m_lat is not None) else x0_edit
        fresh = torch.randn(st.eps_orig.shape, generator=g, device=st.eps_orig.device, dtype=st.eps_orig.dtype)
        if pol.eps_mode == "reuse":
            eps = st.eps_orig
        elif pol.eps_mode == "fresh_global":
            eps = fresh
        elif pol.eps_mode == "fresh_masked":
            assert m_lat is not None
            eps = m_lat * fresh + (1 - m_lat) * st.eps_orig
        elif pol.eps_mode == "mix_zeta":
            z = pol.mix_zeta
            b = (1 - z) ** 0.5 * st.eps_orig + z ** 0.5 * fresh
            eps = m_lat * b + (1 - m_lat) * st.eps_orig if m_lat is not None else b
        else:
            raise ValueError(pol.eps_mode)
        return (1 - t) * x0_new + t * eps, m_lat

    # ---------- VAE ----------
    @torch.no_grad()
    def decode(self, lat: torch.Tensor) -> np.ndarray:
        z = (lat / self.sf + self.shift).to(torch.bfloat16)
        img = self.vae.decode(z, return_dict=False)[0].float()
        img = ((img.clamp(-1, 1) + 1) * 127.5).round().byte()[0].permute(1, 2, 0).cpu().numpy()
        return img

    @torch.no_grad()
    def encode(self, rgb: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().to(self.device) / 127.5 - 1
        z = self.vae.encode(x.to(torch.bfloat16)).latent_dist.mode().float()
        return (z - self.shift) * self.sf


class QwenImageBackbone(FlowBackbone):
    """Frozen Qwen-Image (20B MMDiT + Qwen2.5-VL-7B text encoder, 16-ch video-style VAE).

    Follows diffusers' QwenImagePipeline: 50 steps (T2I) or 40 steps (TI2I), True CFG 4.0 with
    negative prompt `" "` and norm rescale, dynamic shift on the sigma schedule.

    Automatically enables component-level CPU/GPU swapping between `text_encoder` (~15 GB) and
    `transformer` (~41 GB) on GPUs with <65 GB VRAM (e.g. 48 GB RTX 6000 Ada / L40S) so peak VRAM
    stays <= ~44 GB without per-layer offload overhead.
    """

    def __init__(
        self,
        device: str = "cuda",
        height: int = 1024,
        width: int = 1024,
        model_path: str | None = None,
        low_vram: Optional[bool] = None,
        load_text_encoders: bool = True,
        load_denoiser: bool = True,
    ):
        from diffusers import QwenImagePipeline

        self.kind = "qwen"
        self.spatial_ratio = 8
        self.device = device
        if low_vram is None:
            try:
                dev = torch.device(device)
                idx = dev.index if dev.index is not None else torch.cuda.current_device()
                total_bytes = torch.cuda.get_device_properties(idx).total_memory
                low_vram = total_bytes < 65 * (1024**3)
            except Exception:
                low_vram = False
        self.low_vram = bool(low_vram)

        model_src = resolve_model_source("qwen", model_path)
        skip: dict[str, None] = {}
        if not load_text_encoders:
            skip.update(text_encoder=None, tokenizer=None)
        if not load_denoiser:
            skip.update(transformer=None, vae=None)

        self.pipe = QwenImagePipeline.from_pretrained(model_src, torch_dtype=torch.bfloat16, **skip)
        self.pipe.set_progress_bar_config(disable=True)

        if self.low_vram and load_text_encoders and load_denoiser:
            if self.pipe.vae is not None:
                self.pipe.vae.to(device)
            self._gpu_resident = "none"
        else:
            self.pipe.to(device)
            self._gpu_resident = "both"

        self.vae = self.pipe.vae
        self.default_steps, self.cfg = 50, 4.0
        self._neg_cache: Optional[tuple[torch.Tensor, Optional[torch.Tensor]]] = None
        if self.vae is not None:
            z = self.vae.config.z_dim
            self.lat_mean = torch.tensor(self.vae.config.latents_mean).view(1, z, 1, 1).to(device)
            self.lat_std = torch.tensor(self.vae.config.latents_std).view(1, z, 1, 1).to(device)
        else:
            self.lat_mean = None
            self.lat_std = None
        self.set_size(height, width)

    def _ensure_gpu(self, which: str) -> None:
        if not self.low_vram or self._gpu_resident in (which, "both"):
            return
        if which == "text_encoder":
            if self._gpu_resident == "transformer" and self.pipe.transformer is not None:
                self.pipe.transformer.to("cpu")
                torch.cuda.empty_cache()
            if self.pipe.text_encoder is not None:
                self.pipe.text_encoder.to(self.device)
            self._gpu_resident = "text_encoder"
        elif which == "transformer":
            if self._gpu_resident == "text_encoder" and self.pipe.text_encoder is not None:
                self.pipe.text_encoder.to("cpu")
                torch.cuda.empty_cache()
            if self.pipe.transformer is not None:
                self.pipe.transformer.to(self.device)
            self._gpu_resident = "transformer"
        else:
            raise ValueError(which)

    @torch.no_grad()
    def encode_text(self, prompt: str) -> dict:
        self._ensure_gpu("text_encoder")
        pe, pm = self.pipe.encode_prompt(prompt=prompt, device=self.device)
        if self._neg_cache is None:
            ne, nm = self.pipe.encode_prompt(prompt=" ", device=self.device)
            self._neg_cache = (ne.detach().cpu(), nm.detach().cpu() if nm is not None else None)
        ne_dev = self._neg_cache[0].to(self.device)
        nm_dev = self._neg_cache[1].to(self.device) if self._neg_cache[1] is not None else None
        return dict(pe=pe, pm=pm, ne=ne_dev, nm=nm_dev)

    def sigmas(self, T: int) -> list[float]:
        from diffusers.pipelines.qwenimage.pipeline_qwenimage import calculate_shift

        sch = self.pipe.scheduler
        seq = (self.lat_hw[0] // 2) * (self.lat_hw[1] // 2)
        mu = calculate_shift(
            seq,
            sch.config.get("base_image_seq_len", 256),
            sch.config.get("max_image_seq_len", 4096),
            sch.config.get("base_shift", 0.5),
            sch.config.get("max_shift", 1.15),
        )
        sch.set_timesteps(sigmas=np.linspace(1.0, 1 / T, T), mu=mu, device=self.device)
        return [float(s) for s in sch.sigmas.cpu()]

    @torch.no_grad()
    def velocity(self, x: torch.Tensor, sigma: float, cond: dict) -> torch.Tensor:
        self._ensure_gpu("transformer")
        p, dt = self.pipe, torch.bfloat16
        H, W = self.lat_hw
        packed = p._pack_latents(x.to(dt), 1, 16, H, W)
        shapes = [[(1, H // 2, W // 2)]]
        t = torch.full((1,), sigma, device=self.device, dtype=dt)

        def _run(e, m):
            return p.transformer(
                hidden_states=packed,
                timestep=t,
                guidance=None,
                encoder_hidden_states_mask=m,
                encoder_hidden_states=e,
                img_shapes=shapes,
                return_dict=False,
            )[0]

        c = _run(cond["pe"], cond["pm"]).float()
        if abs(float(self.cfg) - 1.0) < 1e-6:
            out = c
        else:
            n = _run(cond["ne"], cond["nm"]).float()
            comb = n + self.cfg * (c - n)
            out = comb * (torch.norm(c, dim=-1, keepdim=True) / torch.norm(comb, dim=-1, keepdim=True).clamp(min=1e-8))
        return p._unpack_latents(out, self.h, self.w, 8)[:, :, 0].float()

    @torch.no_grad()
    def decode(self, lat: torch.Tensor) -> np.ndarray:
        z = (lat * self.lat_std + self.lat_mean)[:, :, None].to(torch.bfloat16)
        img = self.vae.decode(z, return_dict=False)[0][:, :, 0].float()
        return ((img.clamp(-1, 1) + 1) * 127.5).round().byte()[0].permute(1, 2, 0).cpu().numpy()

    @torch.no_grad()
    def encode(self, rgb: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None, :, None].float().to(self.device) / 127.5 - 1
        z = self.vae.encode(x.to(torch.bfloat16)).latent_dist.mode()[:, :, 0].float()
        return (z - self.lat_mean) / self.lat_std


class LongCatImageBackbone(FlowBackbone):
    """Frozen LongCat-Image (6B MMDiT + Qwen2.5-VL-7B text encoder + FLUX-compatible 16-ch AutoencoderKL).

    Follows diffusers' LongCatImagePipeline: dynamic-shift FlowMatchEulerDiscreteScheduler,
    True CFG with empty negative prompt `""` and clamped norm renormalization, without internal
    prompt rewriting (contrastive src/tar prompts are authored directly by the planner).
    Automatically swaps `text_encoder` (~15 GB) and `transformer` (~12 GB) on GPUs with <36 GB VRAM.
    """

    def __init__(
        self,
        device: str = "cuda",
        height: int = 1024,
        width: int = 1024,
        model_path: str | None = None,
        low_vram: Optional[bool] = None,
        load_text_encoders: bool = True,
        load_denoiser: bool = True,
    ):
        from diffusers import LongCatImagePipeline

        self.kind = "longcat"
        self.spatial_ratio = 8
        self.device = device
        if low_vram is None:
            try:
                dev = torch.device(device)
                idx = dev.index if dev.index is not None else torch.cuda.current_device()
                total_bytes = torch.cuda.get_device_properties(idx).total_memory
                low_vram = total_bytes < 36 * (1024**3)
            except Exception:
                low_vram = False
        self.low_vram = bool(low_vram)

        model_src = resolve_model_source("longcat", model_path)
        skip: dict[str, None] = {}
        if not load_text_encoders:
            skip.update(text_encoder=None, tokenizer=None)
        if not load_denoiser:
            skip.update(transformer=None, vae=None)

        self.pipe = LongCatImagePipeline.from_pretrained(model_src, torch_dtype=torch.bfloat16, **skip)
        self.pipe.set_progress_bar_config(disable=True)

        if self.low_vram and load_text_encoders and load_denoiser:
            if self.pipe.vae is not None:
                self.pipe.vae.to(device)
            self._gpu_resident = "none"
        else:
            self.pipe.to(device)
            self._gpu_resident = "both"

        self.vae = self.pipe.vae
        if self.vae is not None:
            self.sf = self.vae.config.scaling_factor
            self.shift = self.vae.config.shift_factor or 0.0
        else:
            self.sf, self.shift = 1.0, 0.0
        self.default_steps, self.cfg = 50, 4.5
        self._neg_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self.set_size(height, width)

    def _ensure_gpu(self, which: str) -> None:
        if not self.low_vram or self._gpu_resident in (which, "both"):
            return
        if which == "text_encoder":
            if self._gpu_resident == "transformer" and self.pipe.transformer is not None:
                self.pipe.transformer.to("cpu")
                torch.cuda.empty_cache()
            if self.pipe.text_encoder is not None:
                self.pipe.text_encoder.to(self.device)
            self._gpu_resident = "text_encoder"
        elif which == "transformer":
            if self._gpu_resident == "text_encoder" and self.pipe.text_encoder is not None:
                self.pipe.text_encoder.to("cpu")
                torch.cuda.empty_cache()
            if self.pipe.transformer is not None:
                self.pipe.transformer.to(self.device)
            self._gpu_resident = "transformer"
        else:
            raise ValueError(which)

    @torch.no_grad()
    def encode_text(self, prompt: str) -> dict:
        self._ensure_gpu("text_encoder")
        pe, tids = self.pipe.encode_prompt(prompt=prompt)
        if self._neg_cache is None:
            ne, ntids = self.pipe.encode_prompt(prompt="")
            self._neg_cache = (ne.detach().cpu(), ntids.detach().cpu())
        ne_dev = self._neg_cache[0].to(self.device)
        ntids_dev = self._neg_cache[1].to(self.device)
        return dict(pe=pe, tids=tids, ne=ne_dev, ntids=ntids_dev)

    def sigmas(self, T: int) -> list[float]:
        from diffusers.pipelines.longcat_image.pipeline_longcat_image import calculate_shift

        sch = self.pipe.scheduler
        seq = (self.lat_hw[0] // 2) * (self.lat_hw[1] // 2)
        mu = calculate_shift(
            seq,
            sch.config.get("base_image_seq_len", 256),
            sch.config.get("max_image_seq_len", 4096),
            sch.config.get("base_shift", 0.5),
            sch.config.get("max_shift", 1.15),
        )
        sch.set_timesteps(sigmas=np.linspace(1.0, 1.0 / T, T), mu=mu, device=self.device)
        return [float(s) for s in sch.sigmas.cpu()]

    @torch.no_grad()
    def velocity(self, x: torch.Tensor, sigma: float, cond: dict) -> torch.Tensor:
        from diffusers.pipelines.longcat_image.pipeline_longcat_image import prepare_pos_ids

        self._ensure_gpu("transformer")
        p, dt = self.pipe, torch.bfloat16
        H, W = self.lat_hw
        packed = p._pack_latents(x.to(dt), 1, 16, H, W)
        img_ids = prepare_pos_ids(
            modality_id=1,
            type="image",
            start=(p.tokenizer_max_length, p.tokenizer_max_length),
            height=H // 2,
            width=W // 2,
        ).to(self.device)
        t = torch.full((1,), sigma, device=self.device, dtype=dt)
        c = p.transformer(
            hidden_states=packed,
            timestep=t,
            guidance=None,
            encoder_hidden_states=cond["pe"],
            txt_ids=cond["tids"],
            img_ids=img_ids,
            return_dict=False,
        )[0].float()
        if abs(float(self.cfg) - 1.0) < 1e-6:
            out = c
        else:
            u = p.transformer(
                hidden_states=packed,
                timestep=t,
                encoder_hidden_states=cond["ne"],
                txt_ids=cond["ntids"],
                img_ids=img_ids,
                return_dict=False,
            )[0].float()
            comb = u + float(self.cfg) * (c - u)
            cond_norm = torch.norm(c, dim=-1, keepdim=True)
            noise_norm = torch.norm(comb, dim=-1, keepdim=True)
            scale = (cond_norm / (noise_norm + 1e-8)).clamp(min=0.0, max=1.0)
            out = comb * scale
        return p._unpack_latents(out, self.h, self.w, 8).float()


class MiniMaxH3ImageBackbone(FlowBackbone):
    """Frozen MiniMax-H3-Image (33.1B single-stream DiT + Qwen3-VL-32B + 24-ch 16x ViT-decoder VAE).

    Exact mathematical & API bridge to FlowBackbone:
      - Fixed 6-step distilled PDD schedule (`sigmas = [1.0, 0.9675, 0.8875, 0.75, 0.5328, 0.2320, 0.0]`),
        guidance-distilled (`CFG = 1.0`, no negative prompt), per-step output head `pdd_step_index in {0..5}`.
      - Reversed velocity sign: H3 DiT predicts data-ward velocity `v_h3 = x0 - eps` at `t = 1 - sigma`.
        `velocity()` negates it to return FlowBackbone's convention `v = eps - x0` (`x0 = x_t - sigma * v`).
      - 24-channel latents with 16x spatial downsampling and 2x2 patch -> canvas height/width multiples of 32.
      - ImageNet RGB pixel normalization (`mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)`), FP32 VAE.
      - Automatic 2-GPU placement (`cuda:0` = Qwen3-VL ~67 GB, `cuda:1` = DiT ~66 GB + VAE ~2.3 GB)
        when >=2 GPUs are visible and `device` is unset or `"cuda"`, or automatic component CPU swap on 1 GPU.
      - Supports both pure T2I (`encode_text`) and native multi-reference editing (`encode_edit_cond` with `<Picture i>`).
    """

    SAMPLE_SIGMAS = (
        1.0,
        0.9675236940383911,
        0.8875485062599182,
        0.75,
        0.5327739119529724,
        0.23200887441635132,
        0.0,
    )
    PIXEL_MEAN = (0.485, 0.456, 0.406)
    PIXEL_STD = (0.229, 0.224, 0.225)
    TEXT_ENCODER_LAYER = 50
    MAX_SEQUENCE_LENGTH = 4096
    REFERENCE_NOISE_AUG = 0.999
    IMAGE_TAG = 0
    TEXT_TAG = 1

    def __init__(
        self,
        device: str | None = None,
        height: int = 2048,
        width: int = 2048,
        model_path: str | None = None,
        low_vram: Optional[bool] = None,
        load_text_encoders: bool = True,
        load_denoiser: bool = True,
    ):
        try:
            from diffusers import (
                AutoencoderKLMiniMaxH3Image,
                MiniMaxH3ImageTransformer2DModel,
                MiniMaxH3Scheduler,
            )
            from transformers import Qwen2TokenizerFast, Qwen3VLForConditionalGeneration, Qwen3VLProcessor
        except ImportError as exc:
            raise ImportError(
                "MiniMaxH3ImageBackbone requires diffusers installed from git main and transformers>=5.0.0: "
                "pip install git+https://github.com/huggingface/diffusers.git 'transformers>=5.0.0'"
            ) from exc

        self.kind = "h3"
        self.spatial_ratio = 16
        self.latent_channels = 24
        self.patch_size = (1, 2, 2)
        self.canvas_multiple = 32
        self.default_steps = 6
        self.cfg = 1.0

        ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
        can_split_2gpu = False
        if ngpu >= 2 and device in (None, "", "cuda"):
            try:
                m0 = torch.cuda.get_device_properties(0).total_memory
                m1 = torch.cuda.get_device_properties(1).total_memory
                can_split_2gpu = min(m0, m1) >= 72 * (1024**3)
            except Exception:
                can_split_2gpu = True
        if can_split_2gpu:
            self.te_device = torch.device("cuda:0")
            self.device = torch.device("cuda:1")
            self.low_vram = False
        else:
            dev = torch.device("cuda:0" if device in (None, "", "cuda") and ngpu >= 1 else (device or "cpu"))
            self.te_device = dev
            self.device = dev
            if low_vram is None:
                try:
                    idx = dev.index if dev.index is not None else torch.cuda.current_device()
                    total_bytes = torch.cuda.get_device_properties(idx).total_memory
                    low_vram = total_bytes < 145 * (1024**3)
                except Exception:
                    low_vram = True
            self.low_vram = bool(low_vram)

        model_src = resolve_model_source("h3", model_path)
        self.tokenizer = Qwen2TokenizerFast.from_pretrained(model_src, subfolder="tokenizer") if load_text_encoders else None
        self.processor = Qwen3VLProcessor.from_pretrained(model_src, subfolder="processor") if load_text_encoders else None
        self.text_encoder = (
            Qwen3VLForConditionalGeneration.from_pretrained(
                model_src, subfolder="text_encoder", torch_dtype=torch.bfloat16
            )
            if load_text_encoders
            else None
        )
        self.transformer = (
            MiniMaxH3ImageTransformer2DModel.from_pretrained(
                model_src, subfolder="transformer_diffusers", torch_dtype=torch.bfloat16
            )
            if load_denoiser
            else None
        )
        self.vae = (
            AutoencoderKLMiniMaxH3Image.from_pretrained(
                model_src, subfolder="vae_diffusers", torch_dtype=torch.float32
            )
            if load_denoiser
            else None
        )
        self.scheduler = MiniMaxH3Scheduler.from_pretrained(model_src, subfolder="scheduler")
        self.pipe = None

        if self.vae is not None:
            self.vae.to(self.device).eval()
        if self.text_encoder is not None:
            self.text_encoder.eval()
        if self.transformer is not None:
            self.transformer.eval()
        if self.low_vram and load_text_encoders and load_denoiser:
            self._gpu_resident = "none"
        else:
            if self.text_encoder is not None:
                self.text_encoder.to(self.te_device)
            if self.transformer is not None:
                self.transformer.to(self.device)
            self._gpu_resident = "both"

        if self.vae is not None:
            self.lat_mean = torch.tensor(
                self.vae.config.latents_mean, dtype=torch.float32, device=self.device
            ).view(1, -1, 1, 1)
            self.lat_std = torch.tensor(
                self.vae.config.latents_std, dtype=torch.float32, device=self.device
            ).view(1, -1, 1, 1)
        else:
            self.lat_mean = None
            self.lat_std = None
        self.pixel_mean = torch.tensor(self.PIXEL_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.pixel_std = torch.tensor(self.PIXEL_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

        ts = torch.tensor([1.0 - s for s in self.SAMPLE_SIGMAS[:-1]], dtype=torch.float32)
        self._timesteps_f32 = ts
        self._sigmas_f32 = [float(x) for x in torch.cat([1.0 - ts, torch.zeros(1)])]
        self.set_size(height, width)

    def _ensure_gpu(self, which: str) -> None:
        if not self.low_vram or self._gpu_resident in (which, "both"):
            return
        if which == "text_encoder":
            if self._gpu_resident == "transformer" and self.transformer is not None:
                self.transformer.to("cpu")
                torch.cuda.empty_cache()
            if self.text_encoder is not None:
                self.text_encoder.to(self.te_device)
            self._gpu_resident = "text_encoder"
        elif which == "transformer":
            if self._gpu_resident == "text_encoder" and self.text_encoder is not None:
                self.text_encoder.to("cpu")
                torch.cuda.empty_cache()
            if self.transformer is not None:
                self.transformer.to(self.device)
            self._gpu_resident = "transformer"
        else:
            raise ValueError(which)

    def set_size(self, height: int, width: int) -> None:
        """Change output canvas resolution (must be multiples of 32 = 16x VAE * 2x2 patch)."""
        assert height % 32 == 0 and width % 32 == 0, f"H3 resolution must be multiples of 32, got {height}x{width}"
        self.h, self.w = height, width
        self.lat_hw = (height // 16, width // 16)

    def sigmas(self, T: int = 6) -> list[float]:
        return list(self._sigmas_f32)

    def init_noise(self, seed: int) -> torch.Tensor:
        g = torch.Generator("cpu").manual_seed(int(seed) & 0xFFFFFFFF)
        return torch.randn((1, self.latent_channels, *self.lat_hw), generator=g, dtype=torch.float32).to(self.device)

    @torch.no_grad()
    def encode(self, rgb: np.ndarray) -> torch.Tensor:
        pixels = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        pixels = (pixels - self.pixel_mean) / self.pixel_std
        z = self.vae.encode(pixels, return_dict=False)[0].mode().float()
        return (z - self.lat_mean) / self.lat_std

    @torch.no_grad()
    def decode(self, lat: torch.Tensor) -> np.ndarray:
        z = lat.to(self.device, dtype=torch.float32) * self.lat_std + self.lat_mean
        img = self.vae.decode(z, return_dict=False)[0].float()
        img = (img * self.pixel_std + self.pixel_mean).clamp(0.0, 1.0)
        return (img * 255.0).clamp(0, 255).to(torch.uint8)[0].permute(1, 2, 0).cpu().numpy()

    @torch.no_grad()
    def encode_text(self, prompt: str) -> dict:
        """Pure text-to-image conditioning (no reference image)."""
        from diffusers.modular_pipelines.minimax_h3_image.encoders import get_qwen3vl_prompt_embeds

        self._ensure_gpu("text_encoder")
        token_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"][: self.MAX_SEQUENCE_LENGTH]
        if not token_ids:
            token_ids = self.tokenizer(" ", add_special_tokens=False)["input_ids"]
        pe = get_qwen3vl_prompt_embeds(
            self.text_encoder,
            self.processor,
            token_ids,
            {},
            text_encoder_layer=self.TEXT_ENCODER_LAYER,
            device=self.te_device,
            dtype=torch.bfloat16,
        ).to(self.device)
        tags = torch.full((len(token_ids),), self.TEXT_TAG, dtype=torch.long)
        return dict(prompt_embeds=pe, text_token_tags=tags, ref_rows=None, ref_grids=[], _layout_cache={})

    @torch.no_grad()
    def encode_edit_cond(self, prompt: str, ref_images: list, seed: int = 1234) -> dict:
        """Native MiniMax-H3-Image multi-reference edit conditioning (`<Picture 1>`, `<Picture 2>`, ...)."""
        from PIL import Image, ImageOps
        from diffusers.modular_pipelines.minimax_h3_image.before_denoise import patchify_video_latents
        from diffusers.modular_pipelines.minimax_h3_image.before_encoder import bound_short_edge
        from diffusers.modular_pipelines.minimax_h3_image.encoders import get_qwen3vl_prompt_embeds

        imgs = [ImageOps.exif_transpose(im).convert("RGB") for im in ref_images]
        ref_imgs = []
        vis_imgs = []
        for im in imgs:
            rw, rh = bound_short_edge(im.width, im.height, 1024, 2048, self.canvas_multiple)
            ref_imgs.append(im if (rw, rh) == im.size else im.resize((rw, rh), Image.Resampling.LANCZOS))
            vw, vh = bound_short_edge(im.width, im.height, 1024, 1024, self.canvas_multiple)
            vis_imgs.append(im if (vw, vh) == im.size else im.resize((vw, vh), Image.Resampling.LANCZOS))

        self._ensure_gpu("text_encoder")
        vision = self.processor.image_processor(images=vis_imgs, return_tensors="pt")
        merge_size = self.processor.image_processor.merge_size ** 2
        token_ids, token_tags = [], []
        v_start = self.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        v_pad = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        v_end = self.tokenizer.convert_tokens_to_ids("<|vision_end|>")
        for idx, grid in enumerate(vision["image_grid_thw"]):
            label_ids = self.tokenizer(f"Picture {idx + 1}: ", add_special_tokens=False)["input_ids"][
                : self.MAX_SEQUENCE_LENGTH
            ]
            vision_ids = [v_start] + [v_pad] * (int(grid.prod()) // merge_size) + [v_end]
            token_ids += label_ids + vision_ids
            token_tags += [self.TEXT_TAG] * len(label_ids) + [self.IMAGE_TAG] * len(vision_ids)
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"][: self.MAX_SEQUENCE_LENGTH]
        token_ids += prompt_ids
        token_tags += [self.TEXT_TAG] * len(prompt_ids)

        pe = get_qwen3vl_prompt_embeds(
            self.text_encoder,
            self.processor,
            token_ids,
            {"pixel_values": vision["pixel_values"], "image_grid_thw": vision["image_grid_thw"]},
            text_encoder_layer=self.TEXT_ENCODER_LAYER,
            device=self.te_device,
            dtype=torch.bfloat16,
        ).to(self.device)
        tags = torch.tensor(token_tags, dtype=torch.long)

        gen = torch.Generator("cpu").manual_seed(int(seed) & 0xFFFFFFFF)
        _, patch_h, patch_w = self.patch_size
        ref_grids = []
        cond_rows = []
        t_ref = torch.tensor(self.REFERENCE_NOISE_AUG, dtype=torch.float32)
        for im in ref_imgs:
            px = torch.from_numpy(np.array(im)).to(self.device).permute(2, 0, 1)[None]
            px = px[
                ...,
                : px.shape[-2] // self.spatial_ratio * self.spatial_ratio,
                : px.shape[-1] // self.spatial_ratio * self.spatial_ratio,
            ]
            px = (px.to(torch.float32).div(255.0) - self.pixel_mean) / self.pixel_std
            post = self.vae.encode(px, return_dict=False)[0]
            lat = post.sample(generator=gen).to(torch.float16).float()
            lat = lat[..., : lat.shape[-2] // patch_h * patch_h, : lat.shape[-1] // patch_w * patch_w]
            lat = (lat - self.lat_mean) / self.lat_std
            ref_grids.append((int(lat.shape[-2]), int(lat.shape[-1])))
            noise = torch.randn(lat.shape, generator=gen, dtype=torch.float32).to(self.device)
            noised = self.scheduler.scale_noise(lat, t_ref, noise)
            cond_rows.append(patchify_video_latents(noised[:, :, None], self.patch_size))
        ref_rows = torch.cat(cond_rows, dim=0)
        return dict(
            prompt_embeds=pe,
            text_token_tags=tags,
            ref_rows=ref_rows,
            ref_grids=ref_grids,
            _layout_cache={},
        )

    def _get_layout(self, cond: dict) -> dict:
        from diffusers.modular_pipelines.minimax_h3_image.before_denoise import build_image_packed_sequence

        key = self.lat_hw
        if key in cond["_layout_cache"]:
            return cond["_layout_cache"][key]
        pos_ids, tok_tags, img_idx, txt_idx, num_ref = build_image_packed_sequence(
            cond["text_token_tags"],
            cond["ref_grids"],
            self.lat_hw[0],
            self.lat_hw[1],
            self.patch_size,
            self.IMAGE_TAG,
        )
        seq_len = int(img_idx.numel() + txt_idx.numel())
        row_plans = []
        for ts_val in self._timesteps_f32:
            rt = torch.full((seq_len,), float(ts_val), dtype=torch.float32)
            if num_ref > 0:
                rt[img_idx[:num_ref]] = self.REFERENCE_NOISE_AUG
            uniq, inv = torch.unique(rt, sorted=True, return_inverse=True)
            row_plans.append((uniq.to(self.device), inv.to(self.device)))
        layout = dict(
            position_ids=pos_ids.to(self.device),
            token_tags=tok_tags.to(self.device),
            image_indices=img_idx.to(self.device),
            text_indices=txt_idx.to(self.device),
            num_reference_rows=num_ref,
            row_plans=row_plans,
        )
        cond["_layout_cache"][key] = layout
        return layout

    @torch.no_grad()
    def velocity(self, x: torch.Tensor, sigma: float, cond: dict) -> torch.Tensor:
        """Predict FlowBackbone-convention velocity `v = eps - x0` (negated from H3's data-ward velocity)."""
        from diffusers.modular_pipelines.minimax_h3_image.before_denoise import patchify_video_latents

        self._ensure_gpu("transformer")
        layout = self._get_layout(cond)
        step_idx = min(range(6), key=lambda i: abs(self._sigmas_f32[i] - float(sigma)))
        uniq_t, t_idx = layout["row_plans"][step_idx]

        tgt_rows = patchify_video_latents(x.to(self.device, dtype=torch.float32)[:, :, None], self.patch_size)
        packed = torch.cat([cond["ref_rows"], tgt_rows], dim=0) if cond["ref_rows"] is not None else tgt_rows

        v_h3_rows = self.transformer(
            hidden_states=packed[None],
            encoder_hidden_states=cond["prompt_embeds"],
            timestep=uniq_t,
            timestep_indices=t_idx,
            pdd_step_index=step_idx,
            position_ids=layout["position_ids"],
            token_tags=layout["token_tags"],
            image_indices=layout["image_indices"],
            text_indices=layout["text_indices"],
            return_dict=False,
        )[0][0, layout["num_reference_rows"] :].float()

        _, patch_h, patch_w = self.patch_size
        H_lat, W_lat = self.lat_hw
        v_h3 = v_h3_rows.reshape(1, H_lat // patch_h, W_lat // patch_w, self.latent_channels, patch_h, patch_w)
        v_h3 = v_h3.permute(0, 3, 1, 4, 2, 5).reshape(1, self.latent_channels, H_lat, W_lat).contiguous()
        return -v_h3

    @torch.no_grad()
    def generate_edit(
        self,
        ref_images: list,
        prompt: str,
        output_size: tuple[int, int] | None = None,
        seed: int = 1234,
        min_generation_area: int = 4194304,
    ):
        """Official 6-step native MiniMax-H3-Image editing pass (returns PIL.Image RGB)."""
        from PIL import Image
        from diffusers.modular_pipelines.minimax_h3_image.before_denoise import get_image_canvas_size

        out_w, out_h = output_size if output_size is not None else ref_images[0].size
        canv_h, canv_w = get_image_canvas_size(out_h, out_w, min_generation_area, self.canvas_multiple)
        self.set_size(canv_h, canv_w)
        cond = self.encode_edit_cond(prompt, ref_images, seed=seed)
        sig = self.sigmas(6)
        x = self.init_noise(seed)
        for i in range(6):
            s = sig[i]
            v = self.velocity(x, s, cond)
            x = x + (sig[i + 1] - s) * v
        img = Image.fromarray(self.decode(x), "RGB")
        if img.size != (out_w, out_h):
            img = img.resize((out_w, out_h), Image.Resampling.LANCZOS)
        return img
