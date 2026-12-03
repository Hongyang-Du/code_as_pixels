"""White-box Flow Matching backbones (FLUX.1-dev, SD3.5-Medium, Qwen-Image) with checkpoint access and re-entry.

Convention:
    sigma in [0, 1], sigma = 1 is pure noise, x_t = (1 - sigma) * x_0 + sigma * eps, v = eps - x_0.
    Latents are kept unpacked [1, 16, H/8, W/8] in float32 (or bfloat16 for exact Qwen-Image scheduler parity).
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
    "sd35": "stabilityai/stable-diffusion-3.5-medium",
    "flux2": "black-forest-labs/FLUX.2-dev",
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
    """Encode prompt while keeping heavy T5 text encoders on CPU between calls (saves ~10GB VRAM on FLUX/SD3.5)."""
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
    """Offload secondary/tertiary text encoders (e.g. FLUX/SD3.5 T5-XXL) to CPU."""
    moved = False
    for name in ("text_encoder_2", "text_encoder_3"):
        m = getattr(bb.pipe, name, None)
        if m is not None:
            m.to("cpu")
            moved = True
    if moved:
        torch.cuda.empty_cache()


class FlowBackbone:
    """White-box wrapper around frozen FLUX.1-dev or SD3.5-Medium pipelines."""

    def __init__(
        self,
        kind: str,
        device: str = "cuda",
        height: int = 1024,
        width: int = 1024,
        model_path: str | None = None,
        load_text_encoders: bool = True,
        load_denoiser: bool = True,
    ):
        self.kind = kind
        self.device = device
        self.h, self.w = height, width
        dt = torch.bfloat16
        model_src = resolve_model_source(kind, model_path)

        skip: dict[str, None] = {}
        if not load_denoiser:
            skip.update(transformer=None, vae=None)

        if kind == "sd35":
            from diffusers import StableDiffusion3Pipeline

            if not load_text_encoders:
                skip.update(text_encoder=None, text_encoder_2=None, text_encoder_3=None)
            self.pipe = StableDiffusion3Pipeline.from_pretrained(model_src, torch_dtype=dt, **skip).to(device)
            self.default_steps, self.cfg = 40, 4.5
        elif kind == "flux":
            from diffusers import FluxPipeline

            if not load_text_encoders:
                skip.update(text_encoder=None, text_encoder_2=None)
            self.pipe = FluxPipeline.from_pretrained(model_src, torch_dtype=dt, **skip).to(device)
            self.default_steps, self.cfg = 28, 3.5
        else:
            raise ValueError(f"Unsupported FlowBackbone kind: {kind!r}")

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
        if kind == "flux2":
            from .flux2 import Flux2Backbone

            return Flux2Backbone(**kw)  # type: ignore[return-value]
        return cls(kind, **kw)

    # ---------- conditioning / schedule ----------
    @torch.no_grad()
    def encode_text(self, prompt: str) -> dict:
        p = self.pipe
        if self.kind == "sd35":
            pe, npe, ppe, nppe = p.encode_prompt(
                prompt=prompt,
                prompt_2=None,
                prompt_3=None,
                do_classifier_free_guidance=True,
                device=self.device,
            )
            return dict(pe=torch.cat([npe, pe]), ppe=torch.cat([nppe, ppe]))
        pe, ppe, tids = p.encode_prompt(prompt=prompt, prompt_2=None, device=self.device)
        return dict(pe=pe, ppe=ppe, tids=tids)

    def sigmas(self, T: int) -> list[float]:
        from diffusers.pipelines.flux.pipeline_flux import calculate_shift

        sch = self.pipe.scheduler
        if self.kind == "flux":
            seq = (self.lat_hw[0] // 2) * (self.lat_hw[1] // 2)
            mu = calculate_shift(
                seq,
                sch.config.get("base_image_seq_len", 256),
                sch.config.get("max_image_seq_len", 4096),
                sch.config.get("base_shift", 0.5),
                sch.config.get("max_shift", 1.15),
            )
            sch.set_timesteps(sigmas=np.linspace(1.0, 1 / T, T), mu=mu, device=self.device)
        else:
            sch.set_timesteps(T, device=self.device)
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
        if self.kind == "sd35":
            xi = torch.cat([x, x]).to(dt)
            t = torch.full((2,), sigma * 1000.0, device=self.device, dtype=torch.float32)
            out = p.transformer(
                hidden_states=xi,
                timestep=t,
                encoder_hidden_states=cond["pe"],
                pooled_projections=cond["ppe"],
                return_dict=False,
            )[0].float()
            u, c = out.chunk(2)
            return u + self.cfg * (c - u)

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
