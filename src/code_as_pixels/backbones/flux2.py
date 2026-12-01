"""White-box FLUX.2 [dev] backbone (`black-forest-labs/FLUX.2-dev`), matching diffusers' Flux2Pipeline."""

from __future__ import annotations

import numpy as np
import torch

from .flow import resolve_model_source

FLUX2_SETTINGS = dict(
    height=1024,
    width=1024,
    steps=50,
    guidance=4.0,
    max_sequence_length=512,
    text_encoder_out_layers=(10, 20, 30),
)


class Flux2Backbone:
    """White-box wrapper around frozen FLUX.2 [dev] with patchified [1, 128, H/16, W/16] latent access."""

    def __init__(
        self,
        device: str = "cuda",
        height: int = 1024,
        width: int = 1024,
        model_path: str | None = None,
        load_text_encoders: bool = True,
        load_denoiser: bool = True,
    ):
        from diffusers import Flux2Pipeline

        self.kind, self.device, self.h, self.w = "flux2", device, height, width
        model_src = resolve_model_source("flux2", model_path)
        skip: dict[str, None] = {}
        if not load_text_encoders:
            skip["text_encoder"] = None
        if not load_denoiser:
            skip.update(transformer=None, vae=None)
        self.pipe = Flux2Pipeline.from_pretrained(model_src, torch_dtype=torch.bfloat16, **skip).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.vae = self.pipe.vae
        self.lat_hw = (height // 16, width // 16)
        self.default_steps = FLUX2_SETTINGS["steps"]
        self.cfg = FLUX2_SETTINGS["guidance"]
        self._ids = None

    def set_size(self, height: int, width: int) -> None:
        assert height % 16 == 0 and width % 16 == 0
        self.h, self.w = height, width
        self.lat_hw = (height // 16, width // 16)
        self._ids = None

    @torch.no_grad()
    def encode_text(self, prompt: str) -> dict:
        pe, tids = self.pipe.encode_prompt(
            prompt=prompt,
            device=self.device,
            num_images_per_prompt=1,
            max_sequence_length=FLUX2_SETTINGS["max_sequence_length"],
            text_encoder_out_layers=FLUX2_SETTINGS["text_encoder_out_layers"],
        )
        return dict(pe=pe, tids=tids)

    def sigmas(self, T: int) -> list[float]:
        from diffusers.pipelines.flux2.pipeline_flux2 import compute_empirical_mu

        sch = self.pipe.scheduler
        seq = self.lat_hw[0] * self.lat_hw[1]
        sch.set_timesteps(
            sigmas=np.linspace(1.0, 1 / T, T),
            mu=compute_empirical_mu(image_seq_len=seq, num_steps=T),
            device=self.device,
        )
        return [float(s) for s in sch.sigmas.cpu()]

    def init_noise(self, seed: int) -> torch.Tensor:
        g = torch.Generator("cpu").manual_seed(int(seed) & 0xFFFFFFFF)
        return torch.randn((1, 128, *self.lat_hw), generator=g, dtype=torch.float32).to(self.device)

    def pipeline_noise(self, n: int = 1, seed: int = 42) -> torch.Tensor:
        from diffusers.utils.torch_utils import randn_tensor

        g = torch.Generator(self.device).manual_seed(int(seed))
        z = randn_tensor((n, 128, *self.lat_hw), generator=g, device=torch.device(self.device), dtype=torch.bfloat16)
        return z.float()

    def pack(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        return x.reshape(b, c, h * w).permute(0, 2, 1)

    def unpack(self, t: torch.Tensor) -> torch.Tensor:
        b, _, c = t.shape
        h, w = self.lat_hw
        return t.permute(0, 2, 1).reshape(b, c, h, w)

    def latent_ids(self, x: torch.Tensor) -> torch.Tensor:
        if self._ids is None:
            self._ids = self.pipe._prepare_latent_ids(x).to(self.device)
        return self._ids

    @torch.no_grad()
    def velocity(self, x: torch.Tensor, sigma: float, cond: dict) -> torch.Tensor:
        dt = torch.bfloat16
        xb = x.to(dt)
        t = (torch.tensor(sigma, dtype=torch.float32, device=self.device) * 1000).reshape(1).to(dt)
        g = torch.full([1], self.cfg, device=self.device, dtype=torch.float32)
        out = self.pipe.transformer(
            hidden_states=self.pack(xb),
            timestep=t / 1000,
            guidance=g,
            encoder_hidden_states=cond["pe"],
            txt_ids=cond["tids"],
            img_ids=self.latent_ids(xb),
            return_dict=False,
        )[0]
        out = out[:, : self.lat_hw[0] * self.lat_hw[1]]
        return self.unpack(out).float()

    def euler_step(self, x: torch.Tensor, v: torch.Tensor, s: float, sn: float) -> torch.Tensor:
        dt = torch.tensor(sn, dtype=torch.float32, device=x.device) - torch.tensor(s, dtype=torch.float32, device=x.device)
        return (x.float() + dt * v.to(torch.bfloat16)).to(torch.bfloat16).float()

    def _bn(self, dtype):
        v = self.vae
        mean = v.bn.running_mean.view(1, -1, 1, 1).to(self.device, dtype)
        std = torch.sqrt(v.bn.running_var.view(1, -1, 1, 1) + v.config.batch_norm_eps).to(self.device, dtype)
        return mean, std

    @torch.no_grad()
    def decode(self, lat: torch.Tensor) -> np.ndarray:
        z = lat.to(torch.bfloat16)
        mean, std = self._bn(z.dtype)
        z = self.pipe._unpatchify_latents(z * std + mean)
        img = self.vae.decode(z, return_dict=False)[0]
        img = (img / 2 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1).float().numpy()
        return (img[0] * 255).round().astype("uint8")

    @torch.no_grad()
    def encode(self, rgb: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().to(self.device) / 127.5 - 1
        z = self.vae.encode(x.to(self.vae.dtype)).latent_dist.mode()
        z = self.pipe._patchify_latents(z)
        mean, std = self._bn(z.dtype)
        return ((z - mean) / std).float()
