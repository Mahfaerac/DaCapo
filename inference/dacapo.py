#!/usr/bin/env python
"""DaCapo: long-video character replacement, inference only, on one GPU.

This file runs on top of the official LTX-2 code (https://github.com/Lightricks/LTX-2, commit a95ab85; packages
ltx-core and ltx-pipelines). It contains inference code only. See README.md for the setup and install.sh for the
environments.

Pipeline (`python dacapo.py run ...`), every step on the same GPU, one after another:
   1 prep       source -> 24 fps, about 1 MP (sides multiples of 32), a pseudo first frame (frame 0 copied once in front)
   2 vlm up     vLLM server with the vision-language model (only while steps 3-5 run)
   3 frames     keyframes: pseudo first frame, then the full rule (kf_decider.py: hard cut / drift / new person; anchor reused
                within a shot for at most 30 s; pseudo-first-frame exception for a frontal face / full body); 2 s chunks
   4 targets    the VLM says which target character(s) each chosen frame shows; frames without a target keep the source
                frame as anchor
   5 captions   edit prompt and video prompt of each chosen frame
   6 vlm down
   7 edit       image mode of the LoRA edits each chosen frame once (reference slot embedding, negative-time layout),
                saving denoised anchor latents directly and decoding preview PNGs
   8 assemble   chunk plan; edited anchors reuse their denoised latents directly (PNGs are kept for preview only)
   9 generate   video mode of the LoRA, chunk by chunk (encode the source window, denoise, decode); the history of a chunk
                is the previous chunk's latent after each denoising step; the anchor is the latest anchor latent
  10 finish     drop the pseudo first frame -> WORK/out/final.mp4 (with the source audio)

See `python dacapo.py run --help` for all options.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

# ======================================================================================================================
# Fixed settings of the released DaCapo adapter (do not change)
# ======================================================================================================================
FPS = 24.0
SIGMAS = (1.0, 0.9375, 0.8333, 0.625, 0.0)  # 4 steps, image and video mode
import os as _os
if _os.environ.get("DACAPO_SIGMAS"):  # optional: a different 4-step sigma schedule (image and video mode)
    SIGMAS = tuple(float(x) for x in _os.environ["DACAPO_SIGMAS"].split(","))
SOURCE_SPATIAL_OFFSET = 2048.0  # the source is shifted along the width by this many pixels
CHUNK_LATENTS = 6  # 2 s chunks (one latent = 8 frames)
FIRST_CHUNK_MIN = 3
CHUNK_LATENTS_LIMIT = 15  # maximum supported chunk length in latents
HISTORY_LATENTS = 3
ANCHOR_GAP_FRAMES = 80  # the anchor keeps [0, 1/24) s; the history starts (1 + 80) / 24 s later
VIDEO_CTX_LATENTS = 6  # 2 s of left context when the source window is encoded and when a chunk is decoded
AUDIO_CTX_LATENTS = 50
REF_SLOT_SECONDS = 1.0  # reference k sits at -k seconds (image mode)
REFERENCE_TIME_STRIDE = 20.0
LORA_LAYERS = 1076
LORA_METADATA = {
    "reference_layout": "neg_k_seconds_slot_embedding",
    "cross_rope_stride": "20.0",
}
VIDEO_FIXED_PROMPT = "Replace the characters in <Video 1> with <Picture 1>."
SCENE_T = 0.4  # hard cut: ffmpeg scene score above this
STALE_CHUNKS = 15  # an anchor is kept at most 30 s
NAME = "s"  # prefix of the keyframe folders: anchors/d<NAME>_f<frame>
VLM_SERVED_NAME = "vlm"

# Model files inside --models (the LTX-2.5 release layout)
DEV_TRANSFORMER = "LTX-2.5/diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors"
TEXT_ENCODER = "LTX-2.5/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
VIDEO_VAE_CONV = "LTX-2.5/vae/ltx-2.5-video-vae-conv-bf16.safetensors"  # video VAE: encoder + convolutional decoder (deterministic)
AUDIO_VAE = "LTX-2.5/vae/ltx-2.5-audio-vae-bf16.safetensors"


def log(*parts: object) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def run_cmd(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def count_frames(path: Path) -> int:
    out = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                          "stream=nb_read_packets", "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
    return int(out.stdout.strip())


def video_size(path: Path) -> tuple[int, int]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
    w, h = out.stdout.strip().split(",")[:2]
    return int(w), int(h)


# ======================================================================================================================
# 1. Additions to ltx-core (applied at run time; the cloned LTX-2 code is not modified)
#    Adds optional cross-modal time RoPE fields ("cross_time_positions" and "cross_rope_group_offsets") to
#    LatentState / Modality so cross-attention RoPE uses explicit per-token time coordinates when present.
# ======================================================================================================================
_PATCHED = False


def patch_ltx() -> None:
    global _PATCHED
    if _PATCHED:
        return
    import dataclasses

    import torch

    import ltx_core.components.noisers  # noqa: F401  (imported so that the rebinding below reaches it)
    import ltx_core.conditioning.types.reference_video_cond  # noqa: F401
    import ltx_core.model.transformer.model  # noqa: F401
    import ltx_core.model.transformer.modality as modality_mod
    import ltx_core.model.transformer.transformer_args as targs
    import ltx_core.tools  # noqa: F401
    import ltx_core.types as types_mod
    from ltx_core.model.transformer.rope import generate_freq_grid_np, generate_freq_grid_pytorch

    old_state, old_modality = types_mod.LatentState, modality_mod.Modality
    if "cross_time_positions" in {f.name for f in dataclasses.fields(old_state)}:
        _PATCHED = True
        return

    @dataclass(frozen=True)
    class LatentState(old_state):
        cross_time_positions: torch.Tensor | None = None
        cross_rope_group_offsets: torch.Tensor | None = None

        def clone(self) -> "LatentState":
            base = old_state.clone(self)
            return LatentState(**{f.name: getattr(base, f.name) for f in dataclasses.fields(old_state)},
                               cross_time_positions=None if self.cross_time_positions is None else self.cross_time_positions.clone(),
                               cross_rope_group_offsets=None if self.cross_rope_group_offsets is None else self.cross_rope_group_offsets.clone())

    @dataclass(frozen=True)
    class Modality(old_modality):
        cross_time_positions: torch.Tensor | None = None  # (B, T, 2) time bounds used by the cross-modal RoPE
        cross_rope_group_offsets: torch.Tensor | None = None  # (B, T) phase offset of the cross-modal RoPE

    LatentState.__name__ = LatentState.__qualname__ = "LatentState"
    Modality.__name__ = Modality.__qualname__ = "Modality"
    for mod in list(sys.modules.values()):
        name = getattr(mod, "__name__", "") or ""
        if not (name.startswith("ltx_core") or name.startswith("ltx_pipelines")):
            continue
        if getattr(mod, "LatentState", None) is old_state:
            mod.LatentState = LatentState
        if getattr(mod, "Modality", None) is old_modality:
            mod.Modality = Modality

    def cross_phase(pe, offsets, *, theta, dim, num_attention_heads, max_pos, double_precision=False):
        cos_freq, sin_freq = pe
        generator = generate_freq_grid_np if double_precision else generate_freq_grid_pytorch
        omega = (generator(theta, 1, dim) * (2.0 / max_pos)).to(device=offsets.device, dtype=offsets.dtype)
        if cos_freq.ndim == 4:
            delta = offsets.to(dtype=omega.dtype).unsqueeze(-1).unsqueeze(-1) * omega.view(1, 1, num_attention_heads, -1)
            delta = delta.transpose(1, 2)
        else:
            delta = (offsets.to(dtype=omega.dtype).unsqueeze(-1) * omega.view(1, 1, -1)).repeat_interleave(2, -1)
        cos_delta, sin_delta = delta.float().cos(), delta.float().sin()
        cos_base, sin_base = cos_freq.float(), sin_freq.float()
        return ((cos_base * cos_delta - sin_base * sin_delta).to(dtype=cos_freq.dtype),
                (sin_base * cos_delta + cos_base * sin_delta).to(dtype=sin_freq.dtype))

    def prepare(self, modality, cross_modality=None):
        transformer_args = self.simple_preprocessor.prepare(modality)
        if cross_modality is None:
            return transformer_args
        if cross_modality.sigma.numel() > 1:
            if cross_modality.sigma.shape[0] != modality.timesteps.shape[0]:
                raise ValueError("Cross modality sigma must have the same batch size as the modality")
            if cross_modality.sigma.ndim != 1:
                raise ValueError("Cross modality sigma must be a 1D tensor")
        cross_positions = modality.positions[:, 0:1, :]
        if getattr(modality, "cross_time_positions", None) is not None:
            cross_positions = modality.cross_time_positions.unsqueeze(1)
        cross_pe = self.simple_preprocessor._prepare_positional_embeddings(
            positions=cross_positions,
            inner_dim=self.audio_cross_attention_dim,
            max_pos=[self.cross_pe_max_pos],
            use_middle_indices_grid=True,
            num_attention_heads=self.simple_preprocessor.num_attention_heads,
            x_dtype=modality.latent.dtype,
        )
        if getattr(modality, "cross_rope_group_offsets", None) is not None:
            cross_pe = cross_phase(
                cross_pe, modality.cross_rope_group_offsets,
                theta=self.simple_preprocessor.positional_embedding_theta, dim=self.audio_cross_attention_dim,
                num_attention_heads=self.simple_preprocessor.num_attention_heads, max_pos=self.cross_pe_max_pos,
                double_precision=self.simple_preprocessor.double_precision_rope,
            )
        cross_scale_shift_timestep, cross_gate_timestep = self._prepare_cross_attention_timestep(
            modality_timesteps=modality.timesteps,
            cross_modality_sigma=cross_modality.sigma,
            timestep_scale_multiplier=self.simple_preprocessor.timestep_scale_multiplier,
            batch_size=transformer_args.x.shape[0],
            hidden_dtype=modality.latent.dtype,
        )
        return replace(transformer_args, cross_positional_embeddings=cross_pe,
                       cross_scale_shift_timestep=cross_scale_shift_timestep, cross_gate_timestep=cross_gate_timestep)

    targs.MultiModalTransformerArgsPreprocessor.prepare = prepare
    _PATCHED = True


# ======================================================================================================================
# 2. Models
# ======================================================================================================================
def _builder(path, configurator, sd_ops, module_ops=()):
    from ltx_core.loader.single_gpu_model_builder import SingleGPUModelBuilder

    return SingleGPUModelBuilder(model_path=path, model_class_configurator=configurator, model_sd_ops=sd_ops, module_ops=module_ops)


def check_lora(path: Path) -> None:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        meta = handle.metadata() or {}
    bad = {k: meta.get(k) for k, v in LORA_METADATA.items() if meta.get(k) != v}
    if bad:
        raise SystemExit(f"{path}: not the released DaCapo LoRA (metadata {bad})")


def load_transformer_with_lora(models: Path, lora: Path, device, image_mode: bool):
    """dev transformer + the LoRA merged into the weights (W += B @ A, alpha = rank, strength 1; int8 A/B are stored as
    qweight * scale per row). Image mode also attaches the reference slot embedding stored in the same file."""
    import torch
    from safetensors.torch import load_file

    from ltx_core.model.transformer.model_configurator import LTXV_MODEL_COMFY_RENAMING_MAP, LTXModelConfigurator

    check_lora(lora)
    patch_ltx()
    transformer = _builder(str(models / DEV_TRANSFORMER), LTXModelConfigurator, LTXV_MODEL_COMFY_RENAMING_MAP).build(
        device=device, dtype=torch.bfloat16)
    state = load_file(str(lora))
    n = 0
    for key in [k for k in state if k.endswith(".lora_A.weight") or k.endswith(".lora_A.qweight")]:
        stem = key.rsplit(".lora_A.", 1)[0]
        if key.endswith(".qweight"):
            a = state[stem + ".lora_A.qweight"].to(device).float() * state[stem + ".lora_A.scale"].to(device).float()
            b = state[stem + ".lora_B.qweight"].to(device).float() * state[stem + ".lora_B.scale"].to(device).float()
        else:
            a, b = state[key].to(device).float(), state[stem + ".lora_B.weight"].to(device).float()
        layer = transformer.get_submodule(stem.removeprefix("diffusion_model."))
        layer.weight.data = (layer.weight.data.float() + b @ a).to(layer.weight.dtype)
        n += 1
        del a, b
    if n != LORA_LAYERS and not _os.environ.get("DACAPO_ANY_LAYERS"):  # optional: allow LoRA files with a different number of layers
        raise SystemExit(f"{lora}: merged {n} layers, expected {LORA_LAYERS}")
    log(f"LoRA merged into {n} layers ({'image' if image_mode else 'video'} mode)")
    slot = SlotEmbedding.from_state(state) if image_mode else None
    if image_mode and slot is None:
        raise SystemExit(f"{lora}: image mode needs the reference slot embedding")
    transformer.eval()
    return transformer.to(device), slot


class SlotEmbedding:
    """Learned per-reference embedding added to the reference latents in image mode: features
    [s, sin(s f), cos(s f)] with s = slot / 16 -> Linear -> SiLU -> Linear -> 128 channels."""

    PREFIXES = ("diffusion_model.reference_slot_embedding.", "reference_slot_embedding.")

    def __init__(self, net, frequencies):
        self.net, self.frequencies = net, frequencies

    @classmethod
    def from_state(cls, state):
        import torch
        from torch import nn

        keys = {}
        for k, v in state.items():
            for prefix in cls.PREFIXES:
                if k.startswith(prefix):
                    keys[k[len(prefix):]] = v
        if not keys:
            return None
        hidden, in_dim = keys["net.0.weight"].shape
        nf = (in_dim - 1) // 2
        net = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, keys["net.2.weight"].shape[0]))
        net.load_state_dict({k[len("net."):]: v.float() for k, v in keys.items() if k.startswith("net.")})
        frequencies = keys["frequencies"].float() if "frequencies" in keys else math.pi * 2.0 ** torch.arange(nf, dtype=torch.float32)
        return cls(net, frequencies)

    def __call__(self, slot_id: int, device):
        import torch

        net = self.net.to(device)
        weight = net[0].weight
        scaled = torch.tensor(float(slot_id) / 16.0, device=weight.device, dtype=torch.float32)
        phases = scaled * self.frequencies.to(weight.device)
        features = torch.cat((scaled.reshape(1), torch.sin(phases), torch.cos(phases))).to(weight.dtype)
        return net(features)


def load_video_encoder(path: Path, device):
    import torch

    from ltx_core.model.video_vae import VAE_ENCODER_COMFY_KEYS_FILTER, VideoEncoderConfigurator

    return _builder(str(path), VideoEncoderConfigurator, VAE_ENCODER_COMFY_KEYS_FILTER).build(device=device, dtype=torch.bfloat16)


def encode_prompts(models: Path, prompts: list[str], device) -> list[tuple]:
    """Text encoder + embeddings processor -> (video context, audio context) of every prompt."""
    import torch

    from ltx_core.text_encoders.gemma import (
        EMBEDDINGS_PROCESSOR_KEY_OPS,
        EmbeddingsProcessorConfigurator,
        GemmaTextEncoderConfigurator,
        get_gemma_ops,
    )
    from ltx_core.text_encoders.gemma.gemma_assets import resolve_gemma_weight_paths

    te_path = str(models / TEXT_ENCODER)
    sd_ops, module_ops = get_gemma_ops(te_path)
    with torch.no_grad():
        text_encoder = _builder(tuple(resolve_gemma_weight_paths(te_path)), GemmaTextEncoderConfigurator.with_gemma_model_path(te_path),
                                sd_ops, module_ops).build(device=device, dtype=torch.bfloat16)
        processor = _builder((str(models / DEV_TRANSFORMER), te_path), EmbeddingsProcessorConfigurator.with_gemma_model_path(te_path),
                             EMBEDDINGS_PROCESSOR_KEY_OPS).build(device=device, dtype=torch.bfloat16)
        out = []
        for prompt in prompts:
            hs, mask = text_encoder.encode([prompt])[0]
            enc = processor.process_hidden_states(hs, mask)
            out.append((enc.video_encoding.to(device, torch.bfloat16), enc.audio_encoding.to(device, torch.bfloat16)))
        del text_encoder, processor
    torch.cuda.empty_cache()
    return out


def batch_ctx(ctx):
    v, a = ctx
    return (v.unsqueeze(0) if v.ndim == 2 else v), (a.unsqueeze(0) if a.ndim == 2 else a)


# ======================================================================================================================
# 3. Shared latent-state helpers (token layout of the targets, references, anchor and history)
# ======================================================================================================================
def video_tools(frames: int, height_lat: int, width_lat: int):
    from ltx_core.components.patchifiers import VideoLatentPatchifier
    from ltx_core.tools import VideoLatentTools
    from ltx_core.types import VIDEO_SCALE_FACTORS, VideoLatentShape

    return VideoLatentTools(patchifier=VideoLatentPatchifier(patch_size=1),
                            target_shape=VideoLatentShape(batch=1, channels=128, frames=frames, height=height_lat, width=width_lat),
                            fps=FPS, scale_factors=VIDEO_SCALE_FACTORS, causal_fix=True)


def audio_tools(frames: int):
    from ltx_core.components.patchifiers import AudioPatchifier
    from ltx_core.tools import AudioLatentTools
    from ltx_core.types import AudioLatentShape

    return AudioLatentTools(patchifier=AudioPatchifier(patch_size=1),
                            target_shape=AudioLatentShape(batch=1, channels=8, frames=frames, mel_bins=16))


def with_cross_time(state):
    import torch

    return replace(state, cross_time_positions=state.positions[:, 0],
                   cross_rope_group_offsets=torch.zeros_like(state.positions[:, 0, :, 0]))


def append_clean(state, tokens, positions, local_time, is_video):
    """Append clean tokens (references, anchor, history) with denoise mask 0."""
    import torch

    batch, count, _ = tokens.shape
    keyframes_mask = None
    if is_video and state.keyframes_mask is not None:
        keyframes_mask = torch.cat([state.keyframes_mask, torch.zeros(batch, count, 1, device=state.keyframes_mask.device,
                                                                       dtype=state.keyframes_mask.dtype)], dim=1)
    return replace(
        state,
        latent=torch.cat([state.latent, torch.zeros_like(tokens)], dim=1),
        denoise_mask=torch.cat([state.denoise_mask, torch.zeros(batch, count, 1, dtype=tokens.dtype, device=tokens.device)], dim=1),
        clean_latent=torch.cat([state.clean_latent, tokens], dim=1),
        positions=torch.cat([state.positions, positions], dim=2),
        keyframes_mask=keyframes_mask,
        cross_time_positions=torch.cat([state.cross_time_positions, local_time], dim=1),
        cross_rope_group_offsets=torch.cat([state.cross_rope_group_offsets, torch.zeros_like(local_time[..., 0])], dim=1),
    )


def slice_state(state, start, count):
    end = start + count
    return replace(
        state, latent=state.latent[:, start:end], denoise_mask=state.denoise_mask[:, start:end],
        clean_latent=state.clean_latent[:, start:end], positions=state.positions[:, :, start:end], attention_mask=None,
        keyframes_mask=None if state.keyframes_mask is None else state.keyframes_mask[:, start:end],
        cross_time_positions=None, cross_rope_group_offsets=None, frozen=False,
    )


def to_modality(state, context, sigma, hist_slice=None, hist_sigma=0.0):
    import torch

    patch_ltx()
    if state.frozen:
        sigma = torch.zeros_like(sigma)
    timesteps = state.denoise_mask * sigma
    if hist_slice is not None and hist_sigma > 0:
        timesteps = timesteps.clone()
        timesteps[:, hist_slice] = hist_sigma
    import ltx_core.model.transformer.modality as modality_mod

    return modality_mod.Modality(
        enabled=True, latent=state.latent, sigma=sigma, timesteps=timesteps, positions=state.positions, context=context,
        context_mask=None, keyframes_mask=state.keyframes_mask, cross_time_positions=state.cross_time_positions,
        cross_rope_group_offsets=state.cross_rope_group_offsets,
    )


def blend(denoised, denoise_mask, clean_latent):
    return (denoised * denoise_mask + clean_latent.float() * (1 - denoise_mask)).to(denoised.dtype)


# ======================================================================================================================
# 4. Image mode: edit the chosen frames
# ======================================================================================================================
def _keyframe_clip(picture: Path, clip: Path) -> None:
    """Wrap the keyframe as a lossless one-frame clip so it goes through the same video read path."""
    run_cmd(["ffmpeg", "-nostdin", "-v", "error", "-y", "-loop", "1", "-i", picture, "-frames:v", "1", "-r", "24",
             "-c:v", "ffv1", "-pix_fmt", "yuv444p", "-f", "mov", clip], timeout=60)


def _read_rgb(path: Path, max_frames=None):
    import av
    import numpy as np
    import torch

    with av.open(str(path)) as container:
        frames = []
        for frame in container.decode(video=0):
            if max_frames is not None and len(frames) >= max_frames:
                break
            frames.append(frame.to_ndarray(format="rgb24"))
    return torch.from_numpy(np.stack(frames, axis=0)).float().div(255.0).permute(0, 3, 1, 2)  # [F, C, H, W] in [0, 1]


def _open_srgb(path: Path):
    from PIL import Image, ImageCms, ImageOps

    with Image.open(path) as raw:
        img = ImageOps.exif_transpose(raw)
    icc = img.info.get("icc_profile")
    if icc is not None:
        return ImageCms.profileToProfile(img, ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.createProfile("sRGB"), outputMode="RGB")
    return img.convert("RGB")


def edit_frames(models: Path, lora: Path, keys: list[Path], prompts: list[str], refs: list[Path], out_dir: Path, seed: int = 1) -> list[tuple[Path, Path]]:
    """Edit every keyframe (same size as the video) with the reference pictures (slots 1..N).
    Saves denoised anchor latents (`anchor_kXX.pt`) for direct handover to video synthesis and decodes
    preview pictures (`anchor_kXX.png`) for visual inspection. Returns [(png_path, latent_path), ...]."""
    import torch
    from PIL import Image
    from torchvision.transforms import functional as TF  # noqa: N812

    from ltx_core.components.diffusion_steps import EulerDiffusionStep
    from ltx_core.components.guiders import MultiModalGuider, MultiModalGuiderParams
    from ltx_core.components.noisers import GaussianNoiser
    from ltx_core.model.transformer.model import X0Model
    from ltx_core.model.video_vae import DimensionSizeConfig, TileSizeConfig, VideoDecoderConfigurator, video_decoder_sd_ops_for_checkpoint
    from ltx_core.conditioning.types.reference_video_cond import VideoConditionByReferenceLatent

    patch_ltx()
    device = torch.device("cuda", torch.cuda.current_device())
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "keyframes").mkdir(exist_ok=True)
    width, height = Image.open(keys[0]).size
    for k in keys:
        if Image.open(k).size != (width, height):
            raise SystemExit(f"{k}: all keyframes must have the size of the video")
    vae_path = models / VIDEO_VAE_CONV

    contexts = encode_prompts(models, prompts, device)

    # conditioning media: references at their own size (one frame each), the keyframe through the one-frame clip
    encoder = load_video_encoder(vae_path, torch.device("cpu"))
    encoder.to(device)
    with torch.inference_mode():
        ref_latents = []
        for r in refs:
            image = TF.to_tensor(_open_srgb(r))
            if image.shape[-2] % 32 or image.shape[-1] % 32:
                raise SystemExit(f"{r}: the reference picture must have sides that are multiples of 32")
            pixels = (image.clamp(0, 1) * 2.0 - 1.0).unsqueeze(1).unsqueeze(0)
            ref_latents.append(encoder(pixels.to(device=device, dtype=torch.bfloat16)).cpu())
        key_latents = []
        for i, key in enumerate(keys):
            clip = out_dir / "keyframes" / f"k{i:02d}.mov"
            _keyframe_clip(key, clip)
            video = _read_rgb(clip, max_frames=1)  # [1, 3, H, W]
            video = video.permute(1, 0, 2, 3).unsqueeze(0)  # [1, 3, 1, H, W]
            key_latents.append(encoder.tiled_encode((video * 2.0 - 1.0).to(device=device, dtype=torch.bfloat16), TileSizeConfig.default()).cpu())
    encoder.to("cpu")
    del encoder
    torch.cuda.empty_cache()

    transformer, slot = load_transformer_with_lora(models, lora, device, image_mode=True)
    x0_model = X0Model(transformer)
    sigmas = torch.tensor(SIGMAS, device=device, dtype=torch.float32)
    tools = video_tools(1, height // 32, width // 32)
    latents_out = []
    with torch.no_grad():
        for i in range(len(keys)):
            state = tools.create_initial_state(device=device, dtype=torch.bfloat16)
            for rid, latent in enumerate(ref_latents, start=1):  # identity references first (slot order), then the source
                latent = latent.to(device, torch.bfloat16)
                latent = latent + slot(rid, device).to(latent.dtype).view(1, -1, 1, 1, 1)
                prev_len, prev_pos = state.latent.shape[1], state.positions
                result = VideoConditionByReferenceLatent(latent=latent, downscale_factor=1, temporal_scale_factor=1, strength=1.0).apply_to(state, tools)
                positions = result.positions.clone()
                positions[:, 0, prev_len:] -= rid * REF_SLOT_SECONDS  # reference k sits at -k seconds; space starts at 0
                shifted = positions[:, 0, prev_len:]  # its cross-modal time is the shifted time, group offset 0
                cross_time = state.cross_time_positions if state.cross_time_positions is not None else prev_pos[:, 0]
                cross_off = state.cross_rope_group_offsets if state.cross_rope_group_offsets is not None else torch.zeros_like(prev_pos[:, 0, :, 0])
                state = replace(result, positions=positions, cross_time_positions=torch.cat([cross_time, shifted], dim=1),
                                cross_rope_group_offsets=torch.cat([cross_off, torch.zeros_like(shifted[..., 0])], dim=1))
            latent = key_latents[i].to(device, torch.bfloat16)
            prev_len, prev_pos = state.latent.shape[1], state.positions
            result = VideoConditionByReferenceLatent(latent=latent, downscale_factor=1, temporal_scale_factor=1, strength=1.0).apply_to(state, tools)
            positions = result.positions.clone()
            positions[:, 2, prev_len:] += SOURCE_SPATIAL_OFFSET
            result = replace(result, positions=positions)
            local = result.positions[:, :, prev_len:]
            cross_time = state.cross_time_positions if state.cross_time_positions is not None else prev_pos[:, 0]
            cross_off = state.cross_rope_group_offsets if state.cross_rope_group_offsets is not None else torch.zeros_like(prev_pos[:, 0, :, 0])
            state = replace(result, cross_time_positions=torch.cat([cross_time, local[:, 0]], dim=1),
                            cross_rope_group_offsets=torch.cat([cross_off, torch.zeros_like(local[:, 0, :, 0])], dim=1))
            clean = state
            state = GaussianNoiser(generator=torch.Generator(device=device).manual_seed(seed))(state, noise_scale=1.0)
            v_ctx, _ = batch_ctx(contexts[i])
            guider = MultiModalGuider(MultiModalGuiderParams(cfg_scale=1.0, stg_scale=0.0, stg_blocks=None, rescale_scale=0.0, modality_scale=1.0))
            stepper = EulerDiffusionStep()
            for step, sigma in enumerate(sigmas[:-1]):
                video = to_modality(state, v_ctx, sigma.unsqueeze(0))
                pos_video, _ = x0_model(video=video, audio=None, perturbations=None)
                denoised = guider.calculate(pos_video, 0.0, 0.0, 0.0)
                denoised = blend(denoised, state.denoise_mask, clean.clean_latent)
                state = replace(state, latent=stepper.step(video.latent, denoised, sigmas, step))
            n_tok = tools.patchifier.get_token_count(tools.target_shape)
            latents_out.append(tools.patchifier.unpatchify(state.latent[:, :n_tok], output_shape=tools.target_shape).to(torch.bfloat16).cpu())
            log(f"edited keyframe {i + 1}/{len(keys)}")
    del transformer, x0_model
    torch.cuda.empty_cache()
    torch.save({i: lat for i, lat in enumerate(latents_out)}, out_dir / "latents.pt")
    lat_paths = []
    for i, lat in enumerate(latents_out):
        lp = out_dir / f"anchor_k{i:02d}.pt"
        torch.save(lat, lp)
        lat_paths.append(lp)

    # Decode preview PNGs with the convolutional decoder (for visual inspection only; synthesis uses the latents directly)
    decoder = _builder(str(vae_path), VideoDecoderConfigurator, video_decoder_sd_ops_for_checkpoint(str(vae_path), diffusion_vae=False)).build(
        device=torch.device("cpu"), dtype=torch.bfloat16)
    decoder.requires_grad_(False)
    decoder.to(device)
    tiling = TileSizeConfig(height=DimensionSizeConfig(tile_size=384, overlap=192), width=DimensionSizeConfig(tile_size=384, overlap=192),
                            frames=DimensionSizeConfig(tile_size=48, overlap=24))
    out = []
    with torch.no_grad():
        for i, latent in enumerate(latents_out):
            latent = latent.to(device, torch.bfloat16)
            decoded = torch.cat(list(decoder.tiled_decode(latent, tiling_config=tiling)), dim=2)
            decoded = ((decoded + 1.0) / 2.0).clamp(0.0, 1.0)[0].float().cpu()
            picture = decoded[:, 0].clamp(0, 1)
            path = out_dir / f"anchor_k{i:02d}.png"
            Image.fromarray((picture.permute(1, 2, 0).numpy() * 255).round().astype("uint8")).save(path)
            out.append((path, lat_paths[i]))
    decoder.to("cpu")
    del decoder
    torch.cuda.empty_cache()
    return out


# ======================================================================================================================
# 5. Video mode: chunked autoregressive generation
# ======================================================================================================================
def _start_frame(i: int) -> int:
    return 0 if i == 0 else 8 * i - 7


def _audio_boundary(frame: int) -> int:
    return 0 if frame <= 0 else math.floor(25.0 * frame / 24.0 + 1.25)


@dataclass(frozen=True)
class ChunkPlan:
    total_latents: int
    lengths: tuple[int, ...]
    history_latents: int = HISTORY_LATENTS

    def __post_init__(self):
        if sum(self.lengths) != self.total_latents - 1:
            raise ValueError(f"chunk lengths {self.lengths} sum to {sum(self.lengths)}, need {self.total_latents - 1}")
        if min(self.lengths) < 1 or max(self.lengths) > CHUNK_LATENTS_LIMIT or self.lengths[0] < max(FIRST_CHUNK_MIN, self.history_latents):
            raise ValueError(f"chunk lengths {self.lengths} outside supported range [1, {CHUNK_LATENTS_LIMIT}]")

    @property
    def count(self) -> int:
        return len(self.lengths)

    def video(self, k):
        start = 1 + sum(self.lengths[:k])
        return start, start + self.lengths[k]

    def history(self, k):
        if k == 0:
            return 0, 1
        start = self.video(k)[0]
        return start - self.history_latents, start

    def _audio_range(self, v0, v1, total_audio):
        start = 0 if v0 <= 1 else min(_audio_boundary(_start_frame(v0)), total_audio)
        end = total_audio if v1 >= self.total_latents else min(_audio_boundary(_start_frame(v1)), total_audio)
        return start, end

    def audio(self, k, total_audio):
        return self._audio_range(*self.video(k), total_audio)

    def history_audio(self, k, total_audio):
        return self._audio_range(*self.history(k), total_audio)

    def origin_seconds(self, k):
        start = self.video(k)[0]
        if start == 1:
            return 0.0
        history = 0 if k == 0 else self.history_latents
        return (_start_frame(start - history) - 1 - ANCHOR_GAP_FRAMES) / FPS


class SourceVideo:
    """Video latents of a global latent range [a, b), encoded from a window with VIDEO_CTX_LATENTS of left context."""

    def __init__(self, path: Path, vae: Path, device, total_frames: int):
        import av

        self.path, self.device, self.total_frames = str(path), device, total_frames
        self.total_latents = (total_frames - 1) // 8 + 1
        with av.open(self.path) as c:
            s = c.streams.video[0]
            self.height, self.width = int(s.height), int(s.width)
        if self.height % 32 or self.width % 32:
            raise SystemExit(f"{path}: {self.width}x{self.height} is not a multiple of 32")
        self.vae = load_video_encoder(vae, device)

    def _frames(self, start, end):
        import av
        import numpy as np
        import torch

        with av.open(self.path) as c:
            stream = c.streams.video[0]
            stream.thread_type = "AUTO"
            fps = float(stream.average_rate or stream.base_rate or 24)
            tb = float(stream.time_base)
            t0 = stream.start_time or 0
            c.seek(int(round(start / fps / tb)) + t0, stream=stream, backward=True, any_frame=False)
            buf = []
            for frame in c.decode(video=0):
                idx = int(round((frame.pts - t0) * tb * fps))
                if idx < start:
                    continue
                if idx > end:
                    break
                buf.append(frame.to_ndarray(format="rgb24"))
        if len(buf) != end - start + 1:
            raise RuntimeError(f"read {len(buf)} frames for [{start}, {end}]")
        video = torch.from_numpy(np.stack(buf, axis=0)).to(self.device).float().div(255.0)
        return video.permute(0, 3, 1, 2).contiguous()

    def latents(self, a, b):
        import torch

        origin = max(0, a - VIDEO_CTX_LATENTS)
        s, e = 8 * origin, 8 * (b - 1)
        frames = self._frames(s, e)
        clip = ((frames.clamp(0, 1) - 0.5) / 0.5).permute(1, 0, 2, 3).contiguous()  # [C, F, H, W] in [-1, 1]
        with torch.inference_mode():
            z = self.vae(clip.unsqueeze(0).to(dtype=torch.bfloat16))[0]
        return z[:, a - origin:b - origin].contiguous()


def load_wav(path: Path):
    """Audio file -> (float32 tensor [channels, samples] in [-1, 1], sample rate), decoded with PyAV."""
    import av
    import numpy as np
    import torch

    with av.open(str(path)) as c:
        stream = c.streams.audio[0]
        channels, planar, rate = stream.channels, stream.format.is_planar, stream.rate
        x = np.concatenate([f.to_ndarray() for f in c.decode(audio=0)], axis=1)
    if not planar:
        x = x.reshape(-1, channels).T
    x = np.ascontiguousarray(x)
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    elif x.dtype == np.int32:
        x = x.astype(np.float32) / 2147483648.0
    else:
        x = x.astype(np.float32)
    return torch.from_numpy(x), int(rate)


class SourceAudio:
    """Source audio latents of a global latent range [a, b), encoded from a window with AUDIO_CTX_LATENTS of left context."""

    def __init__(self, path: Path, vae: Path, device):
        import torch
        import torchaudio

        from ltx_core.model.audio_vae import AUDIO_VAE_ENCODER_COMFY_KEYS_FILTER, AudioEncoderConfigurator, AudioProcessor

        self.device = device
        waveform, self.sr = load_wav(path)
        self.waveform = waveform
        self.n_samples = int(waveform.shape[-1])
        self.encoder = _builder(str(vae), AudioEncoderConfigurator, AUDIO_VAE_ENCODER_COMFY_KEYS_FILTER).build(device=device, dtype=torch.float32)
        self.processor = AudioProcessor(target_sample_rate=self.encoder.sample_rate, mel_bins=self.encoder.mel_bins,
                                        mel_hop_length=self.encoder.mel_hop_length, n_fft=self.encoder.n_fft).to(device)
        hop, dst = int(self.encoder.mel_hop_length), int(self.encoder.sample_rate)
        if (hop * 4 * self.sr) % dst:
            raise SystemExit(f"audio sample rate {self.sr} not supported (use 48 kHz)")
        self.samples_per_latent = hop * 4 * self.sr // dst
        m = int(torchaudio.functional.resample(waveform[:1], self.sr, dst).shape[-1]) // hop + 1
        for _ in range(2):
            m = (m - 1) // 2 + 1
        self.total_latents = m

    def latents(self, a, b):
        import torch

        from ltx_core.types import Audio

        if b == a:
            return torch.empty(8, 0, 16, dtype=torch.float32, device=self.device)
        s = max(0, a - AUDIO_CTX_LATENTS)
        window = self.waveform[:, s * self.samples_per_latent:min(self.n_samples, b * self.samples_per_latent)]
        wave = window.to(device=self.device, dtype=torch.float32).unsqueeze(0)
        if wave.shape[1] == 1:
            wave = wave.repeat(1, 2, 1)
        elif wave.shape[1] > 2:
            wave = wave.mean(dim=1, keepdim=True).repeat(1, 2, 1)
        with torch.inference_mode():
            mel = self.processor.waveform_to_mel(Audio(waveform=wave, sampling_rate=self.sr)).to(dtype=torch.float32)
            encoded = self.encoder(mel)[0]
        out = encoded[:, a - s:a - s + (b - a)]
        if out.shape != (8, b - a, 16):
            raise RuntimeError(f"audio window encode {tuple(out.shape)} for [{a}, {b})")
        return out.contiguous().to(dtype=torch.float32)


class ChunkDecoder:
    """Decode chunk latents with VIDEO_CTX_LATENTS of left context (the convolutional decoder), keep the new frames."""

    def __init__(self, vae: Path, device):
        import torch

        from ltx_core.allocator_trim_strategy import AllocatorTrimStrategy
        from ltx_core.loader.registry import ModelRegistry
        from ltx_core.model.video_vae.transformer import DiffVAEMode
        from ltx_pipelines.utils.blocks import VideoDecoder

        self.device = device
        self.block = VideoDecoder(str(vae), dtype=torch.bfloat16, device=device, registry=ModelRegistry(cache_weights=False, cache_models=True),
                                  alloc_trim_strategy=AllocatorTrimStrategy.DEFER, diffvae_optimization=DiffVAEMode.CHUNKED_EAGER)
        self.vae = None
        self.buf, self.buf_start, self.next = None, 0, 0

    def _decode(self, latent):
        import torch

        from ltx_core.model.video_vae import AUTO_TILING
        from ltx_core.model.video_vae.transformer import DiffVAEMode
        from ltx_core.types import VideoPixelShape
        from ltx_pipelines.utils.helpers import ensure_tiling_config, tiling_scale_factors_for_vae

        t = int(latent.shape[2])
        num_frames, height, width = (t - 1) * 8 + 1, int(latent.shape[-2]) * 32, int(latent.shape[-1]) * 32
        tiling = ensure_tiling_config(AUTO_TILING, scale_factors=tiling_scale_factors_for_vae(self.block.checkpoint_path),
                                      vae_checkpoint_path=self.block.checkpoint_path,
                                      video_shape=VideoPixelShape(batch=1, frames=num_frames, height=height, width=width, fps=FPS),
                                      diffvae_optimization=DiffVAEMode.CHUNKED_EAGER, device=self.device)
        generator = torch.Generator(device=self.device).manual_seed(0)
        with torch.inference_mode():
            if self.vae is None:
                self.vae = self.block._prepared_builder().build(device=self.device, dtype=torch.bfloat16).eval()
            chunks = list(self.vae.decode_video(latent.to(device=self.device, dtype=torch.bfloat16), tiling, generator))
        video = torch.cat(chunks, dim=0)
        if video.shape[0] != num_frames:
            raise RuntimeError(f"decoded {video.shape[0]} frames, expected {num_frames}")
        return video

    def push(self, latents, start):
        import torch

        n = int(latents.shape[1])
        if (self.buf is None and start != 0) or (self.buf is not None and start != self.next):
            raise RuntimeError(f"decode out of order: start {start}, expected {self.next}")
        a, b = start, start + n
        c = max(0, a - VIDEO_CTX_LATENTS)
        new = latents.to(device=self.device, dtype=torch.bfloat16)
        window = new if c == a else torch.cat([self.buf[:, c - self.buf_start:a - self.buf_start], new], dim=1)
        video = self._decode(window.unsqueeze(0).contiguous())
        idx = []
        for t in range(a, b):
            j = t - c
            idx.extend([0] if j == 0 else range(8 * (j - 1) + 1, 8 * j + 1))
        kept = video[idx].detach().to(dtype=torch.float32).clamp(0, 1).mul(255).to(torch.uint8).cpu().numpy()
        buf = new if self.buf is None else torch.cat([self.buf, new], dim=1)
        buf_start = a if self.buf is None else self.buf_start
        if buf.shape[1] > VIDEO_CTX_LATENTS:
            drop = int(buf.shape[1]) - VIDEO_CTX_LATENTS
            buf, buf_start = buf[:, drop:].contiguous(), buf_start + drop
        self.buf, self.buf_start, self.next = buf, buf_start, b
        return kept


class Mp4Writer:
    def __init__(self, path: Path, width: int, height: int):
        self.proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                                      "-r", "24", "-i", "pipe:0", "-an", "-c:v", "libx264", "-crf", "19", "-preset", "veryfast",
                                      "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_range", "mpeg", "-r", "24", str(path)],
                                     stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frames):
        import numpy as np

        self.proc.stdin.write(np.ascontiguousarray(frames).tobytes())

    def close(self):
        self.proc.stdin.close()
        err = self.proc.stderr.read()
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg: {err.decode('utf-8', 'replace')[:2000]}")


def generate_video(models: Path, lora: Path, plan_dir: Path, out_dir: Path, deterministic: bool = False) -> Path:
    """Video mode over the chunk plan in plan_dir (written by `assemble`): source.mp4 / source_audio.wav (with the
    pseudo first frame), plan.json, anchors.pt (one latent per chunk), vprompts/k<e>.txt. Writes out_dir/ar_output.mp4.
    Uses 4-step ancestral Euler by default; pass deterministic=True for deterministic 4-step Euler (eta=0)."""
    import torch

    from ltx_core.components.diffusion_steps import EulerAncestralDiffusionStep, EulerDiffusionStep
    from ltx_core.components.guiders import MultiModalGuider, MultiModalGuiderParams
    from ltx_core.components.noisers import GaussianNoiser
    from ltx_core.model.transformer.model import X0Model
    from ltx_core.utils import to_denoised
    from ltx_pipelines.distilled import ANCESTRAL_ETA, ANCESTRAL_NOISE_SEED_OFFSET, ANCESTRAL_S_NOISE

    patch_ltx()
    device = torch.device("cuda", torch.cuda.current_device())
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_json = json.loads((plan_dir / "plan.json").read_text(encoding="utf-8"))
    source, source_wav = plan_dir / "source.mp4", plan_dir / "source_audio.wav"
    n_frames = count_frames(source)
    f_used = 8 * ((n_frames - 1) // 8) + 1
    total_latents = (f_used - 1) // 8 + 1
    plan = ChunkPlan(total_latents, tuple(plan_json["lengths"]))
    edit_map = [int(x) for x in plan_json["prompt_of_chunk"]]

    # text: the fixed prompt (chunks that do not start at an edited frame) and the prompt of every edited frame
    vprompts = [(plan_dir / "vprompts" / f"k{e:02d}.txt").read_text(encoding="utf-8") for e in range(len(plan_json["edits"]))]
    contexts = [batch_ctx(c) for c in encode_prompts(models, [VIDEO_FIXED_PROMPT] + vprompts, device)]

    src_video = SourceVideo(source, models / VIDEO_VAE_CONV, device, f_used)
    src_audio = SourceAudio(source_wav, models / AUDIO_VAE, device)
    height, width = src_video.height // 32, src_video.width // 32
    total_audio = src_audio.total_latents
    anchors = {int(k): v.to(device=device, dtype=torch.bfloat16) for k, v in torch.load(plan_dir / "anchors.pt").items()}
    if sorted(anchors) != list(range(plan.count)):
        raise SystemExit(f"anchors.pt has chunks {sorted(anchors)}, the plan has {plan.count}")

    transformer, _ = load_transformer_with_lora(models, lora, device, image_mode=False)
    x0_model = X0Model(transformer)
    tools_full = video_tools(total_latents, height, width)
    tpl = tools_full.tokens_per_latent_frame
    a_tools_full = audio_tools(total_audio)
    sigmas = torch.tensor(SIGMAS, device=device, dtype=torch.float32)
    stepper = EulerDiffusionStep() if deterministic else EulerAncestralDiffusionStep(eta=float(ANCESTRAL_ETA), s_noise=ANCESTRAL_S_NOISE)
    guider_params = MultiModalGuiderParams(cfg_scale=1.0, stg_scale=0.0, modality_scale=1.0)

    history_tokens = tools_full.patchifier.patchify(anchors[0])
    anchor_tokens = history_tokens.clone()
    decoder = ChunkDecoder(models / VIDEO_VAE_CONV, device)
    writer = None
    video_only = out_dir / "ar_output.videoonly.mp4"
    gen_buf, traj_hist, traj_prev = None, None, None
    log(f"generating {plan.count} chunks ({'deterministic Euler' if deterministic else 'ancestral Euler'}), {total_latents} latents ({f_used} frames), {src_video.width}x{src_video.height}")
    t_start = time.time()
    with torch.inference_mode():
        for k in range(plan.count):
            v0, v1 = plan.video(k)
            n_k = v1 - v0
            if k >= 1:
                anchor_tokens = tools_full.patchifier.patchify(anchors[k])
            a0, a1 = plan.audio(k, total_audio)
            tools_win = video_tools(n_k, height, width)
            # ---- video tokens: [target | anchor (k >= 1) | history | source]
            full = tools_full.create_initial_state(device=device, dtype=torch.bfloat16)
            anchor_pos = full.positions[:, :, :tpl].clone()
            shifted = full.positions.clone()
            shifted[:, 0] -= plan.origin_seconds(k)
            full = replace(full, positions=shifted)
            h0, h1 = plan.history(k)
            state = with_cross_time(slice_state(full, v0 * tpl, n_k * tpl))
            if k >= 1:
                state = append_clean(state, anchor_tokens, anchor_pos, anchor_pos[:, 0], True)
            hist_pos = full.positions[:, :, h0 * tpl:h1 * tpl]
            state = append_clean(state, history_tokens, hist_pos, hist_pos[:, 0], True)
            src_tokens = tools_full.patchifier.patchify(src_video.latents(v0, v1).unsqueeze(0).to(device, torch.bfloat16))
            src_pos = slice_state(full, v0 * tpl, n_k * tpl).positions.clone()
            src_pos[:, 2] += SOURCE_SPATIAL_OFFSET
            state = append_clean(state, src_tokens, src_pos, src_pos[:, 0], True)
            # ---- audio tokens: the source audio of the chunk (frozen) and of its history
            full_a = a_tools_full.create_initial_state(device=device, dtype=torch.bfloat16)
            shifted_a = full_a.positions.clone()
            shifted_a[:, 0] -= plan.origin_seconds(k)
            full_a = replace(full_a, positions=shifted_a)
            a_state = with_cross_time(slice_state(full_a, a0, a1 - a0))
            a_tok = a_tools_full.patchifier.patchify(src_audio.latents(a0, a1).unsqueeze(0).to(device, torch.bfloat16))
            a_state = replace(a_state, latent=a_tok, clean_latent=a_tok, denoise_mask=torch.zeros_like(a_state.denoise_mask), frozen=True)
            if k >= 1:
                ha0, ha1 = plan.history_audio(k, total_audio)
                h_tok = a_tools_full.patchifier.patchify(src_audio.latents(ha0, ha1).unsqueeze(0).to(device, torch.bfloat16))
                hp = full_a.positions[:, :, ha0:ha1]
                a_state = append_clean(a_state, h_tok, hp, hp[:, 0], False)
            hist_slice = None
            if k >= 1:
                lo = n_k * tpl + tpl
                hist_slice = slice(lo, lo + int(history_tokens.shape[1]))
            v_clean, a_clean = state, a_state
            noiser = GaussianNoiser(generator=torch.Generator(device=device).manual_seed(42 + k))
            state, a_state = noiser(state, noise_scale=1.0), noiser(a_state, noise_scale=1.0)
            e = edit_map[k]
            v_ctx, a_ctx = contexts[0] if e < 0 else contexts[1 + e]
            # ---- 4 denoising steps; the history of step i = the previous chunk after its step i (sigma_{i+1})
            step_gen = torch.Generator(device=device).manual_seed(42 + k + ANCESTRAL_NOISE_SEED_OFFSET)
            traj_log = []
            for i, sigma in enumerate(sigmas[:-1]):
                hist_sigma = 0.0
                if hist_slice is not None:
                    lat = state.latent.clone()
                    lat[:, hist_slice] = traj_hist[i].to(lat.dtype)
                    state = replace(state, latent=lat)
                    hist_sigma = float(sigmas[i + 1])
                video = to_modality(state, v_ctx, sigma.unsqueeze(0), hist_slice, hist_sigma)
                audio = to_modality(a_state, a_ctx, sigma.unsqueeze(0))
                vx, ax = x0_model.velocity_model(video=video, audio=audio, perturbations=None)
                den_v = MultiModalGuider(guider_params).calculate(to_denoised(video.latent, vx, video.timesteps), 0.0, 0.0, 0.0)
                den_a = MultiModalGuider(guider_params).calculate(to_denoised(audio.latent, ax, audio.timesteps), 0.0, 0.0, 0.0)
                den_v = blend(den_v, state.denoise_mask, v_clean.clean_latent)
                den_a = blend(den_a, a_state.denoise_mask, a_clean.clean_latent)
                if sigmas[i + 1] == 0:
                    state = replace(state, latent=den_v.to(video.latent.dtype))
                    a_state = replace(a_state, latent=den_a.to(audio.latent.dtype))
                else:
                    stepped = []
                    for mod, den, st, cl in ((video, den_v, state, v_clean), (audio, den_a, a_state, a_clean)):
                        if deterministic:
                            x_next = stepper.step(mod.latent.float(), den, sigmas, i)
                        else:
                            noise = torch.randn(mod.latent.shape, generator=step_gen, dtype=mod.latent.dtype, device=mod.latent.device)
                            x_next = stepper.step(sample=mod.latent.float(), denoised_sample=den, sigmas=sigmas, step_index=i, noise=noise)
                        stepped.append(replace(st, latent=blend(x_next, st.denoise_mask, cl.clean_latent).to(mod.latent.dtype)))
                    state, a_state = stepped
                traj_log.append(state.latent[:, :n_k * tpl].detach().clone())
            gen = state.latent[:, :n_k * tpl]
            hv = gen if k == 0 or gen_buf is None else torch.cat([gen_buf, gen], dim=1)
            gen_buf = hv[:, -max(HISTORY_LATENTS, 8) * tpl:]
            history_tokens = hv[:, -HISTORY_LATENTS * tpl:]
            traj_hist = [(x if traj_prev is None else torch.cat([traj_prev, x], dim=1))[:, -HISTORY_LATENTS * tpl:] for x in traj_log]
            traj_prev = gen_buf
            # ---- decode the chunk (chunk 0 also carries latent 0 = the first anchor)
            chunk_lat = tools_win.patchifier.unpatchify(gen, output_shape=tools_win.target_shape)[0]
            pushed = torch.cat([anchors[0][0], chunk_lat], dim=1) if k == 0 else chunk_lat
            frames = decoder.push(pushed, 0 if k == 0 else v0)
            if writer is None:
                writer = Mp4Writer(video_only, int(frames.shape[2]), int(frames.shape[1]))
            writer.write(frames)
            del state, a_state, gen, video, audio
            torch.cuda.empty_cache()
            log(f"chunk {k + 1}/{plan.count} done ({n_k} latents)")
    writer.close()
    out = out_dir / "ar_output.mp4"
    run_cmd(["ffmpeg", "-y", "-v", "error", "-i", video_only, "-i", source_wav, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", out])
    log(f"video mode done in {time.time() - t_start:.0f} s: {out}")
    return out


# ======================================================================================================================
# 6. Preparation, chunk plan, anchors, finish
# ======================================================================================================================
def auto_dims(w: int, h: int, target: int = 1_000_000, step: int = 32) -> tuple[int, int]:
    ar, best = w / h, None
    for hh in range(step * 8, 4096, step):
        ww = round(hh * ar / step) * step
        if ww < step * 8:
            continue
        cost = abs(math.log(ww * hh / target)) + abs(math.log((ww / hh) / ar))
        if best is None or cost < best[0]:
            best = (cost, ww, hh)
    return best[1], best[2]


def prep_source(inp: Path, work: Path, start: float = 0.0, duration: float | None = None, dims: str | None = None) -> None:
    """WORK/full/source.mp4 (24 fps, about 1 MP, sides multiples of 32) + source_audio.wav (48 kHz stereo), then the
    pseudo first frame: source_pf.mp4 / source_audio_pf.wav with frame 0 (and 1/24 s of audio) copied once in front."""
    d = work / "full"
    d.mkdir(parents=True, exist_ok=True)
    w, h = video_size(inp)
    W, H = (map(int, dims.lower().split("x")) if dims else auto_dims(w, h))
    W, H = int(W), int(H)
    if W % 32 or H % 32:
        raise SystemExit(f"--dims {W}x{H}: sides must be multiples of 32")
    cut = ["-ss", str(start)] + (["-t", str(duration)] if duration else [])
    run_cmd(["ffmpeg", "-v", "error", "-y", *cut, "-i", inp, "-vf", f"fps=24,scale={W}:{H}:flags=lanczos", "-c:v", "libx264", "-crf", "14",
             "-pix_fmt", "yuv420p", "-an", d / "source.mp4"])
    run_cmd(["ffmpeg", "-v", "error", "-y", *cut, "-i", inp, "-vn", "-ac", "2", "-ar", "48000", d / "source_audio.wav"])
    run_cmd(["ffmpeg", "-v", "error", "-y", "-i", d / "source.mp4", "-vf", "loop=loop=1:size=1:start=0,setpts=N/24/TB", "-r", "24",
             "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-an", d / "source_pf.mp4"])
    run_cmd(["ffmpeg", "-v", "error", "-y", "-i", d / "source_audio.wav", "-af", "asetpts=PTS-STARTPTS", "-t", "0.041667", d / "_head.wav"])
    run_cmd(["ffmpeg", "-v", "error", "-y", "-i", d / "_head.wav", "-i", d / "source_audio.wav", "-filter_complex", "[0:a][1:a]concat=n=2:v=0:a=1",
             d / "source_audio_pf.wav"])
    log(f"source {w}x{h} -> {W}x{H}, 24 fps, {count_frames(d / 'source.mp4')} frames (+1 pseudo first frame)")


def assemble(work: Path, cuts: list[tuple[int, int, Path, Path | None]]) -> Path:
    """Chunk plan of the whole video from the cut points (LATENT, FRAME, PREVIEW_PNG, DIRECT_LATENT_OR_NONE).
    LATENT is the first latent of the chunk in pseudo-first-frame numbering (0 for the first). Edited anchors copy their
    denoised latents directly into plan_dir/latents/ for direct handover without pixel re-encoding."""
    out = work / "full_pf"
    for sub in ("image", "latents", "vprompts"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy(work / "full/source_pf.mp4", out / "source.mp4")
    shutil.copy(work / "full/source_audio_pf.wav", out / "source_audio.wav")
    frames = count_frames(out / "source.mp4")
    latents = (8 * ((frames - 1) // 8) + 1 - 1) // 8 + 1
    cuts = sorted(cuts)
    if cuts[0][0] != 0:
        raise SystemExit("the first cut must be latent 0")
    kf = json.loads((work / "edit_frames/kf_plan.json").read_text(encoding="utf-8"))
    if kf.get("rule") == "full":
        # full rule: chunk lengths and the anchor of every chunk come from the keyframe plan; a planned keyframe that was not
        # edited (no prompt) leaves its chunks on the previous anchor with the fixed prompt
        lengths = list(kf["lengths"])
        if sum(lengths) != latents - 1 or lengths[0] < FIRST_CHUNK_MIN:
            raise SystemExit(f"bad chunk plan {lengths} for {latents} latents")
        cut_of_frame = {f: i for i, (_, f, _, _) in enumerate(cuts)}
        anchor_of_chunk, prompt_of_chunk, current, seen = [], [], 0, set()
        for k, e in enumerate(kf["anchor_of_chunk"]):
            c = cut_of_frame.get(kf["edits"][e])
            if c is not None:
                current = c
            anchor_of_chunk.append(current)
            prompt_of_chunk.append(c if c is not None and e not in seen else -1)
            seen.add(e)
    else:
        starts = sorted({u for u, _, _, _ in cuts if u > 0})
        bounds = [1] + starts + [latents]
        lengths, chunk_starts = [], []
        for a, b in zip(bounds[:-1], bounds[1:]):
            s = a
            while s < b:
                n = min(CHUNK_LATENTS, b - s)
                lengths.append(n)
                chunk_starts.append(s)
                s += n
        if sum(lengths) != latents - 1 or lengths[0] < FIRST_CHUNK_MIN:
            raise SystemExit(f"bad chunk plan {lengths} for {latents} latents")
        cut_index = {u: i for i, (u, _, _, _) in enumerate(cuts)}
        anchor_of_chunk, prompt_of_chunk, current = [], [], 0
        for k, s in enumerate(chunk_starts):
            e = 0 if k == 0 else cut_index.get(s)
            if e is not None:
                current = e
            anchor_of_chunk.append(current)
            prompt_of_chunk.append(e if e is not None else -1)
    for i, (_, frame, picture, lat_path) in enumerate(cuts):
        shutil.copy(picture, out / "image" / f"edit_k{i:02d}.png")
        dst_lat = out / "latents" / f"edit_k{i:02d}.pt"
        if lat_path is not None and lat_path.is_file():
            shutil.copy(lat_path, dst_lat)
        elif dst_lat.exists():
            dst_lat.unlink()
        shutil.copy(work / "anchors" / f"d{NAME}_f{frame}" / "vprompts" / "k00.txt", out / "vprompts" / f"k{i:02d}.txt")
    (out / "plan.json").write_text(json.dumps({"lengths": lengths, "edits": [f for _, f, _, _ in cuts], "anchor_of_chunk": anchor_of_chunk,
                                               "prompt_of_chunk": prompt_of_chunk}), encoding="utf-8")
    log(f"{frames} frames -> {latents} latents; {len(lengths)} chunks {lengths}; anchors {anchor_of_chunk}")
    return out


def encode_anchors(models: Path, plan_dir: Path) -> None:
    """Build plan_dir/anchors.pt {k: latent}. Edited anchors reuse their denoised latents directly from
    plan_dir/latents/edit_kXX.pt without pixel-space re-encoding; only unedited source fallback frames (if any) are
    encoded with the video VAE."""
    import numpy as np
    import torch
    from PIL import Image

    plan = json.loads((plan_dir / "plan.json").read_text(encoding="utf-8"))
    per_edit = {}
    need_encode = []
    for e in range(len(plan["edits"])):
        lat_file = plan_dir / "latents" / f"edit_k{e:02d}.pt"
        if lat_file.is_file():
            per_edit[e] = torch.load(lat_file, map_location="cpu").to(torch.bfloat16)
        else:
            need_encode.append(e)
    if need_encode:
        device = torch.device("cuda", torch.cuda.current_device())
        vae = load_video_encoder(models / VIDEO_VAE_CONV, device)
        with torch.inference_mode():
            for e in need_encode:
                im = np.asarray(Image.open(plan_dir / "image" / f"edit_k{e:02d}.png").convert("RGB"), dtype=np.float32) / 255.0
                x = (torch.from_numpy(im).permute(2, 0, 1) * 2 - 1).unsqueeze(0).unsqueeze(2).to(device, torch.bfloat16)
                per_edit[e] = vae(x).cpu()
        del vae
        torch.cuda.empty_cache()
    torch.save({k: per_edit[e] for k, e in enumerate(plan["anchor_of_chunk"])}, plan_dir / "anchors.pt")


def finish(ar_output: Path, final: Path) -> None:
    """Drop the pseudo first frame and the first 1/24 s of audio."""
    run_cmd(["ffmpeg", "-v", "error", "-y", "-i", ar_output, "-vf", "trim=start_frame=1,setpts=PTS-STARTPTS", "-af",
             "atrim=start=0.041667,asetpts=PTS-STARTPTS", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-c:a", "aac",
             "-b:a", "192k", final])


# ======================================================================================================================
# 7. Vision-language model steps (OpenAI-compatible server via vLLM; picture is provided before text)
# ======================================================================================================================
def _jpeg_url(image, quality=92) -> str:
    b = io.BytesIO()
    image.convert("RGB").save(b, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def vlm_chat(url: str, images: list, text: str, max_tokens: int, top_k: int | None = 64, quality: int = 92, retries: int = 4) -> str:
    import requests

    content = [{"type": "image_url", "image_url": {"url": _jpeg_url(im, quality)}} for im in images] + [{"type": "text", "text": text}]
    body = {"model": VLM_SERVED_NAME, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 1.0, "top_p": 0.95}
    if top_k is not None:
        body["top_k"] = top_k
    if os.environ.get("DACAPO_VLM_EXTRA_BODY"):  # other VLMs, for example {"chat_template_kwargs": {"reasoning_effort": "off"}}
        body.update(json.loads(os.environ["DACAPO_VLM_EXTRA_BODY"]))
    err = None
    for _ in range(retries):
        try:
            r = requests.post(url.rstrip("/") + "/v1/chat/completions", timeout=600, json=body)
            return (r.json()["choices"][0]["message"]["content"] or "").strip()
        except Exception as ex:  # noqa: BLE001
            err = ex
    raise RuntimeError(f"VLM request failed: {err}")


def select_edit_frames(work: Path, target: str, url: str) -> list[int]:
    """Greedy choice of the anchor updates. Outside the pseudo first frame the video is cut into fixed 2 s chunks (48 frames);
    chunk k covers source frames 48k .. 48k+47 and its last frame 48k+47 is compared with the current keyframe (the last
    edited frame). The chunk's last frame is edited (and becomes the anchor from this chunk on) when any of these holds:
      1. the target is shown better than in the current keyframe: sharper, more of the body or more body parts visible, or
         the face is visible now and was not (also when the current keyframe has no target); one VLM judgement;
      2. a hard cut inside the chunk (ffmpeg scene score > SCENE_T between the previous chunk's last frame and this one);
      3. the current anchor has been used for 30 s (STALE_CHUNKS chunks).
    The first chunk is always edited. Writes WORK/edit_frames/kf_plan.json; returns the source frames to edit."""
    import av
    import numpy as np
    from PIL import Image

    src, out = work / "full/source.mp4", work / "edit_frames"
    (out / "kf").mkdir(parents=True, exist_ok=True)
    n = count_frames(src)
    latents = n // 8 + 1  # pseudo-first-frame source has n + 1 frames
    chunks = (latents - 1) // 6
    # Note: candidate frame index per 2 s chunk (e.g., chunk start 48*k vs. chunk end 48*k+47) and
    # target-absent anchor policy are freely configurable below.
    frames = [48 * k + 47 for k in range(chunks)]
    meta = out / "scene.txt"
    run_cmd(["ffmpeg", "-v", "error", "-i", src, "-vf", f"scale=192:-2,select='gte(scene,0)',metadata=print:file={meta}", "-f", "null", "-"])
    sc = np.array([float(x) for x in re.findall(r"lavfi.scene_score=([0-9.]+)", meta.read_text())])
    sc = np.concatenate([[0.0], sc[1:]]) if len(sc) == n else np.concatenate([[0.0], sc])
    if len(sc) != n:
        raise RuntimeError(f"scene scores {len(sc)} != {n} frames")
    np.save(out / "scene.npy", sc)
    need, got = set(frames), 0
    with av.open(str(src)) as c:
        for i, fr in enumerate(c.decode(video=0)):
            if i in need:
                fr.to_image().save(out / "kf" / f"f{i}.jpg", quality=92)
                got += 1
            if i > frames[-1]:
                break
    if got != len(frames):
        raise RuntimeError(f"read {got} of {len(frames)} chunk frames")
    question = (f"The target character is: {target}.\n"
                "The first image is the current keyframe A, and the second image is the new frame B.\n"
                "Judge whether the target character is shown better in B than in A: sharper, larger visible body area or more visible body parts, "
                "or their face is visible in B while not visible in A. "
                "If the target is absent in A and present in B, answer 1; if the target is absent in B or both are roughly similar, answer 0.\n"
                "Output a single line of JSON only: {\"better\": 0 or 1}")

    def ask(fa, fb):
        ims = [Image.open(out / "kf" / f"f{fa}.jpg"), Image.open(out / "kf" / f"f{fb}.jpg")]
        err = None
        for _ in range(4):
            try:
                t = vlm_chat(url, ims, question, 40, top_k=None, quality=90, retries=1)
                return int(json.loads(t[t.find("{"): t.rfind("}") + 1])["better"])
            except Exception as ex:  # noqa: BLE001
                err = ex
        raise RuntimeError(err)

    def better(fa, fb):
        v = ask(fa, fb)
        return v == 1, [v]

    plan, edits, last, cur = [], [frames[0]], 0, frames[0]
    for k, f in enumerate(frames):
        row = {"k": k, "frame": f, "anchor_before": cur, "cut": False, "stale": False, "better": False, "edit": k == 0}
        if k > 0:
            a = frames[k - 1] + 1
            row["scene_max"] = round(float(sc[a:f + 1].max()), 3)
            row["cut"] = row["scene_max"] > SCENE_T
            row["stale"] = k - last >= STALE_CHUNKS
            if not (row["cut"] or row["stale"]):
                row["better"], row["vote"] = better(cur, f)
            row["edit"] = row["cut"] or row["stale"] or row["better"]
            if row["edit"]:
                edits.append(f)
                last, cur = k, f
        plan.append(row)
    (out / "kf_plan.json").write_text(json.dumps({"N": n, "chunks": chunks, "scene_t": SCENE_T, "stale_chunks": STALE_CHUNKS, "edits": edits,
                                                  "rows": plan}, ensure_ascii=False, indent=1))
    why = {r["frame"]: "+".join(x for x in ("cut", "better", "stale") if r[x]) or "first" for r in plan if r["edit"]}
    log(f"{chunks} chunks, {len(edits)} edited frames: " + " ".join(f"{f}({why[f]})" for f in edits))
    return edits


STALE_SECONDS = 30  # full rule: an anchor is reused at most 30 s within one shot
DECIDER_PY = Path(__file__).resolve().parent / "kf_decider.py"


def _pf_to_src(p: int) -> int:
    """Pseudo-first-frame numbering -> source frame (pseudo frame 0 and frame 1 are both source frame 0)."""
    return max(p - 1, 0)


def select_edit_frames_full(work: Path, target: str, url: str, decider_python: str) -> list[int]:
    """Full keyframe rule (replaces the simplified greedy 2 s rule of the paper version).
    1. The pseudo first frame (source frame 0) is always the first keyframe (edited if the target is in it).
    2. Decision segments from kf_decider.py (dynanchor/chunk_decider.py rules unchanged): hard cut, scene drift, a new person
       entering, at most 15 latents. Each segment is played as 2 s chunks (6 latents); its last chunk takes the remainder, so
       chunks are shorter only at shot changes / entering people / segment ends.
    3. Anchor (chunk_decider rule): a segment's keyframe (first frame of its last shot) is compared with the current anchor's
       keyframe only (32x18 thumbnail correlation over the background, people masked): same shot (>= 0.5) -> reuse, otherwise
       edit it. A new edit is forced when the previous segment ended with a new person entering, and after STALE_SECONDS (30 s).
       Entering = person boxes (yolo26n), not faces (one person turning round is not a new person).
    4. Keeping an anchor 30 s requires that the person can be recognized on it. While the current anchor does not
       show the target recognizably (VLM: face features visible; majority of 3), every latent's first frame is checked and the first
       frame on which the target can be recognized becomes the new anchor from its chunk on. A new edit (rule 3) also takes the
       first recognizable frame of its chunk (after the cut) instead of an unrecognizable first frame.
    Writes WORK/edit_frames/kf_plan.json (chunk lengths, anchor of every chunk, edits in source frames); returns the source frames."""
    import av
    import numpy as np
    from PIL import Image

    out = work / "edit_frames"
    (out / "kf").mkdir(parents=True, exist_ok=True)
    dec_json = out / "decider.json"
    if not dec_json.is_file():
        run_cmd([decider_python, str(DECIDER_PY), str(work / "full/source_pf.mp4"), str(dec_json)])
    dec = json.loads(dec_json.read_text())
    thumbs = {int(k): np.asarray(v, dtype=np.float32) for k, v in dec["thumbs"].items()}
    seg_len, seg_why, seg_cand = dec["lengths"], dec["reasons"], dec["cands"]
    same = float(dec["same_corr"])

    # chunks: every segment as 6-latent chunks, the remainder last
    chunks = []  # (start latent, length, segment index, first chunk of the segment, key frame in pf numbering)
    pos = 1
    for s, (L, cand) in enumerate(zip(seg_len, seg_cand)):
        off = 0
        while off < L:
            n = min(CHUNK_LATENTS, L - off)
            chunks.append((pos + off, n, s, off == 0, cand if off == 0 else 8 * (pos + off) - 7))
            off += n
        pos += L

    W, H = dec["size"]
    boxes = {int(k): [[b[0] / W, b[1] / H, b[2] / W, b[3] / H] for b in v] for k, v in dec["persons"].items()}
    cx, cy = (np.arange(32 * 18) % 32 + 0.5) / 32, (np.arange(32 * 18) // 32 + 0.5) / 18

    def bg(f):
        m = np.ones(32 * 18, bool)
        for x0, y0, x1, y1 in boxes.get(f, []):
            m &= ~((cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1))
        return m

    def corr(a, b, after_cut):
        """Thumbnail correlation over the background of both frames (people masked, as in kf_decider.py). With too little
        background left: right after a hard cut the whole frame is compared; inside one shot it counts as the same shot
        (kf_decider.py does not judge drift either, for example in a handheld selfie)."""
        m = bg(a) & bg(b)
        if m.mean() < float(dec["bg_min"]):
            if not after_cut:
                return 1.0
            m = np.ones(32 * 18, bool)
        x, y = thumbs[a][m], thumbs[b][m]
        x, y = (x - x.mean()) / (x.std() + 1e-6), (y - y.mean()) / (y.std() + 1e-6)
        return float(x @ y) / len(x)
    # pictures of the frames the VLM may look at: pseudo frame 0 (= source frame 0), every latent's first frame, segment keyframes
    latent_firsts = [8 * j - 7 for j in range(1, int(dec["latents"]))]
    need = sorted({_pf_to_src(p) for p in latent_firsts + list(seg_cand)} | {0})
    with av.open(str(work / "full/source.mp4")) as c:
        want = set(need)
        for i, fr in enumerate(c.decode(video=0)):
            if i in want and not (out / "kf" / f"f{i}.jpg").is_file():
                fr.to_image().save(out / "kf" / f"f{i}.jpg", quality=92)
            if i >= need[-1]:
                break
    question = (f"The target character is: {target}.\n"
                "Can the target's face be seen in this image clearly enough to recognize the person by their facial features "
                "(face turned toward the camera at least partly, eyes, nose and mouth visible, not hidden by hair, hands or objects, "
                "not too small or blurred)? If the target is not in the image, answer 0.\n"
                "Output a single line of JSON only: {\"recognizable\": 0 or 1}")
    rec_cache: dict[int, bool] = {}

    def _vote(f):
        im = Image.open(out / "kf" / f"f{f}.jpg")
        for _try in range(4):
            try:
                t = vlm_chat(url, [im], question, 40, retries=1)
                return int(json.loads(t[t.find("{"): t.rfind("}") + 1])["recognizable"]) == 1
            except Exception:  # noqa: BLE001
                continue
        return None

    def recognizable(pfs):
        """VLM: is the target recognizable by the face in each frame (majority of 3); frames are judged in parallel."""
        todo = sorted({_pf_to_src(p) for p in pfs} - set(rec_cache))
        if todo:
            with ThreadPoolExecutor(16) as ex:
                votes = list(ex.map(_vote, [f for f in todo for _ in range(3)]))
            for i, f in enumerate(todo):
                v = [x for x in votes[3 * i: 3 * i + 3] if x is not None]
                if not v:
                    raise RuntimeError(f"VLM recognizability check failed for frame {f}")
                rec_cache[f] = sum(v) * 2 > len(v)
        return [rec_cache[_pf_to_src(p)] for p in pfs]

    def chunk_frames(start, n, from_pf):
        """First frame of every latent of the chunk at or after from_pf (pf numbering)."""
        return [p for p in (8 * j - 7 for j in range(start, start + n)) if p >= from_pf]

    def first_recognizable(start, n, from_pf):
        fs = chunk_frames(start, n, from_pf)
        for p, ok in zip(fs, recognizable(fs)):
            if ok:
                return p
        return None

    edits_pf, anchor_of_chunk, rows = [0], [], []
    cur = 0  # current anchor keyframe (pf numbering)
    for ci, (start, n, s, first, key) in enumerate(chunks):
        row = {"chunk": ci, "start_latent": start, "length": n, "segment": s, "key_frame_pf": key, "anchor_before_pf": cur}
        decision, new_key = ("first" if ci == 0 else "reuse"), None
        if ci > 0 and first:
            sim, age = corr(key, cur, seg_why[s - 1] == "cut"), key - cur
            row.update(sim=round(sim, 3), age_s=round(age / FPS, 2), prev_segment_end=seg_why[s - 1])
            if seg_why[s - 1] == "new_person":
                decision = "new:new_person"
            elif sim < same:
                decision = f"new:shot({sim:.2f})"
            elif age >= STALE_SECONDS * FPS:
                decision = "new:stale30s"
            if decision.startswith("new"):
                # keyframe: the first frame of the chunk's last shot, or the first later frame of this chunk on which the
                # target can be recognized
                r = first_recognizable(start, n, key) if not recognizable([key])[0] else key
                new_key = r if r is not None else key
        if ci > 0 and decision == "reuse" and not recognizable([cur])[0]:
            # the anchor is kept 30 s only if the person can be recognized on it; otherwise the first frame of this
            # chunk on which the target can be recognized becomes the new anchor
            r = first_recognizable(start, n, key)
            if r is not None:
                decision, new_key = "new:recognizable", r
        if new_key is not None:
            edits_pf.append(new_key)
            cur = new_key
            row["new_key_pf"] = new_key
        row["anchor_recognizable"] = rec_cache.get(_pf_to_src(cur))
        anchor_of_chunk.append(len(edits_pf) - 1)
        row["decision"] = decision
        rows.append(row)
    edits = [_pf_to_src(p) for p in edits_pf]
    if len(set(edits)) != len(edits):
        raise RuntimeError(f"duplicate keyframes {edits}")
    lengths = [c[1] for c in chunks]
    first_chunk_of_edit = {}
    for ci, e in enumerate(anchor_of_chunk):
        first_chunk_of_edit.setdefault(e, ci)
    edit_u = [chunks[first_chunk_of_edit[e]][0] if e > 0 else 0 for e in range(len(edits))]
    (out / "kf_plan.json").write_text(json.dumps({"rule": "full", "N": count_frames(work / "full/source.mp4"), "edits": edits, "edits_pf": edits_pf,
                                                  "edit_u": edit_u, "lengths": lengths, "anchor_of_chunk": anchor_of_chunk, "cuts_pf": dec["cuts"],
                                                  "segments": {"lengths": seg_len, "reasons": seg_why, "cands_pf": seg_cand}, "rows": rows,
                                                  "recognizable": {str(k): v for k, v in sorted(rec_cache.items())}}, ensure_ascii=False, indent=1))
    why = {edits_pf[0]: "pseudo-first"}
    for r in rows:
        if "new_key_pf" in r:
            why[r["new_key_pf"]] = r["decision"][4:]
    log(f"full rule: {len(seg_len)} segments {seg_len} {seg_why}; {len(lengths)} chunks {lengths}; {len(edits)} edited frames (source): "
        + " ".join(f"{_pf_to_src(p)}({why[p]})" for p in edits_pf))
    return edits


def check_targets(work: Path, frames: list[int], targets: list[tuple[str, Path]], url: str) -> list[int]:
    """For every chosen frame the VLM says, for each target, whether that person is in the picture. Writes
    WORK/anchors/d<NAME>_f<frame>/ (origin.png, ref_<k>.png for the targets present, in target order) and WORK/targets.jsonl.
    Returns the frames without any target (they are not edited: the source frame is the anchor)."""
    from PIL import Image

    rows, negatives = {}, []
    for frame in frames:
        sid = f"d{NAME}_f{frame}"
        anchor = work / "anchors" / sid
        anchor.mkdir(parents=True, exist_ok=True)
        run_cmd(["ffmpeg", "-v", "error", "-y", "-i", work / "full/source.mp4", "-vf", f"select=eq(n\\,{frame})", "-vsync", "0", "-frames:v", "1",
                 anchor / "origin.png"])
        picture = Image.open(anchor / "origin.png").convert("RGB")
        present = []
        for description, reference in targets:
            # judging presence and writing the prompt are two steps; this step only says whether the person is in the
            # picture at all (a back view, a partly visible or out-of-focus foreground person counts); the prompt step handles
            # back views / hidden body parts
            question = (f"Is {description} in this image? Count the person as present if any part of them is visible, whether seen "
                        "from the front, side or back, partly visible, cut off by the frame or out of focus. Answer 0 only if this person "
                        "is not in the image at all. Output a single line of JSON only: {\"present\": 0 or 1}")
            err = None
            for _ in range(4):
                try:
                    t = vlm_chat(url, [picture], question, 40, retries=1)
                    ok = int(json.loads(t[t.find("{"): t.rfind("}") + 1])["present"]) == 1
                    break
                except Exception as ex:  # noqa: BLE001
                    err = ex
            else:
                raise RuntimeError(f"VLM presence check failed: {err}")
            if ok:
                present.append((description, reference))
        log(sid, "targets present:", [Path(r).name for _, r in present] or "none")
        if not present:
            negatives.append(frame)
            rows[sid] = {"id": sid, "n": 0, "neg": True, "descs": [], "refs": [], "dir": str(anchor)}
            continue
        for k, (_, reference) in enumerate(present):
            Image.open(reference).save(anchor / f"ref_{k}.png")
        rows[sid] = {"id": sid, "n": len(present), "descs": [d for d, _ in present], "refs": [str(r) for _, r in present], "dir": str(anchor)}
    (work / "targets.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows.values()), encoding="utf-8")
    return negatives


CAP_REF = ("These images show one character from several views. Describe only the character's appearance in one sentence starting with "
           "\"a\" or \"an\": gender and approximate age, hairstyle and hair color, top, bottom, shoes, accessories, with colors. "
           "Do not describe pose or background.")
CAP_OBS = ("Describe this image as JSON with exactly these keys: \"scene\" (one sentence: setting and shot type; do not mention any person), "
           "\"people\" (a list with one entry for every visible person, ordered left to right; each entry has \"target\" (an integer), \"position\" "
           "(where in the frame), \"appearance\" (gender, approximate age, hairstyle and hair color, clothing with colors, accessories), \"action\" "
           "(pose and action)), \"background\" (background and lighting; do not mention any person). {who} "
           "Describe the appearance of every person, including the targets, exactly as seen. In \"position\" and \"action\", never describe any "
           "person's gender, age, hair, clothing or other appearance, and never use the words he, she, him, her, his, hers, man, woman, men, women, "
           "boy, girl, guy, lady, male or female; when an action involves another person, refer to a person to be replaced as [k] with its number "
           "and to anyone else as \"another person\". Do not mention the numbers anywhere else. If a person to be replaced also appears as "
           "a reflection (in a mirror, window, glass or any other reflective surface), do not list the reflection as a separate person: add to that "
           "person's entry a key \"reflection\" with a short phrase giving only where the reflection is, without any appearance, gender or pronoun "
           "(for example \"also reflected in the mirror on the right\"). Reflections of other people are not listed as separate people "
           "either. Output only JSON.")
CAP_VIS = ("Person {k} in this image ({desc}) will be replaced by another character. Visible appearance of person {k}: \"{src}\". "
           "Full description of the new character: \"{ref}\". Write the new character's appearance as it would be seen in place of person {k}, "
           "in the same style and similar length as the visible appearance above. Describe only what would be visible for that person in this image: "
           "for a back view do not describe the face or facial features; omit body parts and clothing that are hidden or outside the frame. "
           "Do not mention position, pose, action, expression, numbers or any other person. Output only the description on one line.")
CAP_NO_LOWER = (" The lower body of person {k} is not visible in this image: do not mention any trousers, pants, skirt, shorts, socks, shoes, "
                "legs or feet.")
CAP_NO_FACE = " Person {k} is seen from behind: do not mention the face, eyes, glasses, facial hair or any facial feature."
CAP_FACTS = ("For person {k} in this image ({desc}), answer as JSON with two booleans: \"face_visible\" (true if any part of the person's face "
             "is visible to the camera, false if the person is seen from behind or the face is hidden or out of frame) and \"lower_body_visible\" (true "
             "if the person's legs, trousers, skirt or feet below the waist are visible in the frame, false if they are outside the frame or hidden, "
             "e.g. behind a table). Output only JSON.")
CAP_CAT = {"lower": r"\b(barefoot|bare-?foot|bare feet|bare legs|pants|trousers|jeans|shorts|skirts?|leggings|tights|socks|stockings|shoes|sneakers|"
                    r"boots|heels|sandals|loafers|slippers|footwear|feet|foot|legs?|knees?|thighs?|culottes|slacks|joggers|sweatpants)\b",
           "face": r"\b(eyes?|eyebrows?|lips|mouth|nose|beard|mustache|moustache|stubble|freckles|make-?up|glasses|eyeglasses|sunglasses|spectacles|"
                   r"face|facial|smil\w*|cheeks?|goatee|teeth|eyelashes)\b"}
CAP_BACK = re.compile(r"back (is )?(turned )?(to|toward|towards|facing) the (camera|viewer)|from behind|with (their|its) back|facing away|back view|rear view", re.I)
CAP_BAD = re.compile(r"\b(he|she|him|her|his|hers|man|woman|men|women|boy|girl|guy|lady|male|female|gentleman|husband|wife)\b", re.I)


def _flat(x):
    if isinstance(x, dict):
        return ", ".join(f"{v}" for v in x.values() if v and str(v).lower() not in ("none", "n/a"))
    if isinstance(x, list):
        return ", ".join(_flat(v) for v in x)
    return str(x or "").strip()


def _parse_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def _three_sections(o, refs, neg=False, vis=None):
    """Edit prompt with three sections. [k] -> <Person k> in the first section, <Reference k> in the third; the third section is
    the same caption with only the target segments replaced by <Reference k> and the rewritten visible appearance."""
    people = o.get("people") or []
    tags = [p.get("target") if isinstance(p.get("target"), int) else 0 for p in people]
    k_n = len(refs)
    if not neg and sorted(t for t in tags if t) != list(range(1, k_n + 1)):
        return None, "bad_targets"
    scene, bg = _flat(o.get("scene")), _flat(o.get("background"))
    if CAP_BAD.search(scene) or CAP_BAD.search(bg):
        return None, "person_in_scene_bg"
    for p, t in zip(people, tags):
        if CAP_BAD.search(_flat(p.get("action")) or "") or (t and CAP_BAD.search(_flat(p.get("position")) or "")):
            return None, "gender_in_action"
    if not neg:
        tapp = {_flat(p.get("appearance")).rstrip(". ") for p, t in zip(people, tags) if t}
        if any(_flat(p.get("appearance")).rstrip(". ") in tapp for p, t in zip(people, tags) if not t):
            return None, "target_duplicated"

    def fix(s):
        return re.sub(r"\[(\d+)\]", lambda m: f"<Person {int(m.group(1))}>" if (not neg and 1 <= int(m.group(1)) <= k_n) else "another person", s or "")

    if not neg and (vis is None or any(not vis.get(t) for t in tags if t)):
        return None, "vis_missing"
    if not neg:
        norm = lambda x: re.sub(r"[^a-z0-9]+", " ", x.lower()).strip()  # noqa: E731
        if any(norm(vis[t]) == norm(_flat(p.get("appearance"))) for p, t in zip(people, tags) if t):
            return None, "vis_copied_src"

    def cap(third):
        parts = [scene]
        for p, t in zip(people, tags):
            app = _flat(p.get("appearance")).rstrip(". ")
            who = app if (not t or neg) else (f"<Reference {t}>, {vis[t].rstrip('. ')}" if third else f"<Person {t}>, {app}")
            act = fix(_flat(p.get("action"))).rstrip(". ")
            if third:
                act = re.sub(r"<Person (\d+)>", r"<Reference \1>", act)
            refl = fix(_flat(p.get("reflection"))).rstrip(". ") if (t and not neg) else ""
            seg = [x for x in (who, _flat(p.get("position")).rstrip(". "), act, refl) if x]
            parts.append(", ".join(seg) + ".")
        parts.append(bg)
        return " ".join(x for x in parts if x)

    defs = [] if neg else [f"<Person {t}>: {_flat(p.get('appearance')).rstrip('. ')}" for p, t in sorted(zip(people, tags), key=lambda z: z[1]) if t]
    para1 = ((", ".join(defs) + ".\n") if defs else "") + cap(False)
    para2 = ", ".join(f"<Reference {k + 1}>: {r.rstrip('.')}" for k, r in enumerate(refs)) + "."
    return "## Source image\n" + para1 + "\n\n## References\n" + para2 + "\n\n## Edited image\n" + cap(True), "ok"


def write_captions(work: Path, url: str, rounds: int = 3, workers: int = 32) -> list[str]:
    """Edit prompt (anchors/<id>/prompts/k00.txt) and video prompt (anchors/<id>/vprompts/k00.txt = the fixed video prompt +
    the References and Edited image sections) of every frame in WORK/targets.jsonl:
      ref    one-sentence appearance of each reference picture (one description per reference file, used by every frame)
      obs    JSON observation of the boxed frame; vis: the reference character's visible appearance in place of the boxed person;
      fix    rule check of vis (lower body written although not visible; face written for a back view), at most 3 rewrites;
      facts  face / lower body visibility asked on the picture; contradicting vis texts are dropped;
      build  prompt assembly; frames whose prompt could not be built are observed again (at most `rounds` rounds).
    Returns the frame ids without a prompt."""
    from PIL import Image

    C = work / "captions"
    C.mkdir(exist_ok=True)
    pool = ThreadPoolExecutor(workers)
    ask = lambda im, text, mt: vlm_chat(url, [im], text, mt)  # noqa: E731
    rows = [json.loads(l) for l in (work / "targets.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pos = [r for r in rows if not r.get("neg")]
    refs = {}
    for r in pos:
        for k in range(r["n"]):
            t = r["refs"][k]
            if t not in refs:
                refs[t] = pool.submit(ask, Image.open(Path(r["dir"]) / f"ref_{k}.png"), CAP_REF, 160)
    refs = {t: f.result() for t, f in refs.items()}
    (work / "ref.json").write_text(json.dumps(refs, ensure_ascii=False, indent=1), encoding="utf-8")

    todo, status = {r["id"]: r for r in rows}, {}
    for rnd in range(rounds):
        def obs_of(r):
            im = Image.open(Path(r["dir"]) / "origin.png").convert("RGB")
            if r["n"]:
                who = (f"{r['n']} person(s) will be replaced, numbered: " + "; ".join(f"person {k + 1} = {d}" for k, d in enumerate(r["descs"]))
                       + ". Set \"target\" to that person's number and 0 for everyone else; each number is used exactly once.")
            else:
                who = "Nobody will be replaced in this image: set \"target\" to 0 for everyone."
            return _parse_json(ask(im, CAP_OBS.format(who=who), 1400)), im
        obs = dict(zip(todo, pool.map(obs_of, todo.values())))
        jobs = []
        for sid, (o, im) in obs.items():
            if o is None or todo[sid].get("neg"):
                continue
            for p in o.get("people") or []:
                t = p.get("target")
                if isinstance(t, int) and 0 < t <= todo[sid]["n"]:
                    jobs.append((sid, t, im, _flat(p.get("appearance")).rstrip(". "), _flat(p.get("position")) + " " + _flat(p.get("action")),
                                 refs[todo[sid]["refs"][t - 1]], todo[sid]["descs"][t - 1]))

        def vis_of(j):
            sid, k, im, src, posact, ref, desc = j
            text = ask(im, CAP_VIS.format(k=k, desc=desc, src=src, ref=ref), 400)
            for attempt in range(4):
                lower = bool(re.search(CAP_CAT["lower"], text, re.I)) and not re.search(CAP_CAT["lower"], src, re.I)
                face = bool(CAP_BACK.search(posact)) and bool(re.search(CAP_CAT["face"], text, re.I))
                if not (lower or face):
                    break
                if attempt == 3:
                    return None
                extra = (CAP_NO_LOWER if not re.search(CAP_CAT["lower"], src, re.I) else "") + (CAP_NO_FACE if CAP_BACK.search(posact) else "")
                text = ask(im, CAP_VIS.format(k=k, desc=desc, src=src, ref=ref) + extra.format(k=k), 400)
            fact = ask(im, CAP_FACTS.format(k=k, desc=desc), 60)
            fa = re.search(r'"face_visible"\s*:\s*(true|false)', fact)
            lo = re.search(r'"lower_body_visible"\s*:\s*(true|false)', fact)
            if (fa and fa.group(1) == "false" and re.search(CAP_CAT["face"], text, re.I)) or (lo and lo.group(1) == "false" and re.search(CAP_CAT["lower"], text, re.I)):
                return None
            t = text.strip().strip('"').splitlines()[0].strip() if text.strip() else ""
            return t or None
        vis = {}
        for j, t in zip(jobs, pool.map(vis_of, jobs)):
            if t:
                vis.setdefault(j[0], {})[j[1]] = t
        with (C / f"round{rnd}.jsonl").open("w") as f:
            for sid, (o, _) in obs.items():
                f.write(json.dumps({"id": sid, "obs": o, "vis": vis.get(sid)}, ensure_ascii=False) + "\n")
        retry = {}
        for sid, (o, _) in obs.items():
            r = todo[sid]
            if o is None:
                status[sid] = "obs_parse_failed"
                retry[sid] = r
                continue
            text, why = _three_sections(o, [refs[r["refs"][k]] for k in range(r["n"])] if not r.get("neg") else [], neg=bool(r.get("neg")), vis=vis.get(sid))
            status[sid] = why
            if not text:
                retry[sid] = r
                continue
            d = Path(r["dir"])
            (d / "prompts").mkdir(exist_ok=True)
            (d / "vprompts").mkdir(exist_ok=True)
            (d / "prompts/k00.txt").write_text(text)
            (d / "vprompts/k00.txt").write_text(VIDEO_FIXED_PROMPT + "\n\n" + text[text.index("## References"):].strip())
        log(f"captions round {rnd}: {len(todo) - len(retry)}/{len(todo)} prompts written")
        todo = retry
        if not todo:
            break
    (C / "status.json").write_text(json.dumps(status, ensure_ascii=False, indent=1))
    if todo:
        log("no prompt for: " + " ".join(f"{s}({status[s]})" for s in todo))
    return list(todo)


# ======================================================================================================================
# 8. Command line
# ======================================================================================================================
class VLMServer:
    def __init__(self, vllm: str, model_path: str, port: int, log_path: Path):
        self.proc = subprocess.Popen([vllm, "serve", model_path, "--host", "127.0.0.1", "--port", str(port), "--served-model-name", VLM_SERVED_NAME,
                                      "--max-model-len", "8192", "--quantization", "fp8", "--gpu-memory-utilization", "0.85",
                                      "--limit-mm-per-prompt", '{"image": 2}', "--max-num-seqs", "16"]
                                     + os.environ.get("DACAPO_VLM_SERVE_ARGS", "").split(),  # for example --trust-remote-code
                                     stdout=open(log_path, "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        self.url = f"http://127.0.0.1:{port}"
        import requests

        while True:
            if self.proc.poll() is not None:
                raise SystemExit(f"vLLM exited, see {log_path}")
            try:
                if VLM_SERVED_NAME in requests.get(self.url + "/v1/models", timeout=3).text:
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(10)
        log(f"vLLM ready at {self.url}")

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


def _targets_from_args(a) -> list[tuple[str, Path]]:
    if a.targets:
        items = json.loads(Path(a.targets).read_text(encoding="utf-8"))
        return [(d, Path(r).resolve()) for d, r in items]
    return [(a.target, Path(a.ref).resolve())]


def edit_step(a, work: Path) -> list[tuple[int, int, Path, Path | None]]:
    """Edit the frames that have an edit prompt, grouped by the set of references present in the frame; return the cuts."""
    frames = json.loads((work / "edit_frames/kf_plan.json").read_text(encoding="utf-8"))["edits"]
    rows = {json.loads(l)["id"]: json.loads(l) for l in (work / "targets.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    groups: dict[str, list[int]] = {}
    for f in frames:
        r = rows[f"d{NAME}_f{f}"]
        if r.get("neg"):
            continue
        if not (Path(r["dir"]) / "prompts/k00.txt").is_file():
            log(f"frame {f} has no edit prompt: it keeps the previous anchor")
            continue
        groups.setdefault("+".join(r["refs"]), []).append(f)
    edited: dict[int, tuple[Path, Path]] = {}
    for gi, fs in enumerate(groups.values()):
        out = work / "edit" / f"g{gi}"
        done = [(out / f"anchor_k{i:02d}.png", out / f"anchor_k{i:02d}.pt") for i in range(len(fs))]
        if not all(p.is_file() and lp.is_file() for p, lp in done):
            first = Path(rows[f"d{NAME}_f{fs[0]}"]["dir"])
            refs = sorted(first.glob("ref_*.png"), key=lambda p: int(p.stem.split("_")[1]))
            keys = [Path(rows[f"d{NAME}_f{f}"]["dir"]) / "origin.png" for f in fs]
            prompts = [(Path(rows[f"d{NAME}_f{f}"]["dir"]) / "prompts/k00.txt").read_text(encoding="utf-8").strip() for f in fs]
            log(f"editing group {gi}: frames {fs}, {len(refs)} reference(s)")
            done = edit_frames(Path(a.models), Path(a.lora), keys, prompts, refs, out, seed=1)
        edited.update(dict(zip(fs, done)))
    kf = json.loads((work / "edit_frames/kf_plan.json").read_text(encoding="utf-8"))
    cuts: list[tuple[int, int, Path, Path | None]] = []
    for e, f in enumerate(frames):
        u = kf["edit_u"][e] if "edit_u" in kf else (0 if f == 47 else 6 * ((f - 47) // 48) + 1)
        r = rows[f"d{NAME}_f{f}"]
        if r.get("neg"):
            # Target-absent frames can either keep the previous anchor or fall back to the source frame.
            if (Path(r["dir"]) / "vprompts/k00.txt").is_file():
                cuts.append((u, f, Path(r["dir"]) / "origin.png", None))
        elif f in edited:
            png_p, lat_p = edited[f]
            cuts.append((u, f, png_p, lat_p))
    (work / "cuts.json").write_text(json.dumps([[u, f, str(p), str(lp) if lp else ""] for u, f, p, lp in cuts]), encoding="utf-8")
    return cuts


def cmd_run(a) -> None:
    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    (work / "logs").mkdir(exist_ok=True)
    targets = _targets_from_args(a)
    for _, r in targets:
        if not r.is_file():
            raise SystemExit(f"reference picture not found: {r}")
    me = [sys.executable, str(Path(__file__).resolve())]
    common = ["--models", a.models, "--lora", a.lora]

    log("1 prep")
    if not (work / "full/source_pf.mp4").is_file():
        prep_source(Path(a.input), work, a.start, a.duration, a.dims)
    if not (work / "captions/status.json").is_file():
        log("2 vlm up")
        server = VLMServer(a.vllm, a.vlm_model, a.vlm_port, work / "logs/vllm.log")
        try:
            log("3 frames")
            if a.kf_rule == "full":
                frames = select_edit_frames_full(work, a.target, server.url, a.decider_python or sys.executable)
            else:
                frames = select_edit_frames(work, a.target, server.url)
            log("4 targets")
            neg = check_targets(work, frames, targets, server.url)
            log(f"frames without a target: {neg or 'none'}")
            log("5 captions")
            missing = write_captions(work, server.url)
            if missing:
                log(f"frames without a prompt keep the previous anchor: {missing}")
        finally:
            log("6 vlm down")
            server.stop()
    log("7 edit")
    run_cmd(me + ["_edit", "--work", work] + common)
    log("8 assemble")
    cuts = [(u, f, Path(p), Path(lp) if lp else None) for u, f, p, lp in json.loads((work / "cuts.json").read_text(encoding="utf-8"))]
    plan_dir = assemble(work, cuts)
    run_cmd(me + ["_encode_anchors", "--plan-dir", plan_dir] + common)
    log("9 generate")
    env = dict(os.environ)
    if a.cudnn_lib:  # cuDNN >= 9.15 for the video step (the cuDNN 9.10 of torch 2.9.1 needs too much memory for bf16 Conv3d)
        libs = sorted(str(p) for p in Path(a.cudnn_lib).glob("libcudnn*.so.9"))
        env["LD_PRELOAD"] = ":".join(libs + ([env["LD_PRELOAD"]] if env.get("LD_PRELOAD") else []))
    gen_cmd = me + ["_generate", "--plan-dir", plan_dir, "--out", work / "out"] + common
    if a.deterministic:
        gen_cmd.append("--deterministic")
    run_cmd(gen_cmd, env=env)
    log("10 finish")
    finish(work / "out/ar_output.mp4", work / "out/final.mp4")
    log(f"done: {work / 'out/final.mp4'}")


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="the whole pipeline")
    r.add_argument("--input", required=True, help="source video")
    r.add_argument("--ref", help="reference picture of the new character (one character)")
    r.add_argument("--target", required=True, help="description of the character to replace (several characters: describe all of them)")
    r.add_argument("--targets", help="several characters: JSON list [[description, reference picture], ...]; descriptions must exclude each other")
    r.add_argument("--work", required=True, help="work directory (outputs in WORK/out/)")
    r.add_argument("--start", type=float, default=0.0, help="start of the part of the source to use, seconds")
    r.add_argument("--duration", type=float, default=None, help="length of the part of the source to use, seconds")
    r.add_argument("--dims", default=None, help="WxH of the output (multiples of 32); default about 1 MP with the source aspect")
    r.add_argument("--models", required=True, help="directory that contains LTX-2.5/")
    r.add_argument("--lora", required=True, help="the DaCapo LoRA file")
    r.add_argument("--vlm-model", required=True, help="vision-language model directory for vLLM")
    r.add_argument("--vllm", default="vllm", help="vllm executable")
    r.add_argument("--vlm-port", type=int, default=8831)
    r.add_argument("--cudnn-lib", default=None, help="directory with the cuDNN >= 9.15 libraries (see README)")
    r.add_argument("--deterministic", action="store_true", help="use deterministic 4-step Euler (eta=0) instead of default ancestral Euler for video generation")
    r.add_argument("--kf-rule", choices=["full", "simple"], default="full", help="keyframe rule: full (pseudo first frame + chunk_decider rules, default) or simple (paper version: greedy 2 s chunks)")
    r.add_argument("--decider-python", default=None, help="Python with OpenCV and boxmot for kf_decider.py (full rule; install.sh creates envs/decider). Default: this Python")
    for name in ("_edit", "_encode_anchors", "_generate"):
        p = sub.add_parser(name, help="(internal)")
        p.add_argument("--models", required=True)
        p.add_argument("--lora", required=True)
        p.add_argument("--work")
        p.add_argument("--plan-dir")
        p.add_argument("--out")
        p.add_argument("--deterministic", action="store_true")
    a = ap.parse_args()
    if a.cmd == "run":
        if not a.targets and not a.ref:
            ap.error("give --ref (one character) or --targets (several characters)")
        cmd_run(a)
    elif a.cmd == "_edit":
        edit_step(a, Path(a.work))
    elif a.cmd == "_encode_anchors":
        encode_anchors(Path(a.models), Path(a.plan_dir))
    elif a.cmd == "_generate":
        generate_video(Path(a.models), Path(a.lora), Path(a.plan_dir), Path(a.out), deterministic=bool(a.deterministic))


if __name__ == "__main__":
    main()
