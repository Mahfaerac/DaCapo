"""DaCapo on ComfyUI's native LTX-2.5 model.

DaCapo puts extra clean tokens next to the tokens it generates (identity references, the edited anchor, the
history of the previous chunk, the source video) and gives every token its own position and timestep. The native
LTXAV model builds positions from a regular latent grid, so `forward_tokens` swaps the model's input and output
stages for one call and feeds token sequences with explicit positions. Everything else (weights, LoRA patches,
offloading, attention) is ComfyUI's own.
"""
import math
import types

import torch

import comfy.lora
import comfy.model_management
import comfy.utils

FPS = 24.0
VIDEO_SCALE = (8, 32, 32)  # time, height, width
AUDIO_CHANNELS, AUDIO_BINS = 8, 16
LORA_METADATA_KEY = "reference_layout"
SLOT_PREFIX = "diffusion_model.reference_slot_embedding."


# ---------------------------------------------------------------------------------------------------------------------
# Positions (seconds on the time axis, pixels on the spatial axes, [start, end) per token; token order f, h, w)
# ---------------------------------------------------------------------------------------------------------------------
def video_coords(frames, height, width, device, frame0=0):
    """Positions of a latent grid of `frames` x `height` x `width`, whose first latent is latent `frame0` of the video."""
    f = torch.arange(frame0, frame0 + frames, device=device)
    h = torch.arange(height, device=device)
    w = torch.arange(width, device=device)
    grid = torch.stack(torch.meshgrid(f, h, w, indexing="ij"), dim=0).reshape(3, -1)
    coords = torch.stack([grid, grid + 1], dim=-1).float() * torch.tensor(VIDEO_SCALE, device=device, dtype=torch.float32).view(3, 1, 1)
    coords[0] = (coords[0] + 1 - VIDEO_SCALE[0]).clamp(min=0) / FPS
    return coords.unsqueeze(0)


def audio_coords(diffusion_model, start, count, device):
    p = diffusion_model.a_patchifier
    s = p._get_audio_latent_time_in_sec(start, start + count, torch.float32, device)
    e = p._get_audio_latent_time_in_sec(start + 1, start + count + 1, torch.float32, device)
    return torch.stack([s, e], dim=-1).view(1, 1, count, 2)


def video_tokens(latent):
    """[B, C, F, H, W] -> [B, F*H*W, C]"""
    return latent.flatten(2).transpose(1, 2)


def video_latent(tokens, frames, height, width):
    return tokens.transpose(1, 2).reshape(tokens.shape[0], -1, frames, height, width)


def audio_tokens(latent):
    """[B, C, T, F] -> [B, T, C*F]"""
    return latent.permute(0, 2, 1, 3).flatten(2)


# ---------------------------------------------------------------------------------------------------------------------
# LoRA and reference slot embedding
# ---------------------------------------------------------------------------------------------------------------------
class SlotEmbedding(torch.nn.Module):
    """Learned per-reference embedding added to the reference latents in image mode: features
    [s, sin(s f), cos(s f)] with s = slot / 16 -> Linear -> SiLU -> Linear -> 128 channels."""

    def __init__(self, state):
        super().__init__()
        hidden, in_dim = state["net.0.weight"].shape
        self.net = torch.nn.Sequential(torch.nn.Linear(in_dim, hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, state["net.2.weight"].shape[0]))
        self.net.load_state_dict({k[len("net."):]: v.float() for k, v in state.items() if k.startswith("net.")})
        nf = (in_dim - 1) // 2
        freqs = state["frequencies"].float() if "frequencies" in state else math.pi * 2.0 ** torch.arange(nf, dtype=torch.float32)
        self.register_buffer("frequencies", freqs)

    @torch.no_grad()
    def forward(self, slot_id, device):
        self.to(device)
        s = torch.tensor(float(slot_id) / 16.0, device=device, dtype=torch.float32)
        phases = s * self.frequencies
        return self.net(torch.cat((s.reshape(1), torch.sin(phases), torch.cos(phases))))


def load_dacapo_lora(model, path, strength=1.0):
    """Patch the model with the DaCapo LoRA (W += B @ A, alpha = rank) and return (patched model, slot embedding or None).
    int8 files store A and B as qweight * scale per row."""
    sd, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
    if not metadata or LORA_METADATA_KEY not in metadata:
        raise ValueError(f"{path}: not a DaCapo LoRA (no '{LORA_METADATA_KEY}' metadata)")
    slot_state = {k[len(SLOT_PREFIX):]: v for k, v in sd.items() if k.startswith(SLOT_PREFIX)}
    lora = {}
    for key in sd:
        for part in ("lora_A", "lora_B"):
            if key.endswith(f".{part}.qweight"):
                stem = key[:-len(".qweight")]
                lora[stem + ".weight"] = sd[key].float() * sd[stem + ".scale"].float()
            elif key.endswith(f".{part}.weight"):
                lora[key] = sd[key]
    key_map = comfy.lora.model_lora_keys_unet(model.model, {})
    patches = comfy.lora.load_lora(lora, key_map)
    model = model.clone()
    loaded = model.add_patches(patches, strength)
    if len(loaded) * 2 != len(lora):
        raise ValueError(f"{path}: {len(lora) // 2} LoRA layers, {len(loaded)} matched the model")
    return model, (SlotEmbedding(slot_state) if slot_state else None)


# ---------------------------------------------------------------------------------------------------------------------
# Token-level forward
# ---------------------------------------------------------------------------------------------------------------------
def _process_input(self, x, keyframe_idxs, denoise_mask, **kwargs):
    d = kwargs["dacapo"]
    vx = self.patchify_proj(d["v_tokens"])
    if self.keyframes_abs_pos_embedding is not None and d.get("v_keyframe") is not None:
        vx = vx + d["v_keyframe"].unsqueeze(-1).to(vx.dtype) * self.keyframes_abs_pos_embedding.to(device=vx.device, dtype=vx.dtype)
    ax = self.audio_patchify_proj(d["a_tokens"])
    # has_spatial_mask: every token gets its own timestep (no per-frame compression)
    return [vx, ax], [d["v_coords"], d["a_coords"]], {"has_spatial_mask": True}


def _process_output(self, x, embedded_timestep, keyframe_idxs, **kwargs):
    vx, ax = x
    v_emb, a_emb = embedded_timestep
    if hasattr(v_emb, "expand") and not torch.is_tensor(v_emb):
        v_emb = v_emb.expand()
    ss = self.scale_shift_table[None, None].to(device=vx.device, dtype=vx.dtype) + v_emb[:, :, None]
    vx = self.proj_out(self.norm_out(vx) * (1 + ss[:, :, 1]) + ss[:, :, 0])
    if ax.shape[1] > 0:
        ss = self.audio_scale_shift_table[None, None].to(device=a_emb.device, dtype=a_emb.dtype) + a_emb[:, :, None]
        ax = self.audio_proj_out(self.audio_norm_out(ax) * (1 + ss[:, :, 1]) + ss[:, :, 0])
    else:
        ax = ax.new_zeros(ax.shape[0], 0, AUDIO_CHANNELS * AUDIO_BINS)
    return [vx, ax]


def load_for_tokens(model, tokens):
    """Load the model leaving room for the activations of one forward over `tokens` video tokens.

    Measured on a 16 GB card (bf16, 1376x768): about 0.4 GiB + 0.22 GiB per 1000 tokens (1.1 GiB for an image-mode
    call of 3 latents, 3.9 GiB for a 16-latent video chunk). Without this ComfyUI loads the weights up to the last
    200 MB and the forward runs out of memory. A margin of 25% is added."""
    need = int(1.25 * (0.4 + 0.22 * tokens / 1000) * 2**30)
    comfy.model_management.load_models_gpu([model], memory_required=need, minimum_memory_required=need)


def forward_tokens(model, v_tokens, v_coords, v_sigma, context, a_tokens=None, a_coords=None, a_sigma=None, v_keyframe=None, transformer_options=None):
    """One velocity prediction of the native LTXAV model on token sequences.

    model: a loaded ModelPatcher (comfy.model_management.load_models_gpu done by the caller).
    v_tokens [B, T, 128], v_coords [B, 3, T, 2], v_sigma [B, T] (0 for clean tokens), context: the processed text
    embedding (video | audio channels), a_tokens [B, Ta, 128], a_coords [B, 1, Ta, 2], a_sigma [B, Ta],
    v_keyframe [B, T] (1 on tokens of a latent that encodes a single pixel frame). Returns (video velocity, audio velocity).
    """
    dm = model.model.diffusion_model
    device = model.load_device
    dtype = model.model.get_dtype_inference()
    b = v_tokens.shape[0]
    if a_tokens is None:
        a_tokens = v_tokens.new_zeros(b, 0, AUDIO_CHANNELS * AUDIO_BINS)
        a_coords = v_coords.new_zeros(b, 1, 0, 2)
        a_sigma = v_sigma.new_zeros(b, 0)
    d = {"v_tokens": v_tokens.to(device, dtype), "v_coords": v_coords.to(device, torch.float32), "v_keyframe": None if v_keyframe is None else v_keyframe.to(device),
         "a_tokens": a_tokens.to(device, dtype), "a_coords": a_coords.to(device, torch.float32)}
    opts = dict(model.model_options.get("transformer_options", {}))
    opts.update(transformer_options or {})
    dm._process_input = types.MethodType(_process_input, dm)
    dm._process_output = types.MethodType(_process_output, dm)
    v_sigma = v_sigma.to(device, torch.float32)
    # without audio tokens only the video timestep is given (the native model would reduce over an empty audio timestep)
    timestep = (v_sigma, a_sigma.to(device, torch.float32)) if a_tokens.shape[1] else v_sigma
    try:
        with torch.no_grad():
            vx, ax = dm(
                [d["v_tokens"], d["a_tokens"]], timestep, context.to(device, dtype),
                attention_mask=None, frame_rate=1.0, transformer_options=opts, dacapo=d,
            )
    finally:
        del dm._process_input, dm._process_output
    return vx, ax
