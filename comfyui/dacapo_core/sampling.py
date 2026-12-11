"""Image mode (edit the keyframes) and video mode (chunked autoregressive generation) on the native LTX-2.5 model.

Same token layout, positions, timesteps, noise and 4-step deterministic Euler as the DaCapo release:
- image mode: [target (1 latent, keyframe-marked) | reference k at -k seconds + slot embedding k | source keyframe at +2048 px]
- video mode: [target chunk | anchor (latent 0 position) | history (3 latents, timestep sigma_{i+1}) | source chunk at +2048 px],
  all times shifted by the chunk origin; the source audio of the chunk and of its history is frozen.
"""
import logging
import math
import subprocess

import numpy as np
import torch

import comfy.model_management

from .native import AUDIO_BINS, AUDIO_CHANNELS, audio_coords, audio_tokens, forward_tokens, load_for_tokens, video_coords, video_latent, video_tokens

SIGMAS = (1.0, 0.9375, 0.8333, 0.625, 0.0)
FPS = 24.0
SOURCE_SPATIAL_OFFSET = 2048.0
REF_SLOT_SECONDS = 1.0
HISTORY_LATENTS = 3
ANCHOR_GAP_FRAMES = 80
VIDEO_CTX_LATENTS = 6
AUDIO_CTX_LATENTS = 50
log = logging.getLogger("DaCapo")


# ---------------------------------------------------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------------------------------------------------
def encode_prompts(clip, model, prompts):
    """LTX-2.5 text encoder (ComfyUI CLIP) + the embedding connectors of the transformer -> processed context per prompt."""
    conds = []
    for p in prompts:
        c = clip.encode_from_tokens(clip.tokenize(p), return_dict=True)
        conds.append((c["cond"], c.get("unprocessed_ltxav_embeds", False)))
    comfy.model_management.load_models_gpu([model])
    dm, dev, dtype = model.model.diffusion_model, model.load_device, model.model.get_dtype_inference()
    out = []
    with torch.no_grad():
        for cond, unprocessed in conds:
            out.append(dm.preprocess_text_embeds(cond.to(dev, dtype), unprocessed=unprocessed).cpu())
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Denoising helpers
# ---------------------------------------------------------------------------------------------------------------------
def _denoised(x, v, ts):
    return (x.float() - v.float() * ts.float().unsqueeze(-1)).to(x.dtype)


def _blend(den, mask, clean):
    m = mask.unsqueeze(-1)
    return (den * m + clean.float() * (1 - m)).to(den.dtype)


def _euler(x, den, sigma, sigma_next, velocity_dtype):
    """ltx-core's Euler step: the velocity is rounded to the dtype of the sample it was given (bf16 in image mode, float32 in
    video mode, where the release passes the sample as float32)."""
    velocity = ((x.float() - den.float()) / sigma).to(velocity_dtype)
    return (x.float() + velocity.float() * (sigma_next - sigma)).to(x.dtype)


def _noised(clean, mask, seed, device):
    noise = torch.randn(*clean.shape, device=device, dtype=clean.dtype, generator=torch.Generator(device=device).manual_seed(seed))
    return torch.lerp(clean.float(), noise.float(), mask.unsqueeze(-1).float()).to(clean.dtype)


def _vae_encode(vae, image):
    """IMAGE [F, H, W, 3] in [0, 1] -> latent [1, 128, f, h, w] (bf16)."""
    with torch.inference_mode():
        return vae.encode(image).to(torch.bfloat16)


def _vae_decode(vae, latent):
    """latent [1, 128, f, h, w] -> frames [F, H, W, 3] float in [0, 1] on the CPU."""
    with torch.inference_mode():
        x = vae.decode(latent)
    return x.reshape(-1, *x.shape[-3:]).float().clamp(0, 1).cpu()


def yuv444_roundtrip(rgb):
    """The release reads every keyframe through a lossless one-frame ffv1 yuv444p clip; same here (uint8 [H, W, 3])."""
    h, w = rgb.shape[:2]
    enc = subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-i", "pipe:0", "-frames:v", "1",
                          "-c:v", "ffv1", "-pix_fmt", "yuv444p", "-f", "matroska", "pipe:1"], input=np.ascontiguousarray(rgb).tobytes(),
                         capture_output=True, check=True).stdout
    dec = subprocess.run(["ffmpeg", "-v", "error", "-f", "matroska", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                         input=enc, capture_output=True, check=True).stdout
    return np.frombuffer(dec, np.uint8).reshape(h, w, 3)


# ---------------------------------------------------------------------------------------------------------------------
# Image mode
# ---------------------------------------------------------------------------------------------------------------------
def edit_keyframes(model, slot, vae, contexts, keys, refs, seed=1, progress=None):
    """keys: uint8 [H, W, 3] keyframes (all of the video size), refs: uint8 [h, w, 3] reference pictures (slots 1..N, sides
    multiples of 32), contexts: processed text context per keyframe. Returns the edited latent [1, 128, 1, H/32, W/32] per key."""
    if slot is None:
        raise ValueError("image mode needs the reference slot embedding of the DaCapo LoRA")
    dev = model.load_device
    H, W = keys[0].shape[:2]
    h, w = H // 32, W // 32
    tpl = h * w
    to_img = lambda a: torch.from_numpy(a.astype(np.float32) / 255.0)  # noqa: E731
    ref_lat = [_vae_encode(vae, to_img(r)[None]) for r in refs]
    key_lat = [_vae_encode(vae, to_img(yuv444_roundtrip(k))[None]) for k in keys]
    load_for_tokens(model, tpl * (2 + len(ref_lat)))
    out = []
    for i in range(len(keys)):
        toks, coords, kf = [torch.zeros(1, tpl, 128, dtype=torch.bfloat16, device=dev)], [video_coords(1, h, w, dev)], [torch.ones(1, tpl, device=dev)]
        for rid, lat in enumerate(ref_lat, start=1):
            lat = lat.to(dev) + slot(rid, dev).to(torch.bfloat16).view(1, -1, 1, 1, 1)
            c = video_coords(1, lat.shape[3], lat.shape[4], dev)
            c[:, 0] -= rid * REF_SLOT_SECONDS
            toks.append(video_tokens(lat))
            coords.append(c)
            kf.append(torch.zeros(1, toks[-1].shape[1], device=dev))
        c = video_coords(1, h, w, dev)
        c[:, 2] += SOURCE_SPATIAL_OFFSET
        toks.append(video_tokens(key_lat[i].to(dev)))
        coords.append(c)
        kf.append(torch.zeros(1, tpl, device=dev))
        clean, coords, kf = torch.cat(toks, 1), torch.cat(coords, 2), torch.cat(kf, 1)
        mask = torch.zeros(1, clean.shape[1], device=dev)
        mask[:, :tpl] = 1.0
        x = _noised(clean, mask, seed, dev)
        for s in range(len(SIGMAS) - 1):
            sigma, nxt = SIGMAS[s], SIGMAS[s + 1]
            ts = mask * sigma
            v, _ = forward_tokens(model, x, coords, ts, contexts[i], v_keyframe=kf)
            den = _blend(_denoised(x, v, ts), mask, clean)
            x = _euler(x, den, sigma, nxt, x.dtype)
        out.append(video_latent(x[:, :tpl], 1, h, w).cpu())
        log.info("edited keyframe %d/%d", i + 1, len(keys))
        if progress:
            progress(i + 1, len(keys))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Video mode
# ---------------------------------------------------------------------------------------------------------------------
def _start_frame(i):
    return 0 if i == 0 else 8 * i - 7


def _audio_boundary(frame):
    return 0 if frame <= 0 else math.floor(25.0 * frame / 24.0 + 1.25)


class ChunkPlan:
    def __init__(self, total_latents, lengths, history_latents=HISTORY_LATENTS):
        self.total_latents, self.lengths, self.history_latents = total_latents, list(lengths), history_latents
        if sum(self.lengths) != total_latents - 1:
            raise ValueError(f"chunk lengths {self.lengths} sum to {sum(self.lengths)}, need {total_latents - 1}")

    @property
    def count(self):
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
    """Latents of a global latent range [a, b), encoded from a window with VIDEO_CTX_LATENTS of left context."""

    def __init__(self, path, vae):
        import av

        self.path, self.vae = str(path), vae
        with av.open(self.path) as c:
            s = c.streams.video[0]
            self.height, self.width = int(s.height), int(s.width)

    def _frames(self, start, end):
        import av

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
        return torch.from_numpy(np.stack(buf, 0).astype(np.float32) / 255.0)

    def latents(self, a, b):
        origin = max(0, a - VIDEO_CTX_LATENTS)
        z = _vae_encode(self.vae, self._frames(8 * origin, 8 * (b - 1)))
        return z[:, :, a - origin:b - origin].contiguous()


def load_wav(path):
    import av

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

    def __init__(self, path, audio_vae):
        import comfy.audio

        self.vae = audio_vae
        self.waveform, self.sr = load_wav(path)
        self.n_samples = int(self.waveform.shape[-1])
        fsm = audio_vae.first_stage_model
        hop, dst = int(fsm.mel_hop_length), int(fsm.sample_rate)
        if (hop * 4 * self.sr) % dst:
            raise ValueError(f"audio sample rate {self.sr} not supported (use 48 kHz)")
        self.samples_per_latent = hop * 4 * self.sr // dst
        m = int(comfy.audio.resample(self.waveform[:1].unsqueeze(0), self.sr, dst).shape[-1]) // hop + 1
        for _ in range(2):
            m = (m - 1) // 2 + 1
        self.total_latents = m

    def latents(self, a, b):
        if b == a:
            return torch.empty(1, AUDIO_CHANNELS, 0, AUDIO_BINS)
        s = max(0, a - AUDIO_CTX_LATENTS)
        wave = self.waveform[:, s * self.samples_per_latent:min(self.n_samples, b * self.samples_per_latent)].unsqueeze(0)
        if wave.shape[1] == 1:
            wave = wave.repeat(1, 2, 1)
        elif wave.shape[1] > 2:
            wave = wave.mean(dim=1, keepdim=True).repeat(1, 2, 1)
        comfy.model_management.load_models_gpu([self.vae.patcher])
        fsm = self.vae.first_stage_model
        with torch.inference_mode():
            z = fsm.encode(wave.to(self.vae.device, torch.float32), sample_rate=self.sr).float()
        out = z[:, :, a - s:a - s + (b - a)]
        if out.shape[2] != b - a:
            raise RuntimeError(f"audio window encode {tuple(out.shape)} for [{a}, {b})")
        return out.contiguous().cpu()


class ChunkDecoder:
    """Decode chunk latents with VIDEO_CTX_LATENTS of left context, keep the new frames (uint8 [F, H, W, 3])."""

    def __init__(self, vae):
        self.vae, self.buf, self.buf_start, self.next = vae, None, 0, 0

    def push(self, latents, start):
        n = int(latents.shape[1])
        if (self.buf is None and start != 0) or (self.buf is not None and start != self.next):
            raise RuntimeError(f"decode out of order: start {start}, expected {self.next}")
        a, b = start, start + n
        c = max(0, a - VIDEO_CTX_LATENTS)
        new = latents.to(torch.bfloat16).cpu()
        window = new if c == a else torch.cat([self.buf[:, c - self.buf_start:a - self.buf_start], new], dim=1)
        video = _vae_decode(self.vae, window.unsqueeze(0))
        idx = []
        for t in range(a, b):
            j = t - c
            idx.extend([0] if j == 0 else range(8 * (j - 1) + 1, 8 * j + 1))
        kept = video[idx].mul(255).to(torch.uint8).numpy()  # truncation, as the release
        buf = new if self.buf is None else torch.cat([self.buf, new], dim=1)
        buf_start = a if self.buf is None else self.buf_start
        if buf.shape[1] > VIDEO_CTX_LATENTS:
            drop = int(buf.shape[1]) - VIDEO_CTX_LATENTS
            buf, buf_start = buf[:, drop:].contiguous(), buf_start + drop
        self.buf, self.buf_start, self.next = buf, buf_start, b
        return kept


class Mp4Writer:
    def __init__(self, path, width, height):
        self.proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                                      "-r", "24", "-i", "pipe:0", "-an", "-c:v", "libx264", "-crf", "19", "-preset", "veryfast",
                                      "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_range", "mpeg", "-r", "24", str(path)],
                                     stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frames):
        self.proc.stdin.write(np.ascontiguousarray(frames).tobytes())

    def close(self):
        self.proc.stdin.close()
        err = self.proc.stderr.read()
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg: {err.decode('utf-8', 'replace')[:2000]}")


def generate_video(model, vae, audio_vae, contexts, source, source_wav, plan, anchors, out_path, progress=None):
    """contexts: processed context per prompt (index 0 = the fixed video prompt, 1 + e = the video prompt of keyframe e);
    plan: {"lengths", "anchor_of_chunk", "prompt_of_chunk"}; anchors: latent [1, 128, 1, h, w] per keyframe index.
    Writes the video without audio to out_path."""
    dev = model.load_device
    src_video = SourceVideo(source, vae)
    frames = _count_frames(source)
    total_latents = (8 * ((frames - 1) // 8) + 1 - 1) // 8 + 1
    cp = ChunkPlan(total_latents, plan["lengths"])
    src_audio = SourceAudio(source_wav, audio_vae)
    total_audio = src_audio.total_latents
    h, w = src_video.height // 32, src_video.width // 32
    tpl = h * w
    dm = model.model.diffusion_model
    anchor_of = [anchors[e] for e in plan["anchor_of_chunk"]]
    history = video_tokens(anchor_of[0].to(torch.bfloat16))
    decoder = ChunkDecoder(vae)
    writer = None
    gen_buf, traj_hist, traj_prev = None, None, None
    for k in range(cp.count):
        v0, v1 = cp.video(k)
        n_k = v1 - v0
        origin = cp.origin_seconds(k)
        # video tokens: [target | anchor (k >= 1) | history | source]
        tgt_c = video_coords(n_k, h, w, dev, frame0=v0)
        tgt_c[:, 0] -= origin
        parts_t, parts_c, parts_m = [torch.zeros(1, n_k * tpl, 128, dtype=torch.bfloat16)], [tgt_c], [torch.ones(1, n_k * tpl)]
        if k >= 1:
            parts_t.append(video_tokens(anchor_of[k].to(torch.bfloat16)))
            parts_c.append(video_coords(1, h, w, dev))
            parts_m.append(torch.zeros(1, tpl))
        h0, h1 = cp.history(k)
        hc = video_coords(h1 - h0, h, w, dev, frame0=h0)
        hc[:, 0] -= origin
        parts_t.append(history.cpu())
        parts_c.append(hc)
        parts_m.append(torch.zeros(1, history.shape[1]))
        sc = video_coords(n_k, h, w, dev, frame0=v0)
        sc[:, 0] -= origin
        sc[:, 2] += SOURCE_SPATIAL_OFFSET
        parts_t.append(video_tokens(src_video.latents(v0, v1)).cpu())
        parts_c.append(sc)
        parts_m.append(torch.zeros(1, n_k * tpl))
        v_clean = torch.cat(parts_t, 1).to(dev)
        v_coords = torch.cat(parts_c, 2)
        v_mask = torch.cat(parts_m, 1).to(dev)
        # audio tokens: the source audio of the chunk and of its history, frozen
        a0, a1 = cp.audio(k, total_audio)
        a_parts, ac_parts = [audio_tokens(src_audio.latents(a0, a1))], [audio_coords(dm, a0, a1 - a0, dev)]
        if k >= 1:
            ha0, ha1 = cp.history_audio(k, total_audio)
            a_parts.append(audio_tokens(src_audio.latents(ha0, ha1)))
            ac_parts.append(audio_coords(dm, ha0, ha1 - ha0, dev))
        a_tok = torch.cat(a_parts, 1).to(dev, torch.bfloat16)
        a_coords = torch.cat(ac_parts, 2)
        a_coords[:, 0] -= origin
        a_sigma = torch.zeros(1, a_tok.shape[1], device=dev)
        hist_slice = None
        if k >= 1:
            lo = n_k * tpl + tpl
            hist_slice = slice(lo, lo + int(history.shape[1]))
        # noise: the generator of the release draws the video noise and then the audio noise
        g = torch.Generator(device=dev).manual_seed(42 + k)
        noise = torch.randn(*v_clean.shape, device=dev, dtype=v_clean.dtype, generator=g)
        x = torch.lerp(v_clean.float(), noise.float(), v_mask.unsqueeze(-1)).to(v_clean.dtype)
        e = plan["prompt_of_chunk"][k]
        ctx = contexts[0] if e < 0 else contexts[1 + e]
        load_for_tokens(model, v_clean.shape[1])
        traj_log = []
        for i in range(len(SIGMAS) - 1):
            sigma, nxt = SIGMAS[i], SIGMAS[i + 1]
            ts = v_mask * sigma
            if hist_slice is not None:
                x = x.clone()
                x[:, hist_slice] = traj_hist[i].to(x.dtype)
                ts = ts.clone()
                ts[:, hist_slice] = nxt
            v, _ = forward_tokens(model, x, v_coords, ts, ctx, a_tokens=a_tok, a_coords=a_coords, a_sigma=a_sigma)
            den = _blend(_denoised(x, v, ts), v_mask, v_clean)
            x = den if nxt == 0 else _blend(_euler(x, den, sigma, nxt, torch.float32), v_mask, v_clean)
            traj_log.append(x[:, :n_k * tpl].detach().clone())
        gen = x[:, :n_k * tpl]
        hv = gen if k == 0 or gen_buf is None else torch.cat([gen_buf, gen], dim=1)
        gen_buf = hv[:, -max(HISTORY_LATENTS, 8) * tpl:]
        history = hv[:, -HISTORY_LATENTS * tpl:]
        traj_hist = [(t if traj_prev is None else torch.cat([traj_prev, t], dim=1))[:, -HISTORY_LATENTS * tpl:] for t in traj_log]
        traj_prev = gen_buf
        chunk_lat = video_latent(gen, n_k, h, w)[0]
        pushed = torch.cat([anchor_of[0][0].to(chunk_lat), chunk_lat], dim=1) if k == 0 else chunk_lat
        frames_k = decoder.push(pushed, 0 if k == 0 else v0)
        if writer is None:
            writer = Mp4Writer(out_path, int(frames_k.shape[2]), int(frames_k.shape[1]))
        writer.write(frames_k)
        log.info("chunk %d/%d done (%d latents)", k + 1, cp.count, n_k)
        if progress:
            progress(k + 1, cp.count)
    writer.close()
    return out_path


def _count_frames(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=nb_read_frames",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout
    return int(out.strip())
