"""ComfyUI nodes of DaCapo: character replacement in long videos with LTX-2.5.

Pipeline: Prepare Video -> Plan Keyframes (offline: keyframes, who is in them, prompts; Gemma 4 VLM) -> Edit Keyframes
(image mode) -> Generate Video (video mode). Every step writes its results into the job folder
(ComfyUI/output/dacapo/<job>/) and reuses them when they are already there.
"""
import json
import logging
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import comfy.model_management
import comfy.utils
import folder_paths

from .dacapo_core import plan as dplan
from .dacapo_core import sampling
from .dacapo_core.native import load_dacapo_lora
from .dacapo_core.vlm import VLM

log = logging.getLogger("DaCapo")
CATEGORY = "DaCapo"


def _image_to_uint8(image):
    """IMAGE [B, H, W, 3] -> uint8 [H, W, 3] of the first picture."""
    return (image[0].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)


def _uint8_to_image(arrays):
    return torch.from_numpy(np.stack(arrays).astype(np.float32) / 255.0)


def _run(cmd):
    subprocess.run([str(c) for c in cmd], check=True, capture_output=True)


def _count_frames(path):
    return sampling._count_frames(path)


def _auto_dims(w, h, target=1_000_000, step=32):
    ar, best = w / h, None
    for hh in range(step * 8, 4096, step):
        ww = round(hh * ar / step) * step
        if ww < step * 8:
            continue
        cost = abs(math.log(ww * hh / target)) + abs(math.log((ww / hh) / ar))
        if best is None or cost < best[0]:
            best = (cost, ww, hh)
    return best[1], best[2]


def _video_path(video):
    src = video.get_stream_source() if hasattr(video, "get_stream_source") else video
    if not isinstance(src, (str, Path)):
        raise ValueError("DaCapo needs a video file (connect Load Video)")
    return Path(src)


class DaCapoLoadLoRA:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL", {"tooltip": "LTX-2.5 dev transformer (UNETLoader)."}),
                             "lora_name": (folder_paths.get_filename_list("loras"),),
                             "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01})}}

    RETURN_TYPES = ("MODEL", "DACAPO_SLOT")
    RETURN_NAMES = ("model", "slot_embedding")
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, model, lora_name, strength):
        model, slot = load_dacapo_lora(model, folder_paths.get_full_path_or_raise("loras", lora_name), strength)
        return (model, slot)


class DaCapoPrepareVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video": ("VIDEO",),
                             "job_name": ("STRING", {"default": "dacapo_job", "tooltip": "Folder in ComfyUI/output/dacapo/ for this job."}),
                             "start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.1}),
                             "duration_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.1, "tooltip": "0: to the end."}),
                             "width": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 32, "tooltip": "0: about 1 MP with the source aspect."}),
                             "height": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 32})}}

    RETURN_TYPES = ("DACAPO_JOB",)
    RETURN_NAMES = ("job",)
    FUNCTION = "prepare"
    CATEGORY = CATEGORY

    def prepare(self, video, job_name, start_seconds, duration_seconds, width, height):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", job_name):
            raise ValueError("job_name: letters, digits, '_', '-' and '.' only")
        work = Path(folder_paths.get_output_directory()) / "dacapo" / job_name
        d = work / "full"
        d.mkdir(parents=True, exist_ok=True)
        src = _video_path(video)
        settings = {"source": str(src), "start": start_seconds, "duration": duration_seconds, "width": width, "height": height}
        done = d / "settings.json"
        if done.is_file() and json.loads(done.read_text()) == settings and (d / "source_audio_pf.wav").is_file():
            return ({"work": str(work)},)
        if work.exists():  # new source or settings: earlier results of this job no longer apply
            for sub in ("edit_frames", "anchors", "captions", "edit", "out"):
                shutil.rmtree(work / sub, ignore_errors=True)
        probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json",
                                           str(src)], capture_output=True, text=True, check=True).stdout)["streams"][0]
        W, H = (width, height) if width and height else _auto_dims(int(probe["width"]), int(probe["height"]))
        cut = ["-ss", str(start_seconds)] + (["-t", str(duration_seconds)] if duration_seconds else [])
        _run(["ffmpeg", "-v", "error", "-y", *cut, "-i", src, "-vf", f"fps=24,scale={W}:{H}:flags=lanczos", "-c:v", "libx264", "-crf", "14",
              "-pix_fmt", "yuv420p", "-an", d / "source.mp4"])
        has_audio = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(src)],
                                   capture_output=True, text=True).stdout.strip()
        if has_audio:
            _run(["ffmpeg", "-v", "error", "-y", *cut, "-i", src, "-vn", "-ac", "2", "-ar", "48000", d / "source_audio.wav"])
        else:  # silent source: silent track of the same length
            n = _count_frames(d / "source.mp4")
            _run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", f"{n / 24.0:.6f}", d / "source_audio.wav"])
        # pseudo first frame: frame 0 (and 1/24 s of audio) once more in front
        _run(["ffmpeg", "-v", "error", "-y", "-i", d / "source.mp4", "-vf", "loop=loop=1:size=1:start=0,setpts=N/24/TB", "-r", "24",
              "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-an", d / "source_pf.mp4"])
        _run(["ffmpeg", "-v", "error", "-y", "-i", d / "source_audio.wav", "-af", "asetpts=PTS-STARTPTS", "-t", "0.041667", d / "_head.wav"])
        _run(["ffmpeg", "-v", "error", "-y", "-i", d / "_head.wav", "-i", d / "source_audio.wav", "-filter_complex", "[0:a][1:a]concat=n=2:v=0:a=1",
              d / "source_audio_pf.wav"])
        done.write_text(json.dumps(settings))
        log.info("prepared %s -> %dx%d, %d frames", src, W, H, _count_frames(d / "source.mp4"))
        return ({"work": str(work)},)


class DaCapoTarget:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"description": ("STRING", {"multiline": True, "default": "the young woman in a green shirt",
                                                        "tooltip": "Who to replace, as seen in the video. With several targets each "
                                                                   "description must exclude the others, e.g. '(not the man in the olive jacket)'."}),
                             "reference": ("IMAGE", {"tooltip": "Picture of the new character (e.g. a character sheet)."})},
                "optional": {"targets": ("DACAPO_TARGETS", {"tooltip": "Targets defined before this one."})}}

    RETURN_TYPES = ("DACAPO_TARGETS",)
    RETURN_NAMES = ("targets",)
    FUNCTION = "add"
    CATEGORY = CATEGORY

    def add(self, description, reference, targets=None):
        return ((targets or []) + [(description.strip(), reference)],)


def _save_references(work, targets):
    """References as PNG with sides cropped (centred) to multiples of 32, the size the video VAE needs."""
    out = []
    (work / "refs").mkdir(parents=True, exist_ok=True)
    for k, (desc, image) in enumerate(targets):
        a = _image_to_uint8(image)
        h, w = a.shape[0] // 32 * 32, a.shape[1] // 32 * 32
        y, x = (a.shape[0] - h) // 2, (a.shape[1] - w) // 2
        p = work / "refs" / f"target_{k}.png"
        Image.fromarray(a[y:y + h, x:x + w]).save(p)
        out.append((desc, p))
    return out


class DaCapoPlanKeyframes:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"job": ("DACAPO_JOB",),
                             "targets": ("DACAPO_TARGETS",),
                             "vlm": ("CLIP", {"tooltip": "Gemma 4 instruction model loaded with CLIPLoader (e.g. gemma4_12b_int8_convrot). "
                                                         "Not the LTX-2.5 text encoder: it cannot generate text."}),
                             "person_detector": (folder_paths.get_filename_list("detection") if "detection" in folder_paths.folder_names_and_paths else [],
                                                 {"tooltip": "yolo26n.pt in ComfyUI/models/detection."})},
                "optional": {"target_summary": ("STRING", {"default": "", "tooltip": "All targets in one phrase for the recognizability check; "
                                                                                   "default: the descriptions joined with 'and'."})}}

    RETURN_TYPES = ("DACAPO_JOB", "IMAGE", "STRING")
    RETURN_NAMES = ("job", "keyframes", "summary")
    FUNCTION = "plan"
    CATEGORY = CATEGORY

    def plan(self, job, targets, vlm, person_detector, target_summary=""):
        from .dacapo_core.decider import PersonDetector

        work = Path(job["work"])
        refs = _save_references(work, targets)
        summary = target_summary.strip() or " and ".join(re.sub(r"\s*\(not [^)]*\)", "", d) for d, _ in targets)
        key = {"targets": [d for d, _ in targets], "summary": summary, "refs": [_digest(p) for _, p in refs]}
        stamp = work / "edit_frames" / "plan_inputs.json"
        if not (stamp.is_file() and json.loads(stamp.read_text()) == key and (work / "plan.json").is_file()):
            for sub in ("anchors", "captions", "edit"):
                shutil.rmtree(work / sub, ignore_errors=True)
            model = VLM(vlm)
            detector = PersonDetector(folder_paths.get_full_path_or_raise("detection", person_detector))
            kf = dplan.select_keyframes(work, summary, model, detector)
            rows = dplan.check_targets(work, kf["edits"], refs, model)
            status = dplan.write_captions(work, rows, model)
            chunks = dplan.chunk_plan(kf, rows)
            (work / "plan.json").write_text(json.dumps({"keyframes": kf, "targets": rows, "captions": status, "chunks": chunks}, ensure_ascii=False, indent=1))
            stamp.write_text(json.dumps(key))
        p = json.loads((work / "plan.json").read_text())
        pics = [np.asarray(Image.open(Path(r["dir"]) / "origin.png").convert("RGB")) for r in p["targets"]]
        lines = [f"{len(p['keyframes']['edits'])} keyframes, {len(p['chunks']['lengths'])} chunks {p['chunks']['lengths']}"]
        for r in p["targets"]:
            st = p["captions"].get(r["id"], "")
            lines.append(f"frame {r['frame']}: targets {r['targets'] or 'none'}; prompt {st}")
        return ({"work": str(work)}, _uint8_to_image(pics), "\n".join(lines))


def _digest(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


class DaCapoEditKeyframes:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"job": ("DACAPO_JOB",),
                             "model": ("MODEL", {"tooltip": "LTX-2.5 dev transformer with the DaCapo LoRA (DaCapo Load LoRA)."}),
                             "slot_embedding": ("DACAPO_SLOT",),
                             "clip": ("CLIP", {"tooltip": "LTX-2.5 text encoder (CLIPLoader, type ltxv)."}),
                             "vae": ("VAE", {"tooltip": "LTX-2.5 video VAE (ltx-2.5-video-vae-conv)."}),
                             "seed": ("INT", {"default": 1, "min": 0, "max": 2**31 - 1})}}

    RETURN_TYPES = ("DACAPO_JOB", "IMAGE")
    RETURN_NAMES = ("job", "edited_keyframes")
    FUNCTION = "edit"
    CATEGORY = CATEGORY

    def edit(self, job, model, slot_embedding, clip, vae, seed):
        work = Path(job["work"])
        p = json.loads((work / "plan.json").read_text())
        rows = {r["frame"]: r for r in p["targets"]}
        out = work / "edit"
        out.mkdir(exist_ok=True)
        pics = []
        todo = [e for e in p["chunks"]["edited"] if not (out / f"k{e:02d}.pt").is_file()]
        if todo:
            pbar = comfy.utils.ProgressBar(len(todo))
            # one call per set of references (slot order = order of the targets present)
            groups = {}
            for e in todo:
                groups.setdefault(tuple(rows[p["chunks"]["edits"][e]]["targets"]), []).append(e)
            done = 0
            for _, es in groups.items():
                rs = [rows[p["chunks"]["edits"][e]] for e in es]
                keys = [np.asarray(Image.open(Path(r["dir"]) / "origin.png").convert("RGB")) for r in rs]
                refs = [np.asarray(Image.open(Path(rs[0]["dir"]) / f"ref_{j}.png").convert("RGB")) for j in range(rs[0]["n"])]
                ctx = sampling.encode_prompts(clip, model, [(Path(r["dir"]) / "prompt.txt").read_text().strip() for r in rs])
                lats = sampling.edit_keyframes(model, slot_embedding, vae, ctx, keys, refs, seed=seed,
                                               progress=lambda i, n, d=done: pbar.update_absolute(d + i, len(todo)))
                done += len(es)
                for e, lat in zip(es, lats):
                    torch.save(lat, out / f"k{e:02d}.pt")
                    Image.fromarray((sampling._vae_decode(vae, lat)[0].numpy() * 255).round().astype(np.uint8)).save(out / f"k{e:02d}.png")
        # keyframes without a target: the source frame is the anchor
        for e in p["chunks"]["source_anchor"]:
            if not (out / f"k{e:02d}.pt").is_file():
                a = np.asarray(Image.open(Path(rows[p["chunks"]["edits"][e]]["dir"]) / "origin.png").convert("RGB"))
                torch.save(sampling._vae_encode(vae, torch.from_numpy(a.astype(np.float32) / 255.0)[None]).cpu(), out / f"k{e:02d}.pt")
                shutil.copy(Path(rows[p["chunks"]["edits"][e]]["dir"]) / "origin.png", out / f"k{e:02d}.png")
        for e in sorted(set(p["chunks"]["edited"]) | set(p["chunks"]["source_anchor"])):
            pics.append(np.asarray(Image.open(out / f"k{e:02d}.png").convert("RGB")))
        return ({"work": str(work)}, _uint8_to_image(pics))


class DaCapoGenerateVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"job": ("DACAPO_JOB",),
                             "model": ("MODEL", {"tooltip": "LTX-2.5 dev transformer with the DaCapo LoRA (DaCapo Load LoRA)."}),
                             "clip": ("CLIP", {"tooltip": "LTX-2.5 text encoder (CLIPLoader, type ltxv)."}),
                             "vae": ("VAE", {"tooltip": "LTX-2.5 video VAE (ltx-2.5-video-vae-conv)."}),
                             "audio_vae": ("VAE", {"tooltip": "LTX-2.5 audio VAE."})}}

    RETURN_TYPES = ("VIDEO", "STRING")
    RETURN_NAMES = ("video", "path")
    FUNCTION = "generate"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def generate(self, job, model, clip, vae, audio_vae):
        from comfy_api.latest import InputImpl

        work = Path(job["work"])
        p = json.loads((work / "plan.json").read_text())
        ch = p["chunks"]
        rows = {r["frame"]: r for r in p["targets"]}
        out = work / "out"
        out.mkdir(exist_ok=True)
        final = out / "final.mp4"
        if not final.is_file():
            used = sorted({e for e in ch["prompt_of_chunk"] if e >= 0})
            prompts = [dplan.VIDEO_FIXED_PROMPT] + [(Path(rows[ch["edits"][e]]["dir"]) / "vprompt.txt").read_text().strip() for e in used]
            enc = sampling.encode_prompts(clip, model, prompts)
            contexts = {0: enc[0]}
            contexts.update({1 + e: c for e, c in zip(used, enc[1:])})
            anchors = {e: torch.load(work / "edit" / f"k{e:02d}.pt") for e in set(ch["anchor_of_chunk"])}
            pbar = comfy.utils.ProgressBar(len(ch["lengths"]))
            video_only = out / "video_only.mp4"
            sampling.generate_video(model, vae, audio_vae, contexts, work / "full/source_pf.mp4", work / "full/source_audio_pf.wav", ch, anchors,
                                    video_only, progress=lambda i, n: pbar.update_absolute(i, n))
            muxed = out / "with_audio_pf.mp4"
            _run(["ffmpeg", "-y", "-v", "error", "-i", video_only, "-i", work / "full/source_audio_pf.wav", "-map", "0:v:0", "-map", "1:a:0",
                  "-c:v", "copy", "-c:a", "aac", muxed])
            # drop the pseudo first frame and the first 1/24 s of audio
            _run(["ffmpeg", "-v", "error", "-y", "-i", muxed, "-vf", "trim=start_frame=1,setpts=PTS-STARTPTS", "-af",
                  "atrim=start=0.041667,asetpts=PTS-STARTPTS", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-c:a", "aac",
                  "-b:a", "192k", final])
        return (InputImpl.VideoFromFile(str(final)), str(final))


NODE_CLASS_MAPPINGS = {
    "DaCapoLoadLoRA": DaCapoLoadLoRA,
    "DaCapoPrepareVideo": DaCapoPrepareVideo,
    "DaCapoTarget": DaCapoTarget,
    "DaCapoPlanKeyframes": DaCapoPlanKeyframes,
    "DaCapoEditKeyframes": DaCapoEditKeyframes,
    "DaCapoGenerateVideo": DaCapoGenerateVideo,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "DaCapoLoadLoRA": "DaCapo Load LoRA",
    "DaCapoPrepareVideo": "DaCapo Prepare Video",
    "DaCapoTarget": "DaCapo Target",
    "DaCapoPlanKeyframes": "DaCapo Plan Keyframes",
    "DaCapoEditKeyframes": "DaCapo Edit Keyframes (image mode)",
    "DaCapoGenerateVideo": "DaCapo Generate Video (video mode)",
}
