# DaCapo for ComfyUI (experimental)

> **Experimental.** These nodes are new and less tested than the single-GPU script `inference/dacapo.py`. Results can differ from it, and the nodes and their inputs may change.

Character replacement in long, multi-shot videos with LTX-2.5, on one GPU with 16 GB of VRAM.

DaCapo replaces one or more people in a video with new characters given as reference pictures, one per character. Quality may drop with more than 3 reference pictures. It works in three
stages:

1. **Plan keyframes (offline).** The video is cut into decision segments: hard cuts, scene drift and people entering.
   Keyframes are chosen so that the target can be recognized on them. A Gemma 4 vision-language model decides who is in
   each keyframe and writes the edit and video prompts.
2. **Image mode.** Each keyframe is edited with the references. The result is that keyframe's anchor.
3. **Video mode.** The video is generated in chunks of about 2 s. Each chunk is conditioned on the source chunk, its
   anchor, the last 3 latents of the previous chunk, and the frozen source audio.

All models run through ComfyUI's own loaders and memory management. The 22B transformer, the text encoder and the
VLM are offloaded as needed.

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Mahfaerac/DaCapo.git
pip install -r DaCapo/comfyui/requirements.txt
```

`ffmpeg` and `ffprobe` must be on `PATH`.

## Models

| File | Folder | Loader |
| --- | --- | --- |
| `ltx-2.5-22b-dev-transformer-bf16.safetensors` | `models/diffusion_models` | Load Diffusion Model |
| DaCapo LoRA (`*.safetensors`) | `models/loras` | DaCapo Load LoRA |
| `gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` (LTX-2.5 text encoder) | `models/text_encoders` | Load CLIP, type `ltxv` |
| `gemma4_12b_int8_convrot.safetensors` (VLM) | `models/text_encoders` | Load CLIP, type `stable_diffusion` |
| `ltx-2.5-video-vae-conv-bf16.safetensors` | `models/vae` | Load VAE |
| `ltx-2.5-audio-vae-bf16.safetensors` | `models/vae` | Load VAE |
| `yolo26n.pt` (person boxes) | `models/detection` | (chosen in Plan Keyframes) |

The LTX-2.5 text encoder is used as it is, without conversion. It cannot answer questions about pictures: LTX
retrained its upper layers for text encoding, so the VLM steps need a separate Gemma 4 instruction model.

## Nodes

| Node | Inputs | Output |
| --- | --- | --- |
| DaCapo Prepare Video | video, job name, start, duration, size | job (folder `output/dacapo/<job>/`) |
| DaCapo Target | description, reference picture, earlier targets | targets (chain one node per character) |
| DaCapo Plan Keyframes | job, targets, Gemma 4 CLIP, person detector | job, keyframes, summary |
| DaCapo Load LoRA | model, DaCapo LoRA | model, slot embedding |
| DaCapo Edit Keyframes (image mode) | job, model, slot embedding, LTX text encoder, video VAE | job, edited keyframes |
| DaCapo Generate Video (video mode) | job, model, LTX text encoder, video VAE, audio VAE | video, path |

**Writing target descriptions.** Describe each person as they look in the video. With several targets, each
description must exclude the others, for example `the young woman in a green shirt (not the man in the olive jacket)`.

**Reference pictures.** One per character: chain one DaCapo Target node per character. Quality may drop with more than 3 reference pictures. If a side is not a multiple of 32, it is cropped (centred) to one.

**Re-running.** Each step stores its results in the job folder and reuses them. Changing the source settings in
Prepare Video clears the later results, and changing the targets clears the plan.

## 16 GB notes

- Use a PyTorch build with CUDA 13 (cu130). comfy-kitchen then uses its CUDA kernels for the int8 VLM: the whole
  model stays on the card, with a peak of about 13.3 GB and about 9 tokens/s.
- Without those kernels, generating a token dequantizes the 262144 x 3840 output layer through float32. That is a
  3.75 GB temporary, and the VLM then needs `GENERATION_HEADROOM` raised to about 9 GB
  (`dacapo_core/vlm.py`).
- If the system has an older cuDNN on `LD_LIBRARY_PATH` (for example `/usr/local/cuda/lib64`), remove it from the
  path for ComfyUI. PyTorch cu130 brings its own cuDNN 9.13.
