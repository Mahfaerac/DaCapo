"""Vision-language questions with a ComfyUI Gemma 4 CLIP (e.g. gemma4_12b_int8_convrot.safetensors).

The LTX-2.5 text encoder cannot be used here: LTX retrained its upper layers for text encoding and it no longer
generates text. Load a Gemma 4 instruction model with CLIPLoader instead.
"""
import numpy as np
import torch

import comfy.model_management
import comfy.model_state
import comfy.ops

# VRAM left free when the model is loaded for generation (KV cache, activations, the dequantized output layer). With the
# int8 12B checkpoint the whole model stays on a 16 GB card (about 13.3 GB peak). Needs PyTorch built with CUDA 13 so
# that comfy-kitchen's CUDA kernels are used; its fallback dequantizes the 262144 x 3840 output layer through float32
# (a 3.75 GB temporary) for every token, and then 9 GB of headroom are needed.
GENERATION_HEADROOM = 3 * 1024 ** 3


def to_image(picture):
    """PIL image or [H, W, 3] uint8 array -> ComfyUI IMAGE [1, H, W, 3] float in [0, 1]."""
    a = np.asarray(picture.convert("RGB") if hasattr(picture, "convert") else picture)
    return torch.from_numpy(a.astype(np.float32) / 255.0)[None]


class VLM:
    def __init__(self, clip, headroom=GENERATION_HEADROOM, seed=0):
        self.clip, self.headroom, self.seed = clip, headroom, seed

    def _tokenizer(self):
        t = self.clip.tokenizer
        return getattr(t, t.clip, t) if hasattr(t, "clip") else t

    def _generate(self, tokens, max_length, seed, top_k):
        clip = self.clip
        m = clip.cond_stage_model
        m.reset_clip_options()
        comfy.model_management.load_models_gpu([clip.patcher], memory_required=self.headroom)
        device = clip.patcher.load_device
        for mod in m.modules():  # ComfyUI leaves this non-persistent buffer on the CPU when the model is only partly loaded
            buf = getattr(mod, "_suppress_tokens", None)
            if buf is not None and buf.device != device:
                mod._suppress_tokens = buf.to(device)
        m.set_clip_options({"layer": None})
        m.set_clip_options({"execution_device": device})
        state = comfy.model_state.ModelState()
        comfy.model_management.register_ephemeral_model(state)
        state.owner = clip.patcher
        with comfy.model_management.cuda_device_context(device), comfy.ops.use_quantized_matmul(m, device):
            m.set_clip_options({"model_state": state})
            return m.generate(tokens, do_sample=True, max_length=max_length, temperature=1.0, top_k=top_k or 0, top_p=0.95, min_p=0.0,
                              repetition_penalty=1.0, seed=seed, presence_penalty=0.0, mtp=False)

    def chat(self, images, text, max_tokens, top_k=64):
        """Pictures first, then the question (the order the release used with vLLM); sampling as the release
        (temperature 1, top-p 0.95, top-k 64). Every call uses a new seed."""
        self.seed += 1
        # ComfyUI's built-in Gemma 4 template puts the media after the text; this is the same template with the pictures first
        media = "".join("\n\n<|image><|image|><image|>\n\n" for _ in images)
        thought = "<|channel>thought\n<channel|>" if getattr(self._tokenizer(), "prime_empty_thought", False) else ""
        prompt = f"<|turn>user\n{media}{text}<turn|>\n<|turn>model\n{thought}"
        tokens = self.clip.tokenize(prompt, images=[to_image(im) for im in images], skip_template=True, min_length=1)
        ids = self._generate(tokens, max_tokens, self.seed, top_k)
        return (self.clip.decode(ids) or "").strip()
