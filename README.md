# DaCapo: Unified Real-Time Character Replacement for Minute-Scale Videos

<p align="center">
  <a href="https://mahfaerac.github.io/DaCapo/"><img src="https://img.shields.io/badge/Project-Page-blue" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.41409"><img src="https://img.shields.io/badge/arXiv-2612.41409-b31b1b" alt="arXiv"></a>
  <a href="https://huggingface.co/mahfaerac/DaCapo"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-yellow" alt="Hugging Face Model"></a>
</p>

DaCapo replaces people in a long video with characters given as reference images, with no masks and no pose skeletons. It takes one or more reference images, one per character, so several people can be replaced in the same video. The rest of the scene stays as it is: motion, lighting, background, other people and audio.

## Progress

- [x] Single-GPU inference
- [x] ComfyUI nodes, experimental (tested on an RTX 4090 with 24 GB, see [ComfyUI](#comfyui-experimental))
- [ ] Multi-GPU streaming parallel inference
- [ ] Training code and data

## Quick start (single-GPU inference)

### Requirements

- Linux with one NVIDIA GPU with 80 GB of memory, and a driver that supports CUDA 12.8 or newer
- Python 3.12, `git`, `ffmpeg` and `ffprobe`
- About 100 GB of free disk space for model weights and environments

### 1. Clone and install

```bash
git clone https://github.com/Mahfaerac/DaCapo.git
cd DaCapo/inference
bash install.sh ./dacapo_env
```

`install.sh` creates three Python environments under `./dacapo_env`:
- `main`, with PyTorch and the official [LTX-2](https://github.com/Lightricks/LTX-2) code;
- `cudnn`, with cuDNN 9.15;
- `vllm`, which serves the vision-language model;
- `decider`, with OpenCV and boxmot, which finds the keyframes.

When it finishes, it prints the paths to pass to `dacapo.py`.

### 2. Download weights

**LTX-2.5 base model.** It comes from [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5). Accept the license on Hugging Face first.

```bash
export HF_TOKEN=YOUR_HUGGING_FACE_TOKEN
./dacapo_env/envs/main/bin/hf download Lightricks/LTX-2.5 --local-dir models/LTX-2.5 \
    diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors \
    vae/ltx-2.5-video-vae-conv-bf16.safetensors \
    vae/ltx-2.5-audio-vae-bf16.safetensors \
    text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors
```

**DaCapo LoRA.** Available on [Hugging Face](https://huggingface.co/mahfaerac/DaCapo).

**Vision-language model.** Put any multi-image vision-language model that vLLM can serve in `models/vlm/`.

### 3. Run

```bash
E=./dacapo_env
$E/envs/main/bin/python dacapo.py run \
    --input INPUT.mp4 --ref REFERENCE.png --target "the young woman in a beige sweater" --work WORK \
    --models models --vlm-model models/vlm --lora dacapo_r16_int8.safetensors \
    --vllm $E/envs/vllm/bin/vllm --cudnn-lib $E/envs/cudnn/lib/python3.12/site-packages/nvidia/cudnn/lib \
    --decider-python $E/envs/decider/bin/python
```

- `--target` is a short text description of the person to replace.
- `--ref` is the reference image of the character. Its width and height must both be multiples of 32.
- The result is written to `WORK/out/final.mp4`.
- If you run the same command again, it reuses the intermediate results it has already saved.

Useful options:
- `--start S --duration D`: process only part of the video, in seconds.
- `--dims WxH`: output resolution, where both numbers are multiples of 32.
- `--targets targets.json`: replace several people at once, one reference image each. The file is a JSON list `[[description, reference image], ...]`, and each description must exclude the others, for example `the young woman in a green shirt (not the man in the olive jacket)`.

Run `python dacapo.py run --help` to see every option.

## ComfyUI (experimental)

> **Experimental.** The ComfyUI nodes are new and less tested than `inference/dacapo.py`. Results can differ from it, and the nodes and their inputs may change.

The `comfyui/` folder has ComfyUI nodes that run the same pipeline on one GPU, tested on an RTX 4090 with 24 GB of memory. They use ComfyUI's own model loaders and offloading, and a Gemma 4 model in ComfyUI as the vision-language model (no vLLM).

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Mahfaerac/DaCapo.git
pip install -r DaCapo/comfyui/requirements.txt
```

Chain one **DaCapo Target** node per character, each with its own reference image. See [comfyui/README.md](comfyui/README.md) for the models, the nodes and memory notes.

## Citation

If you use DaCapo, please cite [arXiv:2612.41409](https://arxiv.org/abs/2612.41409):

```bibtex
@article{gu2026dacapo,
  title   = {DaCapo: Unified Real-Time Character Replacement for Minute-Scale Videos},
  author  = {Gu, Shengrong and Guan, Peiyan and Bie, Yequan and Li, Duo and
             Liu, Quande and Chen, Xi and Yi, Zili},
  journal = {arXiv preprint arXiv:2612.41409},
  year    = {2026}
}
```

## License

DaCapo's original contributions are released under the [Apache License 2.0](LICENSE) for non-commercial use with attribution. Third-party components retain their own licenses.

The released model weights are a derivative of LTX-2.5 and are governed separately by the [LTX-2.x Community License Agreement](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x), the license attached to the LTX-2.5 weights. Its terms also apply to derivatives such as LoRA adapters: keep the attribution notices, include the agreement when redistributing, and observe the commercial-use terms.

## Acknowledgements

DaCapo is built on [LTX-2](https://github.com/Lightricks/LTX-2) by Lightricks.
