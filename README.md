# Muse Video Swap (H3)

**Swap a person — and the location — in a short video clip with MiniMax H3.**
The camera, every movement and the clip's own sound stay exactly as they were. Only the person (and the place) change.

Free from [Muse Collective](https://github.com/muse-collective-26).

---

## What it does

Give it:

- **your clip** (up to 15 seconds),
- **a picture of the new person** (a character sheet works well),
- **a picture of the new location** (optional),

and it makes the same clip again with the new person doing exactly the same moves, in the new place, with the original sound.

- **Live preview on the node** — a small moving preview at every step. You can see by step 2 whether the swap is working, and cancel if it isn't.
- **Original sound kept** — the clip's sound is locked in while H3 generates, so the movement stays on the beat. (Or switch to *make new sound*.)
- **Automatic timing** — any frame rate in; it works at H3's 24 fps and picks the right frame count for you.
- **Side-by-side compare** — saves the swapped clip and an original-vs-new compare video.
- **Only ComfyUI's own nodes** — no other custom node packs needed.

## Install

**Easiest (ComfyUI Manager):** **Manager → Install via Git URL**, paste

```
https://github.com/muse-collective-26/Muse-Video-Swap-H3
```

and restart ComfyUI. Then open the example workflow (below).

**Or by hand:**

```
cd ComfyUI/custom_nodes
git clone https://github.com/muse-collective-26/Muse-Video-Swap-H3
```

Then restart ComfyUI. You need a recent ComfyUI (one that has the MiniMax H3 nodes).

## The workflow

`example_workflows/Muse Video Swap (H3).json` — drag it into ComfyUI. It has numbered boxes and a READ ME note:

1. **H3 models** (left). The workflow knows where to download each one.
2. **Your clip** — Load Video. Use `start_seconds` / `length_seconds` for part of a longer clip.
3. **Picture 1** — the new person.
4. **Picture 2** — the new location. Only swapping the person? Remove Picture 2 and the `<Subject 2>` lines from the prompt.
5. **Muse Video Swap (H3)** — edit the prompt so it matches *your* clip ("the woman" / "the man", "in the black outfit", "a full shot"…), then run.

## Models

| File | Folder | Download |
|---|---|---|
| `Minimax-h3_Singularity_ref2va_v1.3_int8.safetensors` (or the official `minimax_h3_ref2va_pruned_int8_convrot.safetensors`) | `models/diffusion_models` | [Singularity](https://huggingface.co/WarmBloodAban/Minimax-h3_Singularity) · [official](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/diffusion_models) |
| `pika_h3_flex_ref2va_v1_bf16.safetensors` (speed LoRA, 6 steps) | `models/loras` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/loras/pika_h3_flex_ref2va_v1_bf16.safetensors) |
| `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | `models/text_encoders` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/text_encoders) |
| `minimax_h3_video_vae_fp16.safetensors` | `models/vae` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) |
| `minimax_h3_audio_vae_fp32.safetensors` | `models/vae` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) |

No speed LoRA? Bypass the LoRA node and set **steps to about 20**.

## Tips

- **The seed matters a lot.** If the person or the outfit doesn't swap, it's usually the seed, not the prompt. Watch the live preview, cancel, and try another seed. In our tests, 2 out of 6 seeds swapped a very similar outfit.
- **Source video size:** *half* is the best balance. *Quarter* is fastest but the framing can drift a little wider. *Full* is slowest.
- **Describe the person being replaced** in the prompt the way they look in the clip ("the woman in the black outfit"), so H3 knows who to swap.
- Very similar outfits (e.g. black top → black sports bra) are the hardest to swap — a few seeds may be needed.

## Licence

Code: MIT (see `LICENSE`). The models are third-party and under their own licences — check them before commercial use.
