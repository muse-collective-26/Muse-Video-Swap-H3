"""[2026-11-10] Muse Video Swap (H3) - free community node by Muse Collective.

Swap a person (and/or the location) in a short clip with MiniMax H3, keeping the camera and every movement.
Same method as Andy's proven Video Edit TEST runs (2026-11-10), cleaned up and standing on its own (no Muse Director
needed): the clip goes to H3 as reference video <Video 1> (with its sound), the pictures as <Picture 1>, <Picture 2>...,
the prompt says what to replace, and the whole window is made new. The original sound is kept (or made new).

Own code. Uses only ComfyUI's own H3 nodes (comfy_extras.nodes_minimax_h3) - no other custom nodes.
"""
import base64
import io
import logging
import math

import torch
from PIL import Image

log = logging.getLogger(__name__)
TAG = "[Muse Video Swap]"
FPS = 24
PREVIEW_EVENT = "muse_video_swap_preview"

TEMPLATE = """subject_definitions:
<Subject 1> is the woman in <Picture 1>. She replaces the woman in <Video 1>.
<Subject 2> is the location in <Picture 2>: It replaces the location in <Video 1>.
<Video 1> is the source video for a character replacement and background replacement edit.

summary:
[reference generation + video editing] The target video is an edited version of <Video 1>. Replace the woman in the video with <Subject 1> and replace the location with <Subject 2>, preserving the camera framing, camera movement and the action sequence.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - matches `<Picture 1>`; she replaces the woman from <Video 1>.
<Subject 2> (appears in [Shot 1]): fully_preserved - matches `<Picture 2>`; it replaces the location of <Video 1>.
<Video 1> (camera and action sequence): fully_preserved - Preserve the camera framing, camera movement, shot cuts, the positions and movement of everyone and the action timing. Replace the woman in the black outfit in <Video 1> with <Subject 1> and the whole environment and lighting with <Subject 2>; do not retain the original location.

detailed_description:
The target video keeps the camera work and action of <Video 1>, now set inside <Subject 2>.
[Shot 1] At 00:00.000, a full shot at eye level as in <Video 1>, the camera still. <Subject 1> performs exactly the same movements as the woman in <Video 1>.

overall_soundscape:
As in <Video 1>.

non_diegetic_music:
N/A"""


def _run(node_class, **kwargs):
    """Run one of ComfyUI's own nodes from code and return its outputs as a tuple."""
    if hasattr(node_class, "execute"):
        out = node_class.execute(**kwargs)
    else:
        out = getattr(node_class(), node_class.FUNCTION)(**kwargs)
    for attr in ("result", "args"):
        val = getattr(out, attr, None)
        if isinstance(val, (tuple, list)):
            return tuple(val)
    if isinstance(out, dict) and isinstance(out.get("result"), (tuple, list)):
        return tuple(out["result"])
    return tuple(out) if isinstance(out, (tuple, list)) else (out,)


def _size(w, h, megapixels):
    """An H3 canvas with the clip's shape, about `megapixels`, sides in steps of 32."""
    scale = (megapixels * 1_000_000 / (w * h)) ** 0.5
    return max(256, int(round(w * scale / 32)) * 32), max(256, int(round(h * scale / 32)) * 32)


def _resize(frames, w, h):
    return torch.nn.functional.interpolate(frames[..., :3].movedim(-1, 1), size=(h, w), mode="bicubic",
                                           align_corners=False, antialias=True).movedim(1, -1).clamp(0, 1)


def _fit_audio(waveform, n):
    """[.., C, N] waveform cut or padded with silence to n samples."""
    if waveform.shape[-1] >= n:
        return waveform[..., :n]
    return torch.cat([waveform, torch.zeros(*waveform.shape[:-1], n - waveform.shape[-1])], -1)


def _resample(waveform, rate_from, rate_to):
    if rate_from == rate_to:
        return waveform
    try:
        import torchaudio.functional as taf
        return taf.resample(waveform, rate_from, rate_to)
    except Exception:
        n = int(round(waveform.shape[-1] * rate_to / rate_from))
        flat = waveform.reshape(-1, 1, waveform.shape[-1])
        return torch.nn.functional.interpolate(flat, size=n, mode="linear", align_corners=False).reshape(*waveform.shape[:-1], n)


# ---- live preview (own code): a small moving clip of H3's current guess, sent to this node each step
def _video_part(x0, latent_shapes):
    """H3 samples video + sound packed together; take the video part back out as [B, C, T, H, W]."""
    if hasattr(x0, "tensors"):
        x0 = x0.tensors[0]
    if x0.ndim == 5:
        return x0
    if latent_shapes:
        shape = list(latent_shapes[0])
        if len(shape) == 5:
            count = math.prod(shape[1:])
            flat = x0.reshape(x0.shape[0], -1)
            if flat.shape[1] >= count:
                return flat[:, :count].reshape(x0.shape[0], *shape[1:])
    return None


def _preview_webp(video, latent_format, max_frames=48, max_side=320):
    """Colour each latent frame with the model's own rough latent->RGB table; return an animated WebP (base64)."""
    factors = getattr(latent_format, "latent_rgb_factors", None)
    if video is None or factors is None:
        return None
    v = video[0].float()                                   # [C, T, H, W]
    table = torch.tensor(factors, dtype=v.dtype, device=v.device)    # [C, 3]
    if table.shape[0] != v.shape[0]:
        return None
    bias = getattr(latent_format, "latent_rgb_factors_bias", None)
    picks = torch.linspace(0, v.shape[1] - 1, min(max_frames, v.shape[1])).round().long().tolist()
    rgb = torch.einsum("cthw,cr->thwr", v[:, picks], table)
    if bias is not None:
        rgb = rgb + torch.tensor(bias, dtype=v.dtype, device=v.device)
    rgb = ((rgb + 1.0) * 127.5).clamp(0, 255).to(torch.uint8).cpu().numpy()
    frames = []
    for f in rgb:
        im = Image.fromarray(f)
        k = max_side / max(im.size)   # latents are tiny (1/32 size): scale up to a viewable size
        frames.append(im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.BILINEAR))
    # play at real speed: T latent frames hold (T-2)//5*17+5 video frames
    seconds = max(1, (v.shape[1] - 2) // 5 * 17 + 5) / FPS
    buf = io.BytesIO()
    frames[0].save(buf, format="WEBP", save_all=True, append_images=frames[1:],
                   duration=max(20, int(1000 * seconds / len(frames))), loop=0, quality=70)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _LivePreview:
    """Sampling wrapper: after each step, send a preview clip to the node. Never touches the result."""

    def __init__(self, node_id):
        self.node_id = str(node_id)

    def __call__(self, executor, noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=None):
        try:
            from server import PromptServer
            latent_format = executor.class_obj.model_patcher.model.latent_format
        except Exception:
            return executor(noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=latent_shapes)
        # ComfyUI's own preview can't read H3's packed latent; switch just that part of its callback off (its progress
        # bar keeps working) so it doesn't draw a broken picture over the node.
        try:
            names = callback.__code__.co_freevars
            if "previewer" in names:
                callback.__closure__[names.index("previewer")].cell_contents = None
        except Exception:
            pass
        node_id, original = self.node_id, callback

        def step_callback(step, x0, x, total):
            if original is not None:
                original(step, x0, x, total)
            try:
                image = _preview_webp(_video_part(x0, latent_shapes), latent_format)
                if image:
                    PromptServer.instance.send_sync(PREVIEW_EVENT, {"node": node_id, "step": step + 1, "total": total, "image": image})
            except Exception:
                log.debug("%s preview frame skipped", TAG, exc_info=True)

        return executor(noise, latent_image, sampler, sigmas, denoise_mask, step_callback, disable_pbar, seed, latent_shapes=latent_shapes)


class MuseVideoSwap:
    CATEGORY = "Muse Collective"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "AUDIO", "IMAGE", "STRING")
    RETURN_NAMES = ("swapped_video", "audio", "compare_side_by_side", "report")
    DESCRIPTION = ("Swap a person and/or the location in a short clip (up to 15 s) with MiniMax H3, keeping the camera "
                   "and every movement. Connect the person's picture (and a location picture), edit the prompt, run. "
                   "If the swap doesn't take, try another seed - watch the live preview and cancel early.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "MiniMax H3 ref2va model (with your speed LoRA if you use one)."}),
                "clip": ("CLIP", {"tooltip": "H3 text encoder (CLIP Loader, type minimax)."}),
                "vae": ("VAE", {"tooltip": "H3 video VAE."}),
                "audio_vae": ("VAE", {"tooltip": "H3 audio VAE."}),
                "video": ("VIDEO", {"tooltip": "Your clip, from a Load Video node."}),
                "prompt": ("STRING", {"multiline": True, "default": TEMPLATE,
                                      "tooltip": "Says who and what gets replaced. Change 'the woman' / 'the black outfit' etc. to "
                                                 "match your clip. <Picture 1> = picture_1, <Picture 2> = picture_2, <Video 1> = your clip."}),
                "start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.1,
                                            "tooltip": "Where in the clip to start."}),
                "length_seconds": ("FLOAT", {"default": 10.0, "min": 1.0, "max": 15.0, "step": 0.1,
                                             "tooltip": "How much to swap (up to 15 s). Stops at the end of the clip by itself."}),
                "seed": ("INT", {"default": 60, "min": 0, "max": 0xffffffffffffffff,
                                 "tooltip": "If the person or outfit doesn't swap, try another seed. The seed matters a lot here."}),
                "steps": ("INT", {"default": 6, "min": 1, "max": 50, "tooltip": "6 with a speed (turbo) LoRA, about 20 without."}),
                "sampler_name": (["euler", "euler_ancestral", "res_multistep"], {"default": "euler"}),
                "scheduler": (["beta", "simple", "normal", "linear_quadratic"], {"default": "beta"}),
                "megapixels": ("FLOAT", {"default": 0.98, "min": 0.3, "max": 2.0, "step": 0.01,
                                         "tooltip": "Output size. 0.98 is about 736x1312 for a phone video."}),
                "source_video_size": (["half", "quarter", "full"], {"default": "half",
                                      "tooltip": "Size of the copy of your clip H3 watches. Half = good and much faster than full. "
                                                 "Quarter = fastest, framing can drift a bit wider."}),
                "sound": (["keep original", "make new sound"], {"default": "keep original"}),
            },
            "optional": {
                "picture_1": ("IMAGE", {"tooltip": "<Picture 1> - usually the new person (a character sheet works)."}),
                "picture_2": ("IMAGE", {"tooltip": "<Picture 2> - usually the new location."}),
                "picture_3": ("IMAGE", {"tooltip": "<Picture 3> - optional extra picture."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def run(self, model, clip, vae, audio_vae, video, prompt, start_seconds, length_seconds, seed, steps, sampler_name,
            scheduler, megapixels, source_video_size, sound, picture_1=None, picture_2=None, picture_3=None, unique_id=None):
        import comfy.model_management as mm
        import comfy.patcher_extension
        from comfy.nested_tensor import NestedTensor
        from nodes import NODE_CLASS_MAPPINGS as NCM

        missing = [k for k in ("MiniMaxH3ReferenceToVideo", "SamplerCustomAdvanced", "VAEEncodeAudio", "VAEDecodeAudio")
                   if k not in NCM]
        if missing:
            raise RuntimeError(f"Your ComfyUI is too old for MiniMax H3 (missing {', '.join(missing)}). Update ComfyUI.")

        # ---- the clip at 24 fps, H3 length (17k+5 frames), resized to the H3 canvas
        comps = video.get_components()
        images, fps = comps.images, float(comps.frame_rate)
        src_n = int(images.shape[0])
        if start_seconds * fps >= src_n:
            raise ValueError(f"start_seconds is {start_seconds:.1f}, but the clip is only {src_n / fps:.1f} s long.")
        available = (src_n - start_seconds * fps) / fps
        want = int(round(min(length_seconds, available) * FPS))   # a 7.29 s clip = 175 frames, as in the tests
        n = (want - 5) // 17 * 17 + 5
        if n < 22:
            raise ValueError("That part of the clip is too short: H3 needs about 1 second or more.")
        idx = [min(src_n - 1, int(round((start_seconds + i / FPS) * fps))) for i in range(n)]
        frames = images[idx].float()
        H0, W0 = int(frames.shape[1]), int(frames.shape[2])
        W, H = _size(W0, H0, megapixels)
        resized = _resize(frames, W, H)
        del frames
        length = n / FPS

        # ---- the clip's sound for this window (or none)
        waveform, sr = None, None
        if comps.audio is not None:
            sr = int(comps.audio["sample_rate"])
            a0 = int(round(start_seconds * sr))
            w = comps.audio["waveform"]
            w = w if w.dim() == 3 else w.unsqueeze(0)
            waveform = _fit_audio(w[..., a0:].float().cpu(), int(round(length * sr)))

        # ---- the prompt + pictures + the clip as <Video 1>, through H3's own Reference node
        pictures = [p[:1] for p in (picture_1, picture_2, picture_3) if p is not None]
        refs = {f"ref_image_{i}": p for i, p in enumerate(pictures)}
        f = {"full": 1.0, "half": 0.5, "quarter": 0.25}[source_video_size]
        rw, rh = max(64, int(round(W * f / 32)) * 32), max(64, int(round(H * f / 32)) * 32)
        src = resized if f == 1.0 else _resize(resized, rw, rh)
        video_audio = {"ref_video_audio_0": {"waveform": waveform, "sample_rate": sr}} if waveform is not None else {}
        positive, empty = _run(NCM["MiniMaxH3ReferenceToVideo"], clip=clip, vae=vae, audio_vae=audio_vae, prompt=prompt,
                               width=W, height=H, length=n, ref_image_size="match", ref_images=refs,
                               ref_videos={"ref_video_0": src}, ref_video_audios=video_audio)[:2]
        del src

        # ---- latents: the clip's picture (all of it gets remade) + its sound (kept, or remade)
        video_latent = vae.encode(resized)
        empty_audio = empty["samples"][1] if isinstance(empty["samples"], (tuple, list)) else empty["samples"].unbind()[1]
        t40 = int(empty_audio.shape[-1])
        if waveform is not None:
            z = _run(NCM["VAEEncodeAudio"], audio={"waveform": waveform, "sample_rate": sr}, vae=audio_vae)[0]["samples"]
            z = z[..., :t40] if z.shape[-1] >= t40 else torch.cat([z, torch.zeros(*z.shape[:-1], t40 - z.shape[-1], dtype=z.dtype)], -1)
        else:
            z = torch.zeros_like(empty_audio)
        video_mask = torch.ones_like(video_latent)
        audio_mask = torch.ones_like(z) if (sound == "make new sound" or waveform is None) else torch.zeros_like(z)
        latent = {"samples": NestedTensor((video_latent.float(), z.float())), "noise_mask": NestedTensor((video_mask, audio_mask))}

        # ---- sample
        work = model.clone()
        if unique_id:
            work.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, "muse_video_swap_preview",
                                      _LivePreview(unique_id))
        guider = _run(NCM["BasicGuider"], model=work, conditioning=positive)[0]
        sigmas = _run(NCM["BasicScheduler"], model=work, scheduler=scheduler, steps=int(steps), denoise=1.0)[0]
        noise = _run(NCM["RandomNoise"], noise_seed=int(seed))[0]
        sampler = _run(NCM["KSamplerSelect"], sampler_name=sampler_name)[0]
        log.info("%s %.2f-%.2f s (%d frames, %dx%d, <Video 1> %s), %d picture(s), seed %d, %d steps.", TAG, start_seconds,
                 start_seconds + length, n, W, H, source_video_size, len(pictures), seed, steps)
        sampled = _run(NCM["SamplerCustomAdvanced"], noise=noise, guider=guider, sampler=sampler,
                       sigmas=sigmas, latent_image=latent)[0]
        guider = latent = work = None
        mm.soft_empty_cache()

        # ---- decode
        out = _run(NCM["VAEDecode"], samples=sampled, vae=vae)[0]
        swapped = out.reshape(-1, *out.shape[-3:])[:n].cpu().clamp(0, 1).float()
        del out
        if sound == "make new sound" or waveform is None:
            new = _run(NCM["VAEDecodeAudio"], samples=sampled, vae=audio_vae)[0]
            nw = new["waveform"].float().cpu()
            nw = nw if nw.dim() == 3 else nw.unsqueeze(0)
            audio = {"waveform": _fit_audio(nw, int(round(length * int(new["sample_rate"])))), "sample_rate": int(new["sample_rate"])}
        else:
            audio = {"waveform": waveform, "sample_rate": sr}
        sampled = None
        compare = torch.cat([resized.cpu().float(), swapped], 2)

        report = (f"Swapped {start_seconds:.2f}-{start_seconds + length:.2f} s of the clip ({n} frames at 24 fps, "
                  f"{W0}x{H0} -> {W}x{H}). <Video 1> at {source_video_size} size, {len(pictures)} picture(s), "
                  f"sound: {sound}. Seed {seed}, {steps} steps {sampler_name}/{scheduler}.")
        log.info("%s done. %s", TAG, report)
        return (swapped, audio, compare, report)


NODE_CLASS_MAPPINGS = {"MuseVideoSwap": MuseVideoSwap}
NODE_DISPLAY_NAME_MAPPINGS = {"MuseVideoSwap": "Muse Video Swap (H3)"}
