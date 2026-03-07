"""
comfyui_flux_scene_nodes/nodes.py
==================================
Custom nodes for Flux Scene Batch pipeline.

Nodes:
  1. SceneJsonLoader — loads scenes.json
  2. SceneIndexSelector — selects scene by index
  3. LoadImageFromPath — loads image from absolute path string
  4. DynamicRefLatentChain — builds ReferenceLatent chain for active slots only
"""

import os
import json
import numpy as np
import torch
from PIL import Image, ImageOps


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    arr = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0) # (1, H, W, 3)


def _resolve_path(raw: str, base_dir: str = None) -> str:
    raw = raw.strip()
    if os.path.isabs(raw) and os.path.isfile(raw):
        return raw
    candidates = []
    if base_dir:
        candidates.append(os.path.join(base_dir, raw))
    try:
        import folder_paths
        candidates.append(os.path.join(folder_paths.get_input_directory(), raw))
    except ImportError:
        pass
    candidates.append(os.path.join(os.getcwd(), raw))
    for c in candidates:
        if os.path.isfile(c):
            return c
    return raw


# ─────────────────────────────────────────────────────────────
# 1. SceneJsonLoader
# ─────────────────────────────────────────────────────────────

class SceneJsonLoader:
    CATEGORY = "Flux Scene Batch"
    FUNCTION = "load"
    RETURN_TYPES = ("SCENE_DATA", "INT")
    RETURN_NAMES = ("scene_data", "total_scenes")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "json_path": ("STRING", {"default": "scenes.json", "multiline": False})
        }}

    def load(self, json_path: str):
        resolved = _resolve_path(json_path)
        if not os.path.isfile(resolved):
            raise FileNotFoundError(f"[SceneJsonLoader] Cannot find: {resolved!r}")
        with open(resolved, "r", encoding="utf-8") as f:
            data = json.load(f)
        scenes = data.get("scenes", [])
        if not scenes:
            raise ValueError("[SceneJsonLoader] 'scenes' list is empty.")
        data["_base_dir"] = os.path.dirname(os.path.abspath(resolved))
        print(f"[SceneJsonLoader] Loaded {len(scenes)} scenes from {resolved!r}")
        return (data, len(scenes))


# ─────────────────────────────────────────────────────────────
# 2. SceneIndexSelector
# ─────────────────────────────────────────────────────────────

class SceneIndexSelector:
    CATEGORY = "Flux Scene Batch"
    FUNCTION = "select"
    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING",
                    "STRING", "STRING", "INT", "INT")
    RETURN_NAMES = ("env_path", "char1_path", "char2_path", "char3_path",
                    "char4_path", "prompt", "output_name",
                    "active_chars", "clips_needed")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "scene_data": ("SCENE_DATA", {}),
            "index": ("INT", {"default": 0, "min": 0, "max": 9999, "step": 1}),
        }}

    def select(self, scene_data: dict, index: int):
        scenes = scene_data["scenes"]
        base = scene_data.get("_base_dir")
        total = len(scenes)

        if index >= total:
            raise IndexError(
                f"[SceneIndexSelector] index={index} out of range (total={total})")

        scene = scenes[index]
        chars = scene["characters"]
        n = len(chars)

        env_path = _resolve_path(scene["environment"], base)
        char_paths = [_resolve_path(c, base) for c in chars]
        while len(char_paths) < 4:
            char_paths.append("")

        prompt = scene.get("prompt", "")
        output_name = scene.get("output_name", f"scene_{index:04d}")
        clips_needed = int(scene.get("clips_needed", 1))

        print(f"[SceneIndexSelector] Scene {index}/{total-1} | "
              f"id={scene.get('scene_id','?')!r} | "
              f"chars={n} | clips_needed={clips_needed}")

        return (env_path, char_paths[0], char_paths[1],
                char_paths[2], char_paths[3],
                prompt, output_name, n, clips_needed)


# ─────────────────────────────────────────────────────────────
# 3. LoadImageFromPath
# ─────────────────────────────────────────────────────────────

_PLACEHOLDER = torch.ones((1, 1, 1, 3), dtype=torch.float32)


class LoadImageFromPath:
    CATEGORY = "Flux Scene Batch"
    FUNCTION = "load"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "path": ("STRING", {"default": "", "multiline": False})
        }}

    def load(self, path: str):
        path = path.strip()
        if not path:
            return (_PLACEHOLDER,)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"[LoadImageFromPath] Not found: {path!r}")
        img = Image.open(path)
        if hasattr(img, "n_frames") and img.n_frames > 1:
            img.seek(0)
        tensor = _pil_to_tensor(img)
        print(f"[LoadImageFromPath] Loaded {os.path.basename(path)!r} → {tuple(tensor.shape)}")
        return (tensor,)

    @classmethod
    def IS_CHANGED(cls, path: str):
        path = path.strip()
        if not path or not os.path.isfile(path):
            return float("nan")
        return os.path.getmtime(path)


# ─────────────────────────────────────────────────────────────
# 4. DynamicRefLatentChain
#
# Replaces 19 nodes with 1:
# 4x FluxKontextImageScale
# 4x VAEEncode
# 4x ReferenceLatent
# 3x ImpactConditionalBranch
# 3x ImpactCompare
# 1x EmptySD3LatentImage
#
# Only processes active slots — inactive slots are completely skipped.
# Speed gain vs 4-slot chain:
# 1 char scene: 2 passes instead of 5 (~60% faster)
# 2 char scene: 3 passes instead of 5 (~40% faster)
# 3 char scene: 4 passes instead of 5 (~20% faster)
# 4 char scene: 5 passes (no change)
# ─────────────────────────────────────────────────────────────

class DynamicRefLatentChain:
    CATEGORY = "Flux Scene Batch"
    FUNCTION = "build_chain"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)

    TARGET_W = 768
    TARGET_H = 768

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING", {}),
                "vae": ("VAE", {}),
                "env_image": ("IMAGE", {}),
                "char1_image": ("IMAGE", {}),
                "active_chars": ("INT", {
                    "default": 1, "min": 1, "max": 4, "step": 1
                }),
            },
            "optional": {
                "char2_image": ("IMAGE", {}),
                "char3_image": ("IMAGE", {}),
                "char4_image": ("IMAGE", {}),
            }
        }

    @staticmethod
    def _scale_image(image: torch.Tensor,
                     target_w: int,
                     target_h: int) -> torch.Tensor:
        """
        Replicates FluxKontextImageScale.
        Resizes preserving aspect ratio, pads to exact target dimensions.
        Input/output: (1, H, W, 3) float32
        """
        _, h, w, _ = image.shape
        scale = min(target_w / w, target_h / h)
        new_w = max(1, round(w * scale))
        new_h = max(1, round(h * scale))

        img_chw = image.permute(0, 3, 1, 2).float()
        resized = torch.nn.functional.interpolate(
            img_chw, size=(new_h, new_w),
            mode="bilinear", align_corners=False
        ).permute(0, 2, 3, 1)

        out = torch.zeros(1, target_h, target_w, 3,
                          dtype=resized.dtype, device=resized.device)
        pad_top = (target_h - new_h) // 2
        pad_left = (target_w - new_w) // 2
        out[:, pad_top:pad_top+new_h, pad_left:pad_left+new_w, :] = resized
        return out

    @staticmethod
    def _vae_encode(vae, image: torch.Tensor) -> dict:
        """Replicates VAEEncode. Returns {"samples": latent}."""
        latent = vae.encode(image[:, :, :, :3])
        return {"samples": latent}

    @staticmethod
    def _apply_reference_latent(conditioning: list,
                                 latent: dict) -> list:
        """
        Replicates ReferenceLatent for Flux Kontext.
        Appends latent samples into 'reference_latents' list
        in each conditioning dict — Flux attention reads these
        as image context during generation.
        """
        ref = latent["samples"]
        out = []
        for cond_tensor, cond_dict in conditioning:
            new_dict = dict(cond_dict)
            existing = new_dict.get("reference_latents", [])
            new_dict["reference_latents"] = existing + [ref]
            out.append([cond_tensor, new_dict])
        return out

    def build_chain(self,
                    conditioning,
                    vae,
                    env_image: torch.Tensor,
                    char1_image: torch.Tensor,
                    active_chars: int,
                    char2_image: torch.Tensor = None,
                    char3_image: torch.Tensor = None,
                    char4_image: torch.Tensor = None):

        # Build ordered slot list — only include active chars
        slots = [("env", env_image),
                 ("char1", char1_image)]

        optional_imgs = [char2_image, char3_image, char4_image]
        for i, img in enumerate(optional_imgs):
            slot_num = i + 2 # slots 2,3,4
            if slot_num <= active_chars and img is not None:
                slots.append((f"char{slot_num}", img))

        print(f"\n[DynamicRefLatentChain] ─────────────────────────────")
        print(f" active_chars={active_chars} | "
              f"processing {len(slots)} slots: "
              f"{[s for s,_ in slots]}")

        current_cond = conditioning
        for name, image in slots:
            _, h, w, _ = image.shape

            # Skip 1×1 placeholder (empty path from LoadImageFromPath)
            if h <= 1 and w <= 1:
                print(f" [{name}] placeholder — skipping ⏭")
                continue

            # Scale
            scaled = self._scale_image(image, self.TARGET_W, self.TARGET_H)
            print(f" [{name}] {w}×{h} → scaled {self.TARGET_W}×{self.TARGET_H}")

            # VAE encode
            latent = self._vae_encode(vae, scaled)
            print(f" [{name}] VAE encoded → {tuple(latent['samples'].shape)}")

            # ReferenceLatent
            current_cond = self._apply_reference_latent(current_cond, latent)
            print(f" [{name}] ReferenceLatent injected ✓")

        print(f"[DynamicRefLatentChain] Done — "
              f"{len(slots)} ref latents in chain")
        print(f"─────────────────────────────────────────────────────\n")

        return (current_cond,)


# ─────────────────────────────────────────────────────────────
# Registration
# ─────────────────────────────────────────────────────────────

NODE_CLASS_MAPPINGS = {
    "SceneJsonLoader": SceneJsonLoader,
    "SceneIndexSelector": SceneIndexSelector,
    "LoadImageFromPath": LoadImageFromPath,
    "DynamicRefLatentChain": DynamicRefLatentChain,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SceneJsonLoader": "Scene JSON Loader 🎬",
    "SceneIndexSelector": "Scene Index Selector 🎯",
    "LoadImageFromPath": "Load Image From Path 📂",
    "DynamicRefLatentChain": "Dynamic Ref Latent Chain ⚡",
}
