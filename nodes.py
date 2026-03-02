"""
ComfyUI Custom Nodes: Flux Scene Batch System
=============================================
Nodes:
  1. SceneJsonLoader       — Loads scenes.json, validates it, outputs SCENE_DATA + total count
  2. SceneIndexSelector    — Given SCENE_DATA + index, outputs paths/prompt/output_name/active_chars
  3. LoadImageFromPath     — Loads an image from an absolute or relative file path string

Install:
  Drop this folder into ComfyUI/custom_nodes/comfyui_flux_scene_nodes/
  Restart ComfyUI.

Required pip packages (all standard with ComfyUI):
  Pillow, numpy, torch, torchvision
"""

import os
import json
import glob
import re

import numpy as np
import torch
from PIL import Image, ImageOps, ImageSequence


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """Convert a PIL Image to a ComfyUI-style (1, H, W, C) float32 tensor in [0,1]."""
    img = ImageOps.exif_transpose(img)          # honour EXIF rotation
    img = img.convert("RGB")
    arr = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)   # (1, H, W, 3)


def _resolve_path(raw_path: str, base_dir: str | None = None) -> str:
    """
    Resolve a path that may be:
      - absolute                       → used as-is
      - relative to base_dir           → joined with base_dir
      - relative to ComfyUI input dir  → joined with ComfyUI/input/
    Returns the first existing match, or the raw path if nothing found.
    """
    raw_path = raw_path.strip()

    if os.path.isabs(raw_path) and os.path.isfile(raw_path):
        return raw_path

    candidates = []

    if base_dir:
        candidates.append(os.path.join(base_dir, raw_path))

    # ComfyUI input folder (works whether running portable or installed)
    try:
        import folder_paths
        candidates.append(os.path.join(folder_paths.get_input_directory(), raw_path))
    except ImportError:
        pass

    # Fallback: cwd
    candidates.append(os.path.join(os.getcwd(), raw_path))

    for c in candidates:
        if os.path.isfile(c):
            return c

    # Last resort — return raw (will error clearly at load time)
    return raw_path


# ---------------------------------------------------------------------------
# Node 1 — SceneJsonLoader
# ---------------------------------------------------------------------------

class SceneJsonLoader:
    """
    Loads a scenes.json file and exposes it as an opaque SCENE_DATA object
    plus the total number of scenes as an INT (wire this to ImpactInt / the
    queue-trigger count so the loop knows when to stop).

    Expected JSON structure
    -----------------------
    {
      "max_character_slots": 4,          # optional, default 4
      "output_dir": "outputs/batch_01",  # optional
      "scenes": [
        {
          "scene_id":    "scene_01",
          "characters":  ["char_maya.png", "char_leo.png"],
          "environment": "village_day.png",
          "prompt":      "Maya and Leo on a dirt road...",
          "output_name": "scene_01_maya_village"
        },
        ...
      ]
    }
    """

    CATEGORY = "Flux Scene Batch"
    FUNCTION = "load"
    RETURN_TYPES = ("SCENE_DATA", "INT")
    RETURN_NAMES = ("scene_data", "total_scenes")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "json_path": ("STRING", {
                    "default": "scenes.json",
                    "multiline": False,
                    "tooltip": (
                        "Path to your scenes JSON file. "
                        "Can be absolute or relative to ComfyUI/input/."
                    ),
                }),
            }
        }

    def load(self, json_path: str):
        resolved = _resolve_path(json_path)

        if not os.path.isfile(resolved):
            raise FileNotFoundError(
                f"[SceneJsonLoader] Cannot find JSON file: {resolved!r}\n"
                f"  (original path given: {json_path!r})\n"
                f"  Place the file in ComfyUI/input/ or use an absolute path."
            )

        with open(resolved, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError as exc:
                raise ValueError(f"[SceneJsonLoader] Invalid JSON in {resolved!r}: {exc}") from exc

        if "scenes" not in data or not isinstance(data["scenes"], list):
            raise ValueError(
                f"[SceneJsonLoader] JSON must contain a top-level 'scenes' list. "
                f"Got keys: {list(data.keys())}"
            )

        scenes = data["scenes"]
        if len(scenes) == 0:
            raise ValueError("[SceneJsonLoader] 'scenes' list is empty — nothing to process.")

        # Validate each scene minimally
        for i, scene in enumerate(scenes):
            if "environment" not in scene:
                raise ValueError(f"[SceneJsonLoader] Scene #{i} is missing 'environment' key.")
            if "characters" not in scene or not isinstance(scene["characters"], list):
                raise ValueError(
                    f"[SceneJsonLoader] Scene #{i} is missing 'characters' list."
                )
            if len(scene["characters"]) == 0:
                raise ValueError(f"[SceneJsonLoader] Scene #{i} has an empty 'characters' list.")
            max_slots = data.get("max_character_slots", 4)
            if len(scene["characters"]) > max_slots:
                raise ValueError(
                    f"[SceneJsonLoader] Scene #{i} has {len(scene['characters'])} characters "
                    f"but max_character_slots={max_slots}. Increase max_character_slots or reduce characters."
                )

        # Attach resolved base directory so selector can resolve relative paths
        data["_base_dir"] = os.path.dirname(os.path.abspath(resolved))

        print(
            f"[SceneJsonLoader] Loaded {len(scenes)} scene(s) from {resolved!r}. "
            f"max_character_slots={data.get('max_character_slots', 4)}"
        )

        return (data, len(scenes))


# ---------------------------------------------------------------------------
# Node 2 — SceneIndexSelector
# ---------------------------------------------------------------------------

_EMPTY_PATH = ""   # returned for unused character slots


class SceneIndexSelector:
    """
    Given SCENE_DATA (from SceneJsonLoader) and an INT index (from the
    PrimitiveNode loop counter), extracts all fields for the current scene.

    Outputs
    -------
    env_path    — STRING  path to the environment image
    char1_path  — STRING  path to character 1 (always present)
    char2_path  — STRING  path to character 2 (empty string if unused)
    char3_path  — STRING  path to character 3 (empty string if unused)
    char4_path  — STRING  path to character 4 (empty string if unused)
    prompt      — STRING  scene prompt text
    output_name — STRING  filename prefix for SaveImage
    active_chars— INT     how many character slots are active (1-4)

    When a char path is empty string the corresponding LoadImageFromPath node
    will load a 1×1 transparent placeholder — the ReferenceLatent node for
    that slot is bypassed by the workflow so the placeholder is never used.
    """

    CATEGORY = "Flux Scene Batch"
    FUNCTION = "select"
    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING", "STRING", "STRING", "INT")
    RETURN_NAMES = (
        "env_path", "char1_path", "char2_path", "char3_path", "char4_path",
        "prompt", "output_name", "active_chars",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "scene_data":  ("SCENE_DATA", {}),
                "index":       ("INT", {"default": 0, "min": 0, "max": 9999, "step": 1}),
            }
        }

    def select(self, scene_data: dict, index: int):
        scenes = scene_data["scenes"]
        total  = len(scenes)
        base   = scene_data.get("_base_dir", None)

        if index >= total:
            raise IndexError(
                f"[SceneIndexSelector] index={index} is out of range "
                f"(total scenes={total}). Check your ImpactInt / loop count."
            )

        scene = scenes[index]
        chars = scene["characters"]   # list of paths, 1-4 items
        n     = len(chars)

        # Resolve all paths
        env_path   = _resolve_path(scene["environment"], base)
        char_paths = [_resolve_path(c, base) for c in chars]

        # Pad to 4 slots with empty string
        while len(char_paths) < 4:
            char_paths.append(_EMPTY_PATH)

        prompt      = scene.get("prompt", "")
        output_name = scene.get("output_name", f"scene_{index:04d}")
        scene_id    = scene.get("scene_id", f"scene_{index}")

        print(
            f"[SceneIndexSelector] Scene {index}/{total-1} | id={scene_id!r} | "
            f"env={os.path.basename(env_path)!r} | "
            f"chars={[os.path.basename(c) for c in chars]} | "
            f"active_chars={n}"
        )

        return (
            env_path,
            char_paths[0],
            char_paths[1],
            char_paths[2],
            char_paths[3],
            prompt,
            output_name,
            n,
        )


# ---------------------------------------------------------------------------
# Node 3 — LoadImageFromPath
# ---------------------------------------------------------------------------

# 1×1 white placeholder returned when path is empty (bypassed slots)
_PLACEHOLDER_TENSOR = torch.ones((1, 1, 1, 3), dtype=torch.float32)


class LoadImageFromPath:
    """
    Loads an image from a file-system path STRING and returns a ComfyUI IMAGE
    tensor (1, H, W, 3) in float32 [0, 1].

    - Supports: PNG, JPG, JPEG, WEBP, BMP, TIFF, GIF (first frame)
    - If the path is an empty string (unused character slot), returns a 1×1
      white placeholder. The paired ReferenceLatent node should be bypassed
      in the workflow so this placeholder is never consumed.
    - EXIF rotation is automatically applied.
    """

    CATEGORY = "Flux Scene Batch"
    FUNCTION = "load"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "path": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Absolute or relative path to the image file.",
                }),
            }
        }

    def load(self, path: str):
        path = path.strip()

        # Empty path → placeholder (slot is bypassed in the workflow)
        if not path:
            print("[LoadImageFromPath] Empty path — returning 1×1 placeholder.")
            return (_PLACEHOLDER_TENSOR,)

        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"[LoadImageFromPath] Image not found: {path!r}\n"
                f"  Check that the filename in your scenes.json matches the actual file."
            )

        try:
            img = Image.open(path)
            # Handle animated GIFs / multi-frame TIFFs — take first frame
            if hasattr(img, "n_frames") and img.n_frames > 1:
                img.seek(0)
            tensor = _pil_to_tensor(img)
        except Exception as exc:
            raise RuntimeError(
                f"[LoadImageFromPath] Failed to open image {path!r}: {exc}"
            ) from exc

        print(
            f"[LoadImageFromPath] Loaded {os.path.basename(path)!r} "
            f"→ shape {tuple(tensor.shape)}"
        )
        return (tensor,)

    @classmethod
    def IS_CHANGED(cls, path: str):
        """
        Tell ComfyUI to re-execute whenever the file on disk changes
        (based on mtime), or when path itself changes.
        """
        path = path.strip()
        if not path or not os.path.isfile(path):
            return float("nan")
        return os.path.getmtime(path)
