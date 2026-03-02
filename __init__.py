"""
comfyui_flux_scene_nodes
========================
ComfyUI custom node pack for batch scene generation with Flux Kontext.

Registers three nodes:
  • SceneJsonLoader      — load + validate scenes.json
  • SceneIndexSelector   — extract one scene by loop index
  • LoadImageFromPath    — load an image from a runtime file path string
"""

from .nodes import SceneJsonLoader, SceneIndexSelector, LoadImageFromPath

# Maps node class name → display name shown in ComfyUI's Add Node menu
NODE_CLASS_MAPPINGS = {
    "SceneJsonLoader":    SceneJsonLoader,
    "SceneIndexSelector": SceneIndexSelector,
    "LoadImageFromPath":  LoadImageFromPath,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SceneJsonLoader":    "Scene JSON Loader 🎬",
    "SceneIndexSelector": "Scene Index Selector 🎯",
    "LoadImageFromPath":  "Load Image From Path 📂",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
