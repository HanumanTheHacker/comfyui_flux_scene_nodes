# comfyui_flux_scene_nodes

Custom ComfyUI node pack for **batch scene generation** with Flux Kontext.  
Pairs with the `Flux-Kontext-Multi-Char-Batch-Workflow.json` workflow.

---

## Nodes

| Node | Category | Purpose |
|---|---|---|
| `Scene JSON Loader 🎬` | Flux Scene Batch | Loads & validates `scenes.json`, outputs SCENE_DATA + total count |
| `Scene Index Selector 🎯` | Flux Scene Batch | Extracts one scene's paths/prompt by loop index |
| `Load Image From Path 📂` | Flux Scene Batch | Loads an image tensor from a runtime file path string |

---

## Installation

1. Copy this folder into your ComfyUI custom nodes directory:
   ```
   ComfyUI/
   └── custom_nodes/
       └── comfyui_flux_scene_nodes/   ← drop here
           ├── __init__.py
           ├── nodes.py
           └── README.md
   ```

2. Restart ComfyUI. The three nodes will appear under the **"Flux Scene Batch"** category.

> No extra pip installs needed — all dependencies (Pillow, numpy, torch) are already
> part of every ComfyUI installation.

---

## scenes.json Format

Place your `scenes.json` in `ComfyUI/input/` (or use an absolute path).  
All image filenames are resolved relative to the JSON file's directory first,  
then relative to `ComfyUI/input/`, then as absolute paths.

```json
{
  "max_character_slots": 4,
  "output_dir": "outputs/batch_01",
  "scenes": [
    {
      "scene_id":    "scene_01",
      "characters":  ["char_maya.png"],
      "environment": "village_day.png",
      "prompt":      "Maya standing on a dirt road at noon, correct scale...",
      "output_name": "scene_01_maya_village"
    },
    {
      "scene_id":    "scene_02",
      "characters":  ["char_maya.png", "char_leo.png"],
      "environment": "forest_night.png",
      "prompt":      "Maya and Leo at the forest edge, moonlight...",
      "output_name": "scene_02_maya_leo_forest"
    },
    {
      "scene_id":    "scene_03",
      "characters":  ["char_a.png", "char_b.png", "char_c.png"],
      "environment": "market.png",
      "prompt":      "Three characters at a busy market, warm sunlight...",
      "output_name": "scene_03_market"
    },
    {
      "scene_id":    "scene_04",
      "characters":  ["char_a.png", "char_b.png", "char_c.png", "char_d.png"],
      "environment": "school.png",
      "prompt":      "Four characters in a school courtyard...",
      "output_name": "scene_04_school"
    }
  ]
}
```

### Field reference

| Field | Required | Description |
|---|---|---|
| `scene_id` | No | Human-readable label (for logs) |
| `characters` | ✅ | List of 1–4 image filenames |
| `environment` | ✅ | Environment image filename |
| `prompt` | No | Text prompt for this scene (empty string = use CLIPTextEncode default) |
| `output_name` | No | SaveImage filename prefix (default: `scene_0001`, etc.) |
| `max_character_slots` | No (top-level) | Max characters per scene, default 4 |

---

## Workflow Loop Setup

The batch loop uses **Impact Pack** nodes:

```
PrimitiveNode (INT, starts 0, auto-increment)
    │
    └─► SceneIndexSelector.index
    
SceneJsonLoader.total_scenes ──► ImpactInt ──► ImpactQueueTrigger.count
                                                        ▲
                                              SaveImage.signal ────────┘
```

**Steps to configure:**
1. Set `SceneJsonLoader` → `json_path` to your `scenes.json`
2. `total_scenes` output will auto-populate `ImpactInt` (or set it manually)
3. Set `PrimitiveNode` → value = `0`, mode = `increment`, step = `1`
4. Wire `SaveImage` output signal → `ImpactQueueTrigger` signal input
5. Click **Queue Prompt** once — the loop runs automatically until all scenes finish

---

## Character Slot Bypass Logic

The workflow has **4 character slots** pre-built. Slots 2, 3, 4 are **bypassed** (`mode: 4`) by default.

When `SceneIndexSelector` outputs `active_chars = N`:
- Slots 1 through N → **active**
- Slots N+1 through 4 → **bypassed** (LoadImageFromPath returns a 1×1 placeholder that is never consumed)

You need to wire `active_chars` to an **Impact Pack node muter** or manually bypass/enable the slot groups based on your scene needs. Alternatively, leave all 4 slots active — unused slots receive a placeholder image and their `ReferenceLatent` will have minimal effect on the output since the placeholder carries no meaningful structure.

---

## Supported Image Formats

`LoadImageFromPath` supports: **PNG, JPG/JPEG, WEBP, BMP, TIFF, GIF** (first frame only).  
EXIF rotation is automatically applied.

---

## Troubleshooting

| Error | Fix |
|---|---|
| `FileNotFoundError: Cannot find JSON file` | Put `scenes.json` in `ComfyUI/input/` or use absolute path |
| `FileNotFoundError: Image not found` | Check filenames in JSON match actual files in input folder |
| `IndexError: index out of range` | Your PrimitiveNode went past the last scene — check ImpactInt equals total_scenes |
| `Invalid JSON` | Validate your JSON at jsonlint.com |
| Nodes not appearing in ComfyUI | Restart ComfyUI; check terminal for import errors |
