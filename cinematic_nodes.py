"""ComfyUI 節點：進階演出場景（雙 Pass WebGL2、鏡頭演出、膚色柔霧泛紅、局部放大框、彈性遮罩與多段循環時間軸）。

若本機存在 ``local_ext/presets.json``（預設已加入 .gitignore，不進公開庫），
會自動合併其中的自訂時間軸預設到下拉選單與輸出的 HTML 面板中。
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import cg_core, scene_core

CATEGORY = "t2vn/scene"
HERE = Path(__file__).resolve().parent
LOCAL_PRESETS_FILE = HERE / "local_ext" / "presets.json"

PUBLIC_TIMELINES: dict[str, dict[str, Any]] = {
    "escalate_cycle": {
        "name": "自動漸進循環",
        "phases": [
            {"dur": 4.0, "rhythm": 1, "angle": 90, "amp": 0.011, "breath": 1.2, "fx": ["heartbeat"]},
            {"dur": 4.5, "rhythm": 2, "angle": 85, "amp": 0.016, "breath": 1.6, "fx": ["blush"]},
            {"dur": 4.0, "rhythm": 4, "angle": 80, "amp": 0.022, "breath": 2.1, "fx": ["blush", "speed", "rblur", "heartbeat"]},
            {"dur": 2.4, "rhythm": 4, "angle": 90, "amp": 0.024, "breath": 2.4, "climax": True, "fx": ["blush", "splash"]},
            {"dur": 3.8, "rhythm": 0, "angle": 90, "amp": 0.008, "breath": 1.4, "fx": ["blush"]},
        ],
    },
    "vertical_bounce": {
        "name": "垂直彈跳循環",
        "phases": [
            {"dur": 4.0, "rhythm": 1, "angle": 90, "amp": 0.016, "jiggle": 0.95, "breath": 1.3, "fx": ["blush"]},
            {"dur": 4.5, "rhythm": 3, "angle": 90, "amp": 0.024, "jiggle": 1.0, "breath": 1.9, "fx": ["blush", "heartbeat"]},
            {"dur": 2.5, "rhythm": 4, "angle": 90, "amp": 0.026, "jiggle": 1.0, "breath": 2.3, "climax": True, "fx": ["splash", "rblur"]},
            {"dur": 3.2, "rhythm": 1, "angle": 90, "amp": 0.010, "jiggle": 0.75, "breath": 1.4, "fx": []},
        ],
    },
    "diagonal_rush": {
        "name": "斜向推進循環",
        "phases": [
            {"dur": 3.8, "rhythm": 2, "angle": 32, "amp": 0.018, "jiggle": 0.9, "breath": 1.5, "fx": ["zoompunch"]},
            {"dur": 4.2, "rhythm": 3, "angle": 28, "amp": 0.024, "jiggle": 1.0, "breath": 2.0, "fx": ["speed", "zoompunch", "blush"]},
            {"dur": 2.4, "rhythm": 4, "angle": 25, "amp": 0.026, "jiggle": 1.0, "breath": 2.3, "climax": True, "fx": ["splash", "impact"]},
            {"dur": 3.0, "rhythm": 1, "angle": 32, "amp": 0.010, "jiggle": 0.65, "breath": 1.4, "fx": ["blush"]},
        ],
    },
    "deep_press": {
        "name": "深層律動循環",
        "phases": [
            {"dur": 4.2, "rhythm": 1, "angle": 65, "amp": 0.012, "breath": 1.3, "fx": ["heartbeat", "blush"]},
            {"dur": 4.5, "rhythm": 2, "angle": 65, "amp": 0.018, "breath": 1.7, "fx": ["blush"]},
            {"dur": 3.8, "rhythm": 3, "angle": 65, "amp": 0.022, "breath": 2.1, "fx": ["blush", "rblur", "heartbeat"]},
            {"dur": 2.5, "rhythm": 4, "angle": 65, "amp": 0.024, "breath": 2.3, "climax": True, "fx": ["splash", "blush"]},
        ],
    },
    "closeup_pulse": {
        "name": "近景特寫脈衝",
        "phases": [
            {"dur": 4.5, "rhythm": 2, "angle": 90, "amp": 0.010, "breath": 1.4, "cam": "face", "fx": ["blush"]},
            {"dur": 4.0, "rhythm": 3, "angle": 90, "amp": 0.013, "breath": 1.8, "cam": "face", "fx": ["blush", "heartbeat"]},
            {"dur": 2.4, "rhythm": 4, "angle": 90, "amp": 0.014, "breath": 2.0, "cam": "face", "climax": True, "fx": ["splash", "blush"]},
        ],
    },
    "gentle_tease": {
        "name": "輕緩挑動",
        "phases": [
            {"dur": 4.5, "rhythm": 0, "angle": 90, "amp": 0.008, "breath": 1.35, "fx": ["heartbeat", "blush"]},
            {"dur": 4.5, "rhythm": 1, "angle": 80, "amp": 0.009, "breath": 1.55, "fx": ["blush", "vignette"]},
        ],
    },
    "peak_burst": {
        "name": "巔峰連擊",
        "phases": [
            {"dur": 3.5, "rhythm": 4, "angle": 90, "amp": 0.024, "breath": 2.2, "fx": ["blush", "speed", "rblur"]},
            {"dur": 2.8, "rhythm": 4, "angle": 90, "amp": 0.026, "breath": 2.4, "climax": True, "fx": ["blush", "splash"]},
        ],
    },
    "afterglow_calm": {
        "name": "餘韻緩和",
        "phases": [
            {"dur": 5.5, "rhythm": 0, "angle": 90, "amp": 0.006, "breath": 1.45, "fx": ["blush"]},
            {"dur": 5.0, "rhythm": 0, "angle": 90, "amp": 0.006, "breath": 1.15, "fx": ["heartbeat"]},
        ],
    },
    "calm_breath": {
        "name": "平靜呼吸",
        "phases": [
            {"dur": 5.0, "rhythm": 0, "angle": 90, "amp": 0.006, "breath": 1.1, "fx": []},
            {"dur": 4.5, "rhythm": 0, "angle": 90, "amp": 0.008, "breath": 1.25, "fx": ["vignette"]},
        ],
    },
    "tension_build": {
        "name": "張力遞進",
        "phases": [
            {"dur": 4.0, "rhythm": 1, "angle": 90, "amp": 0.010, "breath": 1.2, "fx": ["heartbeat"]},
            {"dur": 4.0, "rhythm": 2, "angle": 85, "amp": 0.015, "breath": 1.6, "fx": ["vignette", "focus"]},
            {"dur": 3.5, "rhythm": 3, "angle": 80, "amp": 0.020, "breath": 2.0, "fx": ["speed", "rblur", "heartbeat"]},
            {"dur": 3.5, "rhythm": 0, "angle": 90, "amp": 0.008, "breath": 1.3, "fx": []},
        ],
    },
    "dramatic_focus": {
        "name": "戲劇聚焦",
        "phases": [
            {"dur": 4.5, "rhythm": 0, "angle": 90, "amp": 0.008, "breath": 1.2, "fx": ["letterbox", "vignette"]},
            {"dur": 4.0, "rhythm": 1, "angle": 90, "amp": 0.010, "breath": 1.35, "fx": ["focus", "blush"]},
        ],
    },
    "heartbeat_wave": {
        "name": "心跳脈衝",
        "phases": [
            {"dur": 4.0, "rhythm": 1, "angle": 90, "amp": 0.010, "breath": 1.3, "fx": ["heartbeat", "blush"]},
            {"dur": 3.8, "rhythm": 2, "angle": 90, "amp": 0.014, "breath": 1.6, "fx": ["heartbeat", "vignette"]},
        ],
    },
    "action_burst": {
        "name": "高速衝擊",
        "phases": [
            {"dur": 3.2, "rhythm": 2, "angle": 35, "amp": 0.016, "breath": 1.6, "fx": ["speed", "zoompunch"]},
            {"dur": 2.8, "rhythm": 4, "angle": 25, "amp": 0.024, "breath": 2.1, "climax": True, "fx": ["impact", "rblur", "speed"]},
            {"dur": 3.0, "rhythm": 1, "angle": 90, "amp": 0.009, "breath": 1.3, "fx": ["vignette"]},
        ],
    },
}


def load_local_presets() -> dict[str, dict[str, Any]]:
    """讀取本機可選的 local_ext/presets.json（不存在時回傳空 dict）。"""
    if not LOCAL_PRESETS_FILE.is_file():
        return {}
    try:
        raw = json.loads(LOCAL_PRESETS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for k, v in raw.items():
        if isinstance(k, str) and isinstance(v, dict) and isinstance(v.get("phases"), list) and v["phases"]:
            out[k] = {"name": str(v.get("name") or k), "phases": v["phases"]}
    return out


def all_timelines() -> dict[str, dict[str, Any]]:
    merged = dict(PUBLIC_TIMELINES)
    merged.update(load_local_presets())
    return merged


def _out_dir() -> Path:
    try:
        import folder_paths  # ComfyUI

        return Path(folder_paths.get_output_directory())
    except Exception:  # noqa: BLE001
        return Path.cwd() / "output"


def _np(t: Any) -> np.ndarray:
    return t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)


def _to_pil(image: Any) -> Image.Image:
    if isinstance(image, Image.Image):
        return image
    a = _np(image)
    if a.ndim == 4:
        a = a[0]
    a = np.clip(a * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if a.shape[2] == 4:
        return Image.fromarray(a, "RGBA")
    return Image.fromarray(a[..., :3], "RGB")


def _mask_to_gray(mask: Any, size: tuple[int, int]) -> Image.Image:
    if isinstance(mask, Image.Image):
        im = mask.convert("L")
    else:
        a = _np(mask)
        if a.ndim == 3:
            a = a[0]
        im = Image.fromarray(np.clip(a * 255.0 + 0.5, 0, 255).astype(np.uint8), "L")
    return im.resize(size, Image.BILINEAR) if im.size != size else im


def _parse_anchors(raw: str) -> tuple[dict[str, list[float]], list[float] | None]:
    """解析 anchors_json（支援 fx_anchors dict 與 T2VN_FaceDetect 的 JSON 輸出）。"""
    if not raw or not raw.strip():
        return {}, None
    try:
        obj = json.loads(raw)
    except ValueError:
        return {}, None
    if not isinstance(obj, dict):
        return {}, None
    anchors: dict[str, list[float]] = {}
    src = obj.get("fx_anchors") if isinstance(obj.get("fx_anchors"), dict) else obj
    for k in ("blush", "splash", "loupe"):
        pt = src.get(k)
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            try:
                anchors[k] = [round(max(0.0, min(1.0, float(pt[0]))), 3), round(max(0.0, min(1.0, float(pt[1]))), 3)]
            except (TypeError, ValueError):
                pass
    face_box: list[float] | None = None
    fb = obj.get("face_box")
    if isinstance(fb, (list, tuple)) and len(fb) == 4:
        try:
            face_box = [round(max(0.0, min(1.0, float(v))), 4) for v in fb]
        except (TypeError, ValueError):
            face_box = None
    # 相容 T2VN_FaceDetect 的 {"faces": [{"box": [x0,y0,x1,y1], ...}], "width": W, "height": H}
    if face_box is None and isinstance(obj.get("faces"), list) and obj["faces"]:
        w = float(obj.get("width") or 0)
        h = float(obj.get("height") or 0)
        b = obj["faces"][0].get("box") if isinstance(obj["faces"][0], dict) else None
        if w > 0 and h > 0 and isinstance(b, (list, tuple)) and len(b) == 4:
            face_box = [round(b[0] / w, 4), round(b[1] / h, 4), round(b[2] / w, 4), round(b[3] / h, 4)]
            anchors.setdefault("blush", [round((face_box[0] + face_box[2]) * 0.5, 3), round(face_box[1] + (face_box[3] - face_box[1]) * 0.62, 3)])
    return anchors, face_box


def _default_cameras(w: int, h: int, face_box: list[float] | None = None) -> list[dict[str, Any]]:
    cams: list[dict[str, Any]] = [{"id": "full", "name": "全景", "x": 0.5, "y": 0.5, "zoom": 1.0}]
    if face_box and len(face_box) == 4:
        fx = round((face_box[0] + face_box[2]) * 0.5, 3)
        fy = round((face_box[1] + face_box[3]) * 0.5, 3)
        cams.append({"id": "face", "name": "臉部特寫", "x": fx, "y": fy, "zoom": 1.85})
    else:
        cams.append({"id": "face", "name": "上半身", "x": 0.5, "y": 0.34 if h >= w else 0.38, "zoom": 1.55})
    cams.append({"id": "mid", "name": "中景", "x": 0.5, "y": 0.52, "zoom": 1.25})
    return cams


def export_cinematic_wallpaper_engine(
    html: str,
    out_dir: Path,
    *,
    title: str = "Cinematic Scene",
    preview: Image.Image | None = None,
    defaults: dict[str, Any] | None = None,
) -> Path:
    """寫出支援進階演出 HTML 的 Wallpaper Engine 網頁桌布專案。"""
    d = defaults or {}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(html, encoding="utf-8")
    props = {
        "mood": {
            "order": 0, "text": "氣氛色調", "type": "combo", "value": d.get("mood", "neutral"),
            "options": [{"label": cg_core.MOOD_LABELS[k], "value": k} for k in cg_core.MOOD_IDS],
        },
        "particle": {
            "order": 1, "text": "粒子效果", "type": "combo", "value": d.get("particle", "none"),
            "options": [{"label": cg_core.PARTICLE_LABELS[k], "value": k} for k in cg_core.PARTICLE_IDS],
        },
        "fit_mode": {
            "order": 2, "text": "版面模式", "type": "combo", "value": d.get("fit_mode", "fit"),
            "options": [{"label": "完整顯示（直圖不裁切）", "value": "fit"}, {"label": "填滿畫面", "value": "cover"}],
        },
        "rhythm": {"order": 3, "text": "律動強度 (0–4)", "type": "slider", "value": int(d.get("rhythm", 0)), "min": 0, "max": 4, "step": 1, "editable": True},
        "fx_scale": {"order": 4, "text": "特效大小倍率", "type": "slider", "value": float(d.get("fx_scale", 1.0)), "min": 0.4, "max": 2.2, "step": 0.05, "editable": True},
        "breathe": {"order": 5, "text": "呼吸動態", "type": "bool", "value": True},
        "autocam": {"order": 6, "text": "微距視差", "type": "bool", "value": True},
    }
    project: dict[str, Any] = {
        "title": title,
        "type": "web",
        "file": "index.html",
        "description": "ComfyUI-wallpaper-engine 進階演出動態場景",
        "tags": ["Anime"],
        "visibility": "private",
        "general": {"properties": props},
    }
    if preview is not None:
        pv = preview.convert("RGB")
        pv.thumbnail((640, 360))
        pv.save(out / "preview.jpg", quality=88)
        project["preview"] = "preview.jpg"
    (out / "project.json").write_text(json.dumps(project, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "INSTALL.txt").write_text(scene_core.WE_INSTALL, encoding="utf-8")
    return out


class T2VNTimelinePreset:
    """選擇多段循環時間軸預設（或輸入自訂 JSON 階段陣列），輸出給進階演出場景節點。"""

    @classmethod
    def INPUT_TYPES(cls):
        tl = all_timelines()
        choices = ["無 | none"] + [f"{v['name']} | {k}" for k, v in tl.items()]
        return {
            "required": {
                "preset": (choices, {"default": choices[1] if len(choices) > 1 else choices[0]}),
            },
            "optional": {
                "custom_json": ("STRING", {"default": "", "multiline": True, "tooltip": "留空＝用上方預設；填入 JSON 階段陣列 [{dur, rhythm, angle, amp, breath, fx}, ...] 則覆蓋預設"}),
                "title": ("STRING", {"default": "", "tooltip": "自訂時間軸的顯示名稱"}),
                "preset_override": ("STRING", {"default": "", "tooltip": "可接 T2VN_BodyRegionDetect 的 matched_preset 自動切換預設；留空則用上方下拉選單"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("timeline_json",)
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, preset: str, custom_json: str = "", title: str = "", preset_override: str = ""):
        if custom_json and custom_json.strip():
            obj = json.loads(custom_json)
            if isinstance(obj, list):
                payload = {"preset": "custom_timeline", "title": title.strip() or "✨ 自訂時間軸", "phases": obj}
            elif isinstance(obj, dict) and isinstance(obj.get("phases"), list):
                payload = {
                    "preset": str(obj.get("preset") or "custom_timeline"),
                    "title": title.strip() or str(obj.get("title") or obj.get("name") or "✨ 自訂時間軸"),
                    "phases": obj["phases"],
                }
            else:
                raise ValueError("custom_json 必須是階段陣列 [...] 或含 phases 的物件")
            return (json.dumps(payload, ensure_ascii=False),)
        tl_all = all_timelines()
        ov = (preset_override or "").strip()
        key = ov if (ov and ov in tl_all) else preset.split("|")[-1].strip()
        if key == "none":
            return ("",)
        tl = tl_all.get(key)
        if not tl:
            return ("",)
        payload = {"preset": key, "title": title.strip() or tl["name"], "phases": tl["phases"]}
        return (json.dumps(payload, ensure_ascii=False),)


class T2VNCinematicScene:
    """進階雙 Pass WebGL2 動態演出場景：原圖無濾鏡、鏡頭演出、膚色柔霧泛紅、放大框、彈性遮罩與多段循環時間軸。"""

    @classmethod
    def INPUT_TYPES(cls):
        moods = [f"{cg_core.MOOD_LABELS[k]} | {k}" for k in cg_core.MOOD_IDS]
        particles = [f"{cg_core.PARTICLE_LABELS[k]} | {k}" for k in cg_core.PARTICLE_IDS]
        return {
            "required": {
                "image": ("IMAGE",),
                "name": ("STRING", {"default": "cinematic_scene"}),
                "mood": (moods, {"default": moods[0]}),
                "particle": (particles, {"default": particles[0]}),
                "fit_mode": (["auto", "fit", "cover"], {"default": "auto", "tooltip": "auto＝直圖完整顯示（9-tap 霧面補邊）、橫圖填滿"}),
                "rhythm": ("INT", {"default": 0, "min": 0, "max": 4, "tooltip": "初始律動強度（0 停 – 4 衝刺）"}),
                "fx_scale": ("FLOAT", {"default": 1.0, "min": 0.4, "max": 2.2, "step": 0.05, "tooltip": "特效尺寸倍率"}),
                "export_wallpaper_engine": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "motion_mask": ("MASK", {"tooltip": "頭髮／衣物擺動遮罩（白＝會擺動）"}),
                "elastic_mask": ("MASK", {"tooltip": "局部彈性物理變形遮罩（白＝具彈性，建議羽化）"}),
                "eyes_layer": ("IMAGE", {"tooltip": "閉眼 RGBA 圖層（可由區域貼回節點輸出）"}),
                "mouth_layer": ("IMAGE", {"tooltip": "張嘴 RGBA 圖層（可由區域貼回節點輸出）"}),
                "timeline_json": ("STRING", {"default": "", "tooltip": "接 T2VNTimelinePreset 輸出，或填 JSON"}),
                "anchors_json": ("STRING", {"default": "", "tooltip": "可接臉部偵測／部位偵測的 JSON，自動對準臉紅與放大框座標"}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("html_path", "wallpaper_engine_dir")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def run(
        self,
        image,
        name: str,
        mood: str,
        particle: str,
        fit_mode: str = "auto",
        rhythm: int = 0,
        fx_scale: float = 1.0,
        export_wallpaper_engine: bool = False,
        motion_mask=None,
        elastic_mask=None,
        eyes_layer=None,
        mouth_layer=None,
        timeline_json: str = "",
        anchors_json: str = "",
    ):
        base = _to_pil(image).convert("RGB")
        mood_id = mood.split("|")[-1].strip()
        if mood_id not in cg_core.MOOD_IDS:
            mood_id = "neutral"
        part_id = particle.split("|")[-1].strip()
        if part_id not in cg_core.PARTICLE_IDS:
            part_id = "none"
        eff_fit = ("fit" if base.height > base.width else "cover") if fit_mode == "auto" else fit_mode

        anchors, face_box = _parse_anchors(anchors_json)
        cams = _default_cameras(base.width, base.height, face_box)

        tl_preset = ""
        tl_phases: list[dict[str, Any]] = []
        tl_title = ""
        if timeline_json and timeline_json.strip():
            try:
                t_obj = json.loads(timeline_json)
                if isinstance(t_obj, list):
                    tl_phases = t_obj
                    tl_preset = "custom_timeline"
                elif isinstance(t_obj, dict):
                    tl_preset = str(t_obj.get("preset") or "")
                    tl_title = str(t_obj.get("title") or "")
                    if isinstance(t_obj.get("phases"), list):
                        tl_phases = t_obj["phases"]
            except ValueError:
                pass

        local_presets = load_local_presets()
        with tempfile.TemporaryDirectory(prefix="t2vn_cinematic_") as tmp:
            td = Path(tmp)
            base.save(td / "source.png", "PNG")
            manifest: dict[str, Any] = {
                "format_version": 1,
                "id": cg_core.safe_id(name or "cinematic_scene", "scene"),
                "title": name or "Cinematic Scene",
                "base": "source.png",
                "track": "drama",
                "enable_timeline": True,
                "loop_presets": local_presets,
                "cameras": cams,
                "defaults": {
                    "fit_mode": eff_fit,
                    "mood": mood_id,
                    "particle": part_id,
                    "breathe": True,
                    "breath_rate": 1.15,
                    "blink": eyes_layer is not None,
                    "rhythm": max(0, min(4, int(rhythm))),
                    "rhythm_angle": 90,
                    "rhythm_amp": 0.014,
                    "jiggle": 0.75 if elastic_mask is not None else 0.0,
                    "timeline_preset": tl_preset,
                    "loop_timeline": tl_phases,
                    "loop_title": tl_title,
                    "fx_anchors": anchors,
                    "fx_scale": round(max(0.4, min(2.2, float(fx_scale))), 2),
                    "face_box": face_box,
                    "mode": "gallery",
                },
                "groups": [],
                "script": [],
            }
            if motion_mask is not None:
                _mask_to_gray(motion_mask, base.size).save(td / "motion.png", "PNG")
                manifest["motion_mask"] = "motion.png"
            if elastic_mask is not None:
                _mask_to_gray(elastic_mask, base.size).save(td / "jiggle.png", "PNG")
                manifest["jiggle_mask"] = "jiggle.png"
            face_map: dict[str, str] = {}
            if eyes_layer is not None:
                _to_pil(eyes_layer).convert("RGBA").resize(base.size, Image.LANCZOS).save(td / "eyes.png", "PNG")
                face_map["eyes"] = "eyes.png"
            if mouth_layer is not None:
                _to_pil(mouth_layer).convert("RGBA").resize(base.size, Image.LANCZOS).save(td / "mouth.png", "PNG")
                face_map["mouth"] = "mouth.png"
            if face_map:
                manifest["face"] = face_map

            html = cg_core.build_cg_html(manifest, td)

        out = _out_dir() / "t2vn_scenes"
        out.mkdir(parents=True, exist_ok=True)
        safe = scene_core.safe_name(name)
        html_path = out / f"{safe}.html"
        html_path.write_text(html, encoding="utf-8")

        we_dir = ""
        if export_wallpaper_engine:
            we_path = export_cinematic_wallpaper_engine(
                html,
                out / f"{safe}_wallpaper_engine",
                title=name,
                preview=base,
                defaults=manifest["defaults"],
            )
            we_dir = str(we_path)
        return {"ui": {"text": [str(html_path), we_dir]}, "result": (str(html_path), we_dir)}


def _make_face_rgba(base_size: tuple[int, int], img: Any, mask: Any) -> Image.Image | None:
    """把整張重繪圖＋區域遮罩合成 RGBA 眼／口圖層（相容 T2VN_RegionPaste 輸出），若 img 本身已是 RGBA 且沒接 mask 則直接沿用。"""
    if img is None:
        return None
    pil = _to_pil(img)
    if pil.size != base_size:
        pil = pil.resize(base_size, Image.LANCZOS)
    if mask is not None:
        alpha = _mask_to_gray(mask, base_size)
        out = pil.convert("RGBA")
        out.putalpha(alpha)
        return out
    return pil.convert("RGBA")


class T2VNCinematicScenePro:
    """進階完整版雙 Pass WebGL2 動態演出場景：深度圖視差、髮衣擺動、羽化彈性遮罩、眼口重繪、差分圖層、小分鏡與全部動態曲線參數。"""

    @classmethod
    def INPUT_TYPES(cls):
        moods = [f"{cg_core.MOOD_LABELS[k]} | {k}" for k in cg_core.MOOD_IDS]
        particles = [f"{cg_core.PARTICLE_LABELS[k]} | {k}" for k in cg_core.PARTICLE_IDS]
        return {
            "required": {
                "image": ("IMAGE",),
                "name": ("STRING", {"default": "cinematic_pro"}),
                "mood": (moods, {"default": moods[0]}),
                "particle": (particles, {"default": particles[0]}),
                "fit_mode": (["auto", "fit", "cover"], {"default": "auto", "tooltip": "auto＝直圖完整顯示（9-tap 霧面補邊）、橫圖填滿"}),
                "rhythm": ("INT", {"default": 1, "min": 0, "max": 4, "tooltip": "初始律動強度（0 停 – 4 衝刺）"}),
                "rhythm_angle": ("FLOAT", {"default": 90.0, "min": 0.0, "max": 360.0, "step": 5.0, "tooltip": "律動方向角（90° 上下、30° 斜向）"}),
                "rhythm_amp": ("FLOAT", {"default": 0.014, "min": 0.002, "max": 0.045, "step": 0.001, "tooltip": "律動位移幅度"}),
                "breath_rate": ("FLOAT", {"default": 1.15, "min": 0.5, "max": 2.8, "step": 0.05, "tooltip": "呼吸頻率倍率"}),
                "jiggle_strength": ("FLOAT", {"default": 0.80, "min": 0.0, "max": 1.8, "step": 0.05, "tooltip": "彈性遮罩（elastic_mask）局部物理強度"}),
                "flutter_strength": ("FLOAT", {"default": 1.00, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "髮衣擺動（motion_mask）強度"}),
                "fx_scale": ("FLOAT", {"default": 1.0, "min": 0.4, "max": 2.2, "step": 0.05, "tooltip": "特效尺寸倍率"}),
                "export_wallpaper_engine": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "depth_map": ("IMAGE", {"tooltip": "深度圖（白＝近），可接 Depth Anything，寫入控制圖 B 通道驅動 2.5D 視差"}),
                "motion_mask": ("MASK", {"tooltip": "頭髮／衣物擺動遮罩（白＝會擺動，可接 T2VN_MotionMask）"}),
                "elastic_mask": ("MASK", {"tooltip": "局部彈性物理變形遮罩（白＝具彈性，可接 T2VN_BodyRegionDetect.elastic_mask）"}),
                "eyes_image": ("IMAGE", {"tooltip": "閉眼圖（可接 T2VN_RegionPaste 輸出的完整圖＋eye_mask，或直接接 RGBA 圖層）"}),
                "eye_mask": ("MASK", {"tooltip": "眼睛區域遮罩（搭配 eyes_image 自動合成眨眼圖層）"}),
                "mouth_image": ("IMAGE", {"tooltip": "張嘴圖（可接 T2VN_RegionPaste 輸出的完整圖＋mouth_mask，或直接接 RGBA 圖層）"}),
                "mouth_mask": ("MASK", {"tooltip": "嘴巴區域遮罩（搭配 mouth_image 自動合成說話圖層）"}),
                "diff_image_1": ("IMAGE", {"tooltip": "選用差分圖 1（例如表情或服裝差分，自動裁切差異區並加入切換按鈕）"}),
                "diff_label_1": ("STRING", {"default": "差分 1"}),
                "diff_image_2": ("IMAGE", {"tooltip": "選用差分圖 2"}),
                "diff_label_2": ("STRING", {"default": "差分 2"}),
                "closeup_image": ("IMAGE", {"tooltip": "選用小分鏡圖（Cut-in 獨立顯示於角落）"}),
                "timeline_json": ("STRING", {"default": "", "tooltip": "接 T2VN_TimelinePreset 輸出，或填 JSON"}),
                "anchors_json": ("STRING", {"default": "", "tooltip": "接 T2VN_BodyRegionDetect 或 T2VN_FaceDetect 的 JSON"}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("html_path", "wallpaper_engine_dir")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def run(
        self,
        image,
        name: str,
        mood: str,
        particle: str,
        fit_mode: str = "auto",
        rhythm: int = 1,
        rhythm_angle: float = 90.0,
        rhythm_amp: float = 0.014,
        breath_rate: float = 1.15,
        jiggle_strength: float = 0.80,
        flutter_strength: float = 1.00,
        fx_scale: float = 1.0,
        export_wallpaper_engine: bool = False,
        depth_map=None,
        motion_mask=None,
        elastic_mask=None,
        eyes_image=None,
        eye_mask=None,
        mouth_image=None,
        mouth_mask=None,
        diff_image_1=None,
        diff_label_1: str = "差分 1",
        diff_image_2=None,
        diff_label_2: str = "差分 2",
        closeup_image=None,
        timeline_json: str = "",
        anchors_json: str = "",
    ):
        base = _to_pil(image).convert("RGB")
        mood_id = mood.split("|")[-1].strip()
        if mood_id not in cg_core.MOOD_IDS:
            mood_id = "neutral"
        part_id = particle.split("|")[-1].strip()
        if part_id not in cg_core.PARTICLE_IDS:
            part_id = "none"
        eff_fit = ("fit" if base.height > base.width else "cover") if fit_mode == "auto" else fit_mode

        anchors, face_box = _parse_anchors(anchors_json)
        cams = _default_cameras(base.width, base.height, face_box)

        tl_preset = ""
        tl_phases: list[dict[str, Any]] = []
        tl_title = ""
        if timeline_json and timeline_json.strip():
            try:
                t_obj = json.loads(timeline_json)
                if isinstance(t_obj, list):
                    tl_phases = t_obj
                    tl_preset = "custom_timeline"
                elif isinstance(t_obj, dict):
                    tl_preset = str(t_obj.get("preset") or "")
                    tl_title = str(t_obj.get("title") or "")
                    if isinstance(t_obj.get("phases"), list):
                        tl_phases = t_obj["phases"]
            except ValueError:
                pass

        all_presets = all_timelines()
        with tempfile.TemporaryDirectory(prefix="t2vn_cinematic_pro_") as tmp:
            td = Path(tmp)
            base.save(td / "source.png", "PNG")
            manifest: dict[str, Any] = {
                "format_version": 1,
                "id": cg_core.safe_id(name or "cinematic_pro", "scene"),
                "title": name or "Cinematic Scene Pro",
                "base": "source.png",
                "track": "drama",
                "enable_timeline": True,
                "loop_presets": all_presets,
                "cameras": cams,
                "defaults": {
                    "fit_mode": eff_fit,
                    "mood": mood_id,
                    "particle": part_id,
                    "breathe": True,
                    "breath_rate": round(max(0.5, min(2.8, float(breath_rate))), 2),
                    "blink": eyes_image is not None,
                    "rhythm": max(0, min(4, int(rhythm))),
                    "rhythm_angle": round(float(rhythm_angle) % 360.0, 1),
                    "rhythm_amp": round(max(0.002, min(0.045, float(rhythm_amp))), 4),
                    "jiggle": round(max(0.0, min(1.8, float(jiggle_strength))), 2) if elastic_mask is not None else 0.0,
                    "flutter": round(max(0.0, min(2.0, float(flutter_strength))), 2),
                    "timeline_preset": tl_preset,
                    "loop_timeline": tl_phases,
                    "loop_title": tl_title,
                    "fx_anchors": anchors,
                    "fx_scale": round(max(0.4, min(2.2, float(fx_scale))), 2),
                    "face_box": face_box,
                    "mode": "gallery",
                },
                "groups": [],
                "script": [],
            }
            if depth_map is not None:
                _to_pil(depth_map).convert("L").resize(base.size, Image.BILINEAR).save(td / "depth.png", "PNG")
                manifest["depth_map"] = "depth.png"
            if motion_mask is not None:
                _mask_to_gray(motion_mask, base.size).save(td / "motion.png", "PNG")
                manifest["motion_mask"] = "motion.png"
            if elastic_mask is not None:
                _mask_to_gray(elastic_mask, base.size).save(td / "jiggle.png", "PNG")
                manifest["jiggle_mask"] = "jiggle.png"

            face_map: dict[str, str] = {}
            eyes_rgba = _make_face_rgba(base.size, eyes_image, eye_mask)
            if eyes_rgba is not None:
                eyes_rgba.save(td / "eyes.png", "PNG")
                face_map["eyes"] = "eyes.png"
            mouth_rgba = _make_face_rgba(base.size, mouth_image, mouth_mask)
            if mouth_rgba is not None:
                mouth_rgba.save(td / "mouth.png", "PNG")
                face_map["mouth"] = "mouth.png"
            if face_map:
                manifest["face"] = face_map

            # 選用差分圖層（自動差異裁切）
            diff_items: list[dict[str, Any]] = []
            for idx, (d_im, d_lbl) in enumerate(((diff_image_1, diff_label_1), (diff_image_2, diff_label_2)), start=1):
                if d_im is not None:
                    fname = f"diff_{idx}.png"
                    _to_pil(d_im).convert("RGB").resize(base.size, Image.LANCZOS).save(td / fname, "PNG")
                    diff_items.append({"id": f"diff_{idx}", "label": (d_lbl or f"差分 {idx}").strip(), "file": fname})
            if diff_items:
                manifest["groups"] = [{
                    "id": "variants",
                    "label": "畫面差分",
                    "mode": "single",
                    "items": [{"id": "base", "label": "原圖", "file": None}] + diff_items,
                }]

            if closeup_image is not None:
                _to_pil(closeup_image).convert("RGB").save(td / "closeup_1.png", "PNG")
                manifest["closeups"] = [{"id": "cutin_1", "file": "closeup_1.png", "style": "corner", "x": 0.80, "y": 0.24, "size": 0.34}]

            html = cg_core.build_cg_html(manifest, td)

        out = _out_dir() / "t2vn_scenes"
        out.mkdir(parents=True, exist_ok=True)
        safe = scene_core.safe_name(name)
        html_path = out / f"{safe}.html"
        html_path.write_text(html, encoding="utf-8")

        we_dir = ""
        if export_wallpaper_engine:
            we_path = export_cinematic_wallpaper_engine(
                html,
                out / f"{safe}_wallpaper_engine",
                title=name,
                preview=base,
                defaults=manifest["defaults"],
            )
            we_dir = str(we_path)
        return {"ui": {"text": [str(html_path), we_dir]}, "result": (str(html_path), we_dir)}


NODE_CLASS_MAPPINGS = {
    "T2VN_CinematicScene": T2VNCinematicScene,
    "T2VN_CinematicScenePro": T2VNCinematicScenePro,
    "T2VN_TimelinePreset": T2VNTimelinePreset,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "T2VN_CinematicScene": "Cinematic Scene (Dual-Pass FX & Timeline) / 進階演出場景（特效與時間軸）/ シネマティックシーン",
    "T2VN_CinematicScenePro": "Cinematic Scene Pro (Full Masks, Depth, Diff & Cut-in) / 進階演出場景 Pro（完整遮罩、深度、差分與小分鏡）/ シネマティックシーン Pro",
    "T2VN_TimelinePreset": "Timeline Loop Preset / 循環時間軸預設 / タイムラインプリセット",
}
