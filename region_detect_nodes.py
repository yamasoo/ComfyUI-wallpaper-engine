"""ComfyUI 節點：角色臉部與身體區域自動偵測（臉／眼／口／頰／胸／臀／焦點區＋羽化彈性遮罩）。

純 onnxruntime + Pillow + numpy（CPU 可跑，零 VRAM）：
- 臉／眼／口／雙頰：使用既有動漫臉框模型 ``ComfyUI/models/anime_face/model.onnx``
- 身體區域與自動彈性遮罩：可選使用輕量 ONNX 模型 ``ComfyUI/models/body_parts/320n.onnx``（約 12 MB）
- 若接上 WD14 標籤或 Prompt 文字，會自動推薦最合適的循環時間軸預設 ID（``matched_preset``）
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import detect_nodes

CATEGORY = "t2vn/scene"
BODY_MODEL_URL = "https://huggingface.co/zhangsongbo365/nudenet_onnx/resolve/main/320n.onnx"

_BODY_LABELS = [
    "FEMALE_GENITALIA_COVERED",
    "FACE_FEMALE",
    "BUTTOCKS_EXPOSED",
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_BREAST_EXPOSED",
    "ANUS_EXPOSED",
    "FEET_EXPOSED",
    "BELLY_COVERED",
    "FEET_COVERED",
    "ARMPITS_COVERED",
    "ARMPITS_EXPOSED",
    "FACE_MALE",
    "BELLY_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "WARM_AREA",
    "FEMALE_BREAST_COVERED",
    "BUTTOCKS_COVERED",
]

_GROUP_MAP = {
    "FEMALE_BREAST_EXPOSED": "chest",
    "FEMALE_BREAST_COVERED": "chest",
    "FEMALE_GENITALIA_EXPOSED": "focus",
    "FEMALE_GENITALIA_COVERED": "focus",
    "MALE_GENITALIA_EXPOSED": "focus",
    "ANUS_EXPOSED": "focus",
    "BUTTOCKS_EXPOSED": "hip",
    "BUTTOCKS_COVERED": "hip",
    "BELLY_EXPOSED": "midriff",
    "FACE_FEMALE": "face",
    "FACE_MALE": "face",
}

_BODY_SESS: dict[str, Any] = {"path": "", "sess": None}


def _body_model_dirs() -> list[Path]:
    out: list[Path] = []
    env = os.environ.get("T2VN_BODY_MODEL_DIR", "").strip()
    if env:
        out.append(Path(env))
    try:
        import folder_paths  # ComfyUI

        base = Path(folder_paths.models_dir)
    except Exception:  # noqa: BLE001
        base = Path.cwd() / "models"
    out += [base / "body_parts", base / "t2vn"]
    return out


def _find_body_model(custom_path: str = "", auto_download: bool = False) -> Path | None:
    if custom_path and custom_path.strip():
        p = Path(custom_path.strip())
        if p.is_file() and p.stat().st_size > 100_000:
            return p
    for d in _body_model_dirs():
        cand = d / "320n.onnx"
        if cand.is_file() and cand.stat().st_size > 100_000:
            return cand
    if auto_download:
        import urllib.request

        dirs = _body_model_dirs()
        dest = (dirs[-2] if len(dirs) >= 2 else dirs[0]) / "320n.onnx"
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        try:
            with urllib.request.urlopen(BODY_MODEL_URL, timeout=60) as resp, open(tmp, "wb") as fh:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            if tmp.stat().st_size > 100_000:
                tmp.replace(dest)
                return dest
        except OSError:
            pass
        tmp.unlink(missing_ok=True)
    return None


def _nms(boxes: list[tuple[float, float, float, float, float, str]], iou_th: float = 0.45) -> list[dict[str, Any]]:
    boxes = sorted(boxes, key=lambda b: b[4], reverse=True)
    kept: list[tuple[float, float, float, float, float, str]] = []
    for b in boxes:
        dup = False
        for k in kept:
            if k[5] != b[5]:
                continue
            ix0, iy0 = max(b[0], k[0]), max(b[1], k[1])
            ix1, iy1 = min(b[2], k[2]), min(b[3], k[3])
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            a1 = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
            a2 = max(1e-6, (k[2] - k[0]) * (k[3] - k[1]))
            if inter / (a1 + a2 - inter + 1e-6) > iou_th:
                dup = True
                break
        if not dup:
            kept.append(b)
    return [
        {"group": g, "score": round(sc, 3), "box": [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]}
        for (x0, y0, x1, y1, sc, g) in kept
    ]


def _run_body_onnx(img: Image.Image, model_path: Path, conf: float = 0.28) -> list[dict[str, Any]]:
    try:
        import onnxruntime as ort
    except Exception:
        return []
    if _BODY_SESS["path"] != str(model_path) or _BODY_SESS["sess"] is None:
        _BODY_SESS["sess"] = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        _BODY_SESS["path"] = str(model_path)
    sess = _BODY_SESS["sess"]
    inp_name = sess.get_inputs()[0].name
    iw, ih = img.size
    size = 320
    scale = min(size / iw, size / ih)
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    resized = img.convert("RGB").resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    px_off, py_off = (size - nw) // 2, (size - nh) // 2
    canvas.paste(resized, (px_off, py_off))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, ...]
    preds = sess.run(None, {inp_name: arr})[0]
    if preds.ndim == 3:
        preds = np.transpose(preds[0], (1, 0))
    raw: list[tuple[float, float, float, float, float, str]] = []
    for row in preds:
        scores = row[4:]
        if len(scores) == 0:
            continue
        cls_id = int(np.argmax(scores))
        sc = float(scores[cls_id])
        if sc < conf or cls_id >= len(_BODY_LABELS):
            continue
        group = _GROUP_MAP.get(_BODY_LABELS[cls_id])
        if not group:
            continue
        cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        x0 = max(0.0, min(1.0, ((cx - bw / 2) - px_off) / nw))
        y0 = max(0.0, min(1.0, ((cy - bh / 2) - py_off) / nh))
        x1 = max(0.0, min(1.0, ((cx + bw / 2) - px_off) / nw))
        y1 = max(0.0, min(1.0, ((cy + bh / 2) - py_off) / nh))
        if x1 - x0 > 0.01 and y1 - y0 > 0.01:
            raw.append((x0, y0, x1, y1, sc, group))
    return _nms(raw)


def _boxes_to_mask(w: int, h: int, boxes: list[list[float]], *, ellipse: bool = True, feather: float = 0.03) -> np.ndarray:
    im = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(im)
    for b in boxes:
        x0, y0, x1, y1 = int(b[0] * w), int(b[1] * h), int(b[2] * w), int(b[3] * h)
        rect = [x0, y0, max(x0 + 2, x1), max(y0 + 2, y1)]
        if ellipse:
            draw.ellipse(rect, fill=255)
        else:
            draw.rectangle(rect, fill=255)
    rad = max(0, int(round(min(w, h) * feather)))
    if boxes and rad > 0:
        im = im.filter(ImageFilter.GaussianBlur(radius=rad))
    return np.asarray(im, dtype=np.float32) / 255.0


def _to_mask_tensor(arr: np.ndarray):
    try:
        import torch

        return torch.from_numpy(arr[None, ...])
    except Exception:
        return arr[None, ...]


def match_timeline_from_tags(text: str) -> str:
    """依 WD14 標籤或 Prompt 關鍵字推薦最合適的循環時間軸預設 ID。"""
    s = (text or "").lower()
    if not s.strip():
        return "escalate_cycle"
    if any(k in s for k in ("from behind", "doggystyle", "bent over", "all fours", "action", "running", "slash")):
        return "diagonal_rush"
    if any(k in s for k in ("straddling", "cowgirl", "girl on top", "riding", "jumping", "bounce")):
        return "vertical_bounce"
    if any(k in s for k in ("closeup", "close-up", "face focus", "portrait", "oral", "kiss")):
        return "closeup_pulse"
    if any(k in s for k in ("lying", "on back", "missionary", "embrace", "hug")):
        return "deep_press"
    if any(k in s for k in ("afterglow", "sleeping", "resting", "peaceful", "calm")):
        return "afterglow_calm"
    if any(k in s for k in ("climax", "intense", "burst", "explosion", "rush")):
        return "peak_burst"
    if any(k in s for k in ("tease", "shy", "blush", "embarrassed", "gentle")):
        return "gentle_tease"
    return "escalate_cycle"


class T2VNBodyRegionDetect:
    """一次偵測角色臉部五官（臉／眼／口／頰）與身體區域（胸／臀／焦點／羽化彈性遮罩），並依標籤推薦時間軸預設。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "confidence": ("FLOAT", {"default": 0.28, "min": 0.1, "max": 0.9, "step": 0.02}),
                "elastic_feather": ("FLOAT", {"default": 0.035, "min": 0.005, "max": 0.12, "step": 0.005, "tooltip": "彈性遮罩羽化比例（避免邊緣撕裂）"}),
                "enable_body_model": ("BOOLEAN", {"default": True, "tooltip": "啟用 models/body_parts/320n.onnx 偵測胸／臀／焦點區並自動生成彈性遮罩"}),
                "auto_download": ("BOOLEAN", {"default": False, "tooltip": "缺少 ONNX 模型時自動下載到 ComfyUI/models/"}),
            },
            "optional": {
                "tags_or_prompt": ("STRING", {"default": "", "multiline": False, "tooltip": "可接 WD14 Tagger 輸出或輸入原圖 Prompt，自動推薦 matched_preset"}),
                "body_model_path": ("STRING", {"default": "", "tooltip": "自訂 320n.onnx 路徑（留空自動搜尋 ComfyUI/models/body_parts/）"}),
            },
        }

    RETURN_TYPES = ("STRING", "MASK", "MASK", "MASK", "MASK", "MASK", "MASK", "MASK", "MASK", "STRING")
    RETURN_NAMES = (
        "anchors_json",
        "elastic_mask",
        "face_mask",
        "eyes_mask",
        "mouth_mask",
        "cheeks_mask",
        "chest_mask",
        "hip_mask",
        "focus_mask",
        "matched_preset",
    )
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(
        self,
        image,
        confidence: float = 0.28,
        elastic_feather: float = 0.035,
        enable_body_model: bool = True,
        auto_download: bool = False,
        tags_or_prompt: str = "",
        body_model_path: str = "",
    ):
        arr = image.detach().cpu().numpy() if hasattr(image, "detach") else np.asarray(image)
        if arr.ndim == 4:
            arr = arr[0]
        rgb = np.clip(arr[..., :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)
        h, w = rgb.shape[:2]
        pil = Image.fromarray(rgb, "RGB")

        parts: dict[str, list[list[float]]] = {}
        # 1. 動漫臉部＋五官比例推算
        face_models = detect_nodes.find_models()
        face_path = detect_nodes.resolve_model(face_models[0]) if face_models else None
        if face_path is None and auto_download:
            try:
                face_path = detect_nodes.download_model()
            except Exception:
                face_path = None
        if face_path is not None:
            try:
                faces = detect_nodes.detect_faces(rgb, face_path, detect_nodes.DEFAULT_THRESHOLD, detect_nodes.DEFAULT_IOU)
                if faces:
                    bx = faces[0]["box"]
                    fx0, fy0, fx1, fy1 = round(bx[0] / w, 4), round(bx[1] / h, 4), round(bx[2] / w, 4), round(bx[3] / h, 4)
                    parts["face"] = [[fx0, fy0, fx1, fy1]]
                    fw, fh = fx1 - fx0, fy1 - fy0
                    for pk, (px0, py0, px1, py1) in detect_nodes.PARTS.items():
                        parts[pk] = [[
                            round(fx0 + fw * px0, 4),
                            round(fy0 + fh * py0, 4),
                            round(fx0 + fw * px1, 4),
                            round(fy0 + fh * py1, 4),
                        ]]
            except Exception:
                pass

        # 2. 可選身體區域 ONNX 偵測
        body_path = _find_body_model(body_model_path, auto_download=auto_download) if enable_body_model else None
        if body_path is not None:
            for det in _run_body_onnx(pil, body_path, conf=float(confidence)):
                parts.setdefault(det["group"], []).append(det["box"])

        # 3. 推算特效錨點（blush / loupe / splash）
        anchors: dict[str, list[float]] = {}
        if parts.get("cheeks"):
            b = parts["cheeks"][0]
            anchors["blush"] = [round((b[0] + b[2]) / 2, 3), round((b[1] + b[3]) / 2, 3)]
        elif parts.get("face"):
            b = parts["face"][0]
            anchors["blush"] = [round((b[0] + b[2]) / 2, 3), round(b[1] + (b[3] - b[1]) * 0.6, 3)]

        if parts.get("focus"):
            b = parts["focus"][0]
            anchors["loupe"] = [round((b[0] + b[2]) / 2, 3), round((b[1] + b[3]) / 2, 3)]
            anchors["splash"] = [round((b[0] + b[2]) / 2, 3), round(max(0.05, b[1]), 3)]
        elif parts.get("chest"):
            b = parts["chest"][0]
            anchors["loupe"] = [round((b[0] + b[2]) / 2, 3), round((b[1] + b[3]) / 2, 3)]
            anchors["splash"] = [round((b[0] + b[2]) / 2, 3), round((b[1] + b[3]) / 2, 3)]

        matched = match_timeline_from_tags(tags_or_prompt)
        payload = {
            "fx_anchors": anchors,
            "face_box": parts["face"][0] if parts.get("face") else None,
            "parts": parts,
            "matched_preset": matched,
        }
        elastic_boxes = parts.get("chest", []) + parts.get("hip", [])
        return (
            json.dumps(payload, ensure_ascii=False),
            _to_mask_tensor(_boxes_to_mask(w, h, elastic_boxes, ellipse=True, feather=float(elastic_feather))),
            _to_mask_tensor(_boxes_to_mask(w, h, parts.get("face", []), ellipse=False, feather=0.01)),
            _to_mask_tensor(_boxes_to_mask(w, h, parts.get("eyes", []), ellipse=False, feather=0.006)),
            _to_mask_tensor(_boxes_to_mask(w, h, parts.get("mouth", []), ellipse=False, feather=0.006)),
            _to_mask_tensor(_boxes_to_mask(w, h, parts.get("cheeks", []), ellipse=True, feather=0.015)),
            _to_mask_tensor(_boxes_to_mask(w, h, parts.get("chest", []), ellipse=True, feather=float(elastic_feather))),
            _to_mask_tensor(_boxes_to_mask(w, h, parts.get("hip", []), ellipse=True, feather=float(elastic_feather))),
            _to_mask_tensor(_boxes_to_mask(w, h, parts.get("focus", []), ellipse=True, feather=float(elastic_feather))),
            matched,
        )


NODE_CLASS_MAPPINGS = {
    "T2VN_BodyRegionDetect": T2VNBodyRegionDetect,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "T2VN_BodyRegionDetect": "Body & Face Region Detect (Auto Masks) / 臉部與身體區域偵測（全遮罩＋彈性遮罩）/ 顔・身体領域検出",
}
