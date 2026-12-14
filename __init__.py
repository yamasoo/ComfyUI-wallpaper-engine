"""ComfyUI-wallpaper-engine：把背景、人物與特效組成動態場景（單檔 WebGL2 HTML、Wallpaper Engine 專案、可無縫循環的影片）。"""
import importlib
from pathlib import Path

from .cinematic_nodes import (
    NODE_CLASS_MAPPINGS as _CINEMATIC_CLASSES,
    NODE_DISPLAY_NAME_MAPPINGS as _CINEMATIC_NAMES,
)
from .nodes import NODE_CLASS_MAPPINGS as _ALL
from .region_detect_nodes import (
    NODE_CLASS_MAPPINGS as _REGION_CLASSES,
    NODE_DISPLAY_NAME_MAPPINGS as _REGION_NAMES,
)

PUBLIC = {
    "T2VN_SceneMaps": "Scene Maps / 場景地圖 / シーンマップ",
    "T2VN_SceneBuild": "Scene Build (Background + Character) / 場景組裝（背景＋角色）/ シーン組み立て（背景＋キャラ）",
    "T2VN_SceneConfig": "Scene Config / 場景設定 / シーン設定",
    "T2VN_SceneBuildWhole": "Scene Build (Whole Image) / 場景組裝（整張圖）/ シーン組み立て（一枚絵）",
    "T2VN_SceneRender": "Scene Render (Video/GIF/Image) / 場景渲染 / シーンレンダリング",
    "T2VN_SceneExportWE": "Export Wallpaper Engine Project / 匯出 Wallpaper Engine 專案 / Wallpaper Engine 出力",
    "T2VN_MotionMask": "Motion Mask Cleanup / 擺動遮罩整理 / 揺れマスク整理",
    "T2VN_FaceCrop": "Face Crop (Upright) / 臉部轉正裁切 / 顔の正立切り出し",
    "T2VN_FacePaste": "Face Paste / 臉部貼回 / 顔の貼り戻し",
    "T2VN_MaskRefine": "Mask Color Refine / 遮罩色彩精修 / マスク色精密化",
    "T2VN_RegionCrop": "Region Crop (any shape) / 區域裁切（任意形狀）/ 領域の切り出し（任意の形）",
    "T2VN_RegionPaste": "Region Paste (diff image / eyes & mouth) / 區域貼回（差分圖、眼口）/ 領域の貼り戻し（差分画像・目口）",
    "T2VN_FaceDetect": "Face Detect (anime: face / eyes / mouth / cheeks masks) / 臉部偵測（動漫：臉、眼、口、臉頰遮罩）/ 顔検出（アニメ：顔・目・口・頬マスク）",
    "T2VN_SubjectCutout": "Subject Cutout (subject / weapon / foe) / 主體切出（主體、武器、對手）/ 被写体の切り抜き（本体・武器・相手）",
}
NODE_CLASS_MAPPINGS = {k: v for k, v in _ALL.items() if k in PUBLIC}
NODE_DISPLAY_NAME_MAPPINGS = dict(PUBLIC)

NODE_CLASS_MAPPINGS.update(_CINEMATIC_CLASSES)
NODE_DISPLAY_NAME_MAPPINGS.update(_CINEMATIC_NAMES)
NODE_CLASS_MAPPINGS.update(_REGION_CLASSES)
NODE_DISPLAY_NAME_MAPPINGS.update(_REGION_NAMES)

# 可選的本機擴充掛載點（local_ext/ 已加入 .gitignore，僅在本機存在時自動載入）
if (Path(__file__).resolve().parent / "local_ext" / "nodes.py").is_file():
    try:
        _local = importlib.import_module(".local_ext.nodes", __name__)
        NODE_CLASS_MAPPINGS.update(getattr(_local, "NODE_CLASS_MAPPINGS", {}))
        NODE_DISPLAY_NAME_MAPPINGS.update(getattr(_local, "NODE_DISPLAY_NAME_MAPPINGS", {}))
    except Exception as _exc:  # noqa: BLE001
        print(f"[ComfyUI-wallpaper-engine] local_ext load skipped: {_exc}")

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
