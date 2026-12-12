"""ComfyUI-wallpaper-engine：把背景、人物與特效組成動態場景（單檔 WebGL2 HTML、Wallpaper Engine 專案、可無縫循環的影片）。"""
from .nodes import NODE_CLASS_MAPPINGS as _ALL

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
    "T2VN_MaskRefine": "Mask Color Refine / 遮罩色彩精修 / マスク色精密化"
}
NODE_CLASS_MAPPINGS = {k: v for k, v in _ALL.items() if k in PUBLIC}
NODE_DISPLAY_NAME_MAPPINGS = dict(PUBLIC)
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
