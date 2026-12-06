# -*- coding: utf-8 -*-
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import json
import time
import math
import base64
import hashlib
import threading
import queue
import datetime
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from PyQt5 import QtCore, QtGui, QtWidgets

try:
    import cv2
    cv2.setNumThreads(2)
except Exception:
    cv2 = None

try:
    import torch
    torch.set_num_threads(min(4, max(1, (os.cpu_count() or 4) // 2)))
except Exception:
    torch = None

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

try:
    import requests
except Exception:
    requests = None

try:
    import face_recognition
except Exception:
    face_recognition = None

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:
    Image = None
    ImageDraw = None
    ImageFont = None

try:
    import sounddevice as sd
except Exception:
    sd = None

try:
    from scipy.io import wavfile
except Exception:
    wavfile = None


# ================== CẤU HÌNH TẬP TRUNG (CONFIG) ==================
PERF_PROFILES = {
    "eco":      {"INFER_FPS": 5,  "imgsz_pose": 640,  "imgsz_phone": 640,  "PHONE_EVERY": 4, "FACE_PER_CYCLE": 1},
    "balanced": {"INFER_FPS": 8,  "imgsz_pose": 1024, "imgsz_phone": 1024, "PHONE_EVERY": 3, "FACE_PER_CYCLE": 2},
    "quality":  {"INFER_FPS": 10, "imgsz_pose": 1280, "imgsz_phone": 1280, "PHONE_EVERY": 2, "FACE_PER_CYCLE": 3},
}

CONFIG = {
    "PERF_PROFILE": "balanced",  # "eco" | "balanced" | "quality"
    "INFER_FPS_MIN": 3,
    "INFER_FPS_MAX": 12,
    "UI_TIMER_MS": 33,           # ~30 FPS UI
    "SIDEBAR_UPDATE_HZ": 3,
    "EXECUTOR_WORKERS": 2,
    "EXECUTOR_MAX_PENDING": 8,

    # YOLO Pose + Phone
    "POSE_MODEL": "yolo11s-pose.pt",
    "PHONE_MODEL": "yolo11s.pt",
    "POSE_CONF": 0.20,
    "POSE_IOU": 0.55,
    "POSE_MAX_W": 1280,
    "TRACKER_YAML": os.path.join(os.path.dirname(os.path.abspath(__file__)), "custom_bytetrack.yaml"),
    "PHONE_CONF": 0.22,
    "PERSON_FUSION_IOU": 0.3,   # Ngưỡng IoU để bổ sung person bị bỏ sót
    "PHONE_TTL": 1.0,
    "PHONE_EXPAND": 1.3,
    "WRIST_RADIUS_RATIO": 0.6,
    "PHONE_SECONDS": 1.5,

    # Pose angles & state machine
    "KEYPOINT_CONF": 0.5,
    "YAW_WARN_DEG": 38.0,
    "PITCH_WARN_DEG": -28.0,
    "PITCH_SCALE": 60.0,         # Hệ số quy đổi (eye_mid.y - ear_mid.y)/ear_dist -> độ (cúi = âm)
    "PITCH_OFFSET": 0.0,
    "WARN_SECONDS": 3.0,
    "EXIT_RATIO": 0.85,
    "EXIT_SECONDS": 1.0,
    "EMA_BBOX_ALPHA": 0.4,
    "EMA_ANGLE_ALPHA": 0.4,

    # Tracking & Re-link
    "RE_LINK_IOU": 0.5,
    "RE_LINK_MAX_AGE": 3.0,
    "TRACK_EXPIRE_SEC": 60.0,

    # Face recognition (trên crop đầu)
    "FACE_DIST_THRESH": 0.48,
    "FACE_RETRY_SEC": 1.2,
    "FACE_MIN_AGE_FRAMES": 5,
    "FACE_LOCK_VOTES": 3,
    "FACE_CROP_EXPAND": 1.6,
    "FACE_CROP_TARGET": 180,
    "FACE_MIN_CROP_PX": 40,
    "FACE_MAX_IMPORT_SIDE": 1600,

    # Gemini Set-of-Mark
    "GEMINI_ENABLED": True,
    "GEMINI_COOLDOWN": 20.0,
    "GEMINI_TIMEOUT": 20.0,
    "GEMINI_MAX_RETRY": 1,
    "GEMINI_TTL": 20.0,
    "GEMINI_EXEMPT_NORMAL_SEC": 45.0,
    "GEMINI_MAX_IMG_W": 1280,
    "GEMINI_JPEG_Q": 80,

    # Evidence & Web Sync
    "EVID_JPEG_Q": 90,
    "EVID_PROB_THRESH": 0.35,
    "WEB_UPLOAD_COOLDOWN": 60.0,
}

def get_profile():
    return PERF_PROFILES.get(CONFIG["PERF_PROFILE"], PERF_PROFILES["balanced"])



APP_NAME = "Giam sat vi pham hoc sinh"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FILE_KEY = os.path.join(BASE_DIR, "key")

DB_FACE_JSON = os.path.join(BASE_DIR, "face_db.json")
DB_FACE_DIR = os.path.join(BASE_DIR, "face_samples")
DB_FACE_CACHE = os.path.join(BASE_DIR, "face_enc_cache.npy")

EVID_DIR = os.path.join(BASE_DIR, "evidence")
AUDIO_DIR = os.path.join(BASE_DIR, "audio_evidence")

SCHOOL_LOGO = os.path.join(BASE_DIR, "school_logo.png")

BASE_URL = "https://iotvisionsolution.com/app/giamsaths"
API_FILE = "api.php"
API_URL = BASE_URL.rstrip("/") + "/" + API_FILE

GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

TIMEOUT_SEC = 25

FPS_CAP = 18

ANALYZE_EVERY_SEC = 10.0  # MỖI 10 GIÂY PHÂN TÍCH 1 LẦN
FACE_EVERY_SEC = 0.45
FACE_RESIZE = 1.0

AI_FRAME_MAX_W = 960

NGUONG_CONF_BAO_NGAY = 0.01  # không dùng cho log nghi ngờ, chỉ giữ cho đủ tham số

AUDIO_RECORD_SEC = 10
AUDIO_SR = 16000

HANH_VI_KEYS = [
    "ngu_trong_gio_hoc",
    "dung_dien_thoai_trong_gio_hoc",
    "noi_chuyen_rieng_trong_gio_hoc",
    "danh_nhau_bat_ky_dau",
    "hut_thuoc",
    "di_hoc_muon"
]

HANH_VI_LABEL = {
    "ngu_trong_gio_hoc": "ngủ trong giờ học",
    "dung_dien_thoai_trong_gio_hoc": "dùng điện thoại trong giờ học",
    "noi_chuyen_rieng_trong_gio_hoc": "nói chuyện riêng trong giờ học",
    "danh_nhau_bat_ky_dau": "đánh nhau bất kỳ đâu",
    "hut_thuoc": "hút thuốc",
    "di_hoc_muon": "đi học muộn"
}

HANH_VI_AUDIO_KEYS = [
    "ban_luan_bai",
    "noi_chuyen_rieng",
    "cai_nhau",
    "im_lang"
]

HANH_VI_AUDIO_LABEL = {
    "ban_luan_bai": "bàn luận bài",
    "noi_chuyen_rieng": "nói chuyện riêng",
    "cai_nhau": "cãi nhau",
    "im_lang": "im lặng"
}

LICH_HOC = {
    "mon": [
        {"bat_dau": "07:00", "ket_thuc": "11:00"},
        {"bat_dau": "13:00", "ket_thuc": "17:00"},
    ],
    "tue": [
        {"bat_dau": "07:00", "ket_thuc": "11:00"},
        {"bat_dau": "13:00", "ket_thuc": "17:00"},
    ],
    "wed": [
        {"bat_dau": "07:00", "ket_thuc": "11:00"},
        {"bat_dau": "13:00", "ket_thuc": "17:00"},
    ],
    "thu": [
        {"bat_dau": "07:00", "ket_thuc": "11:00"},
        {"bat_dau": "13:00", "ket_thuc": "17:00"},
    ],
    "fri": [
        {"bat_dau": "07:00", "ket_thuc": "11:00"},
        {"bat_dau": "13:00", "ket_thuc": "17:00"},
    ],
    "sat": [
        {"bat_dau": "07:00", "ket_thuc": "11:00"},
    ],
    "sun": []
}

MAP_THU = {
    0: "mon",
    1: "tue",
    2: "wed",
    3: "thu",
    4: "fri",
    5: "sat",
    6: "sun"
}


def dbg(*a):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print("[DEBUG]", ts, *a, flush=True)


def dam_bao_thu_muc():
    for p in [DB_FACE_DIR, EVID_DIR, AUDIO_DIR]:
        if not os.path.isdir(p):
            os.makedirs(p, exist_ok=True)


def doc_file_key():
    default_key = os.environ.get("GEMINI_API_KEY", "").strip()
    try:
        if os.path.isfile(FILE_KEY):
            with open(FILE_KEY, "r", encoding="utf-8") as f:
                k = f.read().strip()
                if k.startswith("AIzaSy"):
                    return k
    except Exception as e:
        dbg("doc key loi", e)
    return default_key


def doc_json(path, mac_dinh):
    try:
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception as e:
        dbg("doc_json loi", path, e)
    return mac_dinh


def ghi_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def parse_ai_json_text(txt):
    if not isinstance(txt, str):
        return None
    s = txt.strip()
    if s.startswith("```"):
        s = s.strip("`").strip()
        if s.lower().startswith("json"):
            s = s[4:].lstrip()
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    core = s[start:end + 1]
    try:
        return json.loads(core)
    except Exception as e:
        dbg("parse_ai_json_text loi", e)
        return None


def time_str_now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def gio_phut_now():
    return datetime.datetime.now().strftime("%H:%M")


def hm_to_min(hm):
    try:
        hh, mm = hm.split(":")
        return int(hh) * 60 + int(mm)
    except Exception:
        return 0


def la_trong_khung_gio(khung_list, hm):
    now_m = hm_to_min(hm)
    for k in khung_list:
        bd = k.get("bat_dau", "")
        kt = k.get("ket_thuc", "")
        bd_m = hm_to_min(bd)
        kt_m = hm_to_min(kt)
        if bd_m <= now_m <= kt_m:
            return True
    return False


def la_gio_hoc_hien_tai():
    thu = MAP_THU.get(datetime.datetime.now().weekday(), "mon")
    khung = LICH_HOC.get(thu, [])
    hm = gio_phut_now()
    return la_trong_khung_gio(khung, hm)


def phan_loai_thoi_diem():
    if la_gio_hoc_hien_tai():
        return "gio_hoc"
    return "ngoai_gio"


def anh_to_base64_jpg(frame_bgr, quality=85):
    if cv2 is None or frame_bgr is None:
        return ""
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def scale_frame_for_ai(frame_bgr):
    if frame_bgr is None:
        return None
    h, w = frame_bgr.shape[:2]
    if w <= AI_FRAME_MAX_W:
        return frame_bgr
    r = AI_FRAME_MAX_W / float(w)
    nh = max(120, int(h * r))
    nw = max(120, int(w * r))
    try:
        return cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    except Exception:
        return frame_bgr


def save_evidence_image(frame_bgr, prefix="hanhvi"):
    if cv2 is None or frame_bgr is None:
        return ""
    date_dir = datetime.datetime.now().strftime("%Y%m%d")
    out_dir = os.path.join(EVID_DIR, date_dir)
    os.makedirs(out_dir, exist_ok=True)
    name = f"{prefix}_{datetime.datetime.now().strftime('%H%M%S')}_{int(time.time()*1000)%100000}.jpg"
    path = os.path.join(out_dir, name)
    try:
        cv2.imwrite(path, frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(CONFIG["EVID_JPEG_Q"])])
        dbg("LUU ANH", path)
        return path
    except Exception as e:
        dbg("luu anh minh chung loi", e)
        return ""


def save_audio_wav(samples, sr=AUDIO_SR, prefix="audio"):
    if wavfile is None or samples is None:
        dbg("khong co wavfile hoac samples rong")
        return ""
    date_dir = datetime.datetime.now().strftime("%Y%m%d")
    out_dir = os.path.join(AUDIO_DIR, date_dir)
    os.makedirs(out_dir, exist_ok=True)
    name = f"{prefix}_{datetime.datetime.now().strftime('%H%M%S')}_{int(time.time()*1000)%100000}.wav"
    path = os.path.join(out_dir, name)
    try:
        arr = np.asarray(samples, dtype=np.float32)
        arr_i16 = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
        wavfile.write(path, sr, arr_i16)
        dbg("LUU AM", path)
        return path
    except Exception as e:
        dbg("luu am thanh loi", e)
        return ""


def read_file_base64(path):
    try:
        if not path or not os.path.isfile(path):
            return ""
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except Exception:
        return ""


_PIL_FONT_CACHE: Dict[int, Any] = {}


def lay_font_arial(size=20):
    if ImageFont is None:
        return None
    if size in _PIL_FONT_CACHE:
        return _PIL_FONT_CACHE[size]
    uu_tien = [
        os.path.join(BASE_DIR, "arial.ttf"),
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "C:\\Windows\\Fonts\\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    ]
    for p in uu_tien:
        try:
            if os.path.isfile(p):
                f = ImageFont.truetype(p, size=size)
                _PIL_FONT_CACHE[size] = f
                return f
        except Exception:
            pass
    try:
        f = ImageFont.load_default()
        _PIL_FONT_CACHE[size] = f
        return f
    except Exception:
        return None


class LatestSlot:
    """Slot giữ duy nhất giá trị mới nhất, an toàn đa luồng, không hàng đợi dài."""
    def __init__(self):
        self._lock = threading.Lock()
        self._val = None
        self._seq = 0

    def set(self, val):
        with self._lock:
            self._val = val
            self._seq += 1
            return self._seq

    def get(self):
        with self._lock:
            return self._seq, self._val

    def get_if_new(self, last_seq: int):
        with self._lock:
            if self._seq != last_seq:
                return self._seq, self._val
            return last_seq, None

    def clear(self):
        with self._lock:
            self._val = None
            self._seq += 1


class BoundedExecutor:
    """ThreadPoolExecutor có giới hạn số việc đang chờ; đầy thì bỏ việc mới, không chặn."""
    def __init__(self, max_workers=2, max_pending=8):
        self._pool = ThreadPoolExecutor(max_workers=max_workers)
        self._max_pending = max_pending
        self._lock = threading.Lock()
        self._pending = 0
        self._closed = False

    def pending_count(self) -> int:
        with self._lock:
            return self._pending

    def submit_nowait(self, fn, *args, **kwargs) -> bool:
        with self._lock:
            if self._closed or self._pending >= self._max_pending:
                return False
            self._pending += 1

        def _wrapped():
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                dbg("EXECUTOR_ERR", e)
            finally:
                with self._lock:
                    self._pending = max(0, self._pending - 1)

        try:
            self._pool.submit(_wrapped)
            return True
        except Exception:
            with self._lock:
                self._pending = max(0, self._pending - 1)
            return False

    def shutdown(self, wait=False):
        with self._lock:
            self._closed = True
        try:
            self._pool.shutdown(wait=wait)
        except Exception:
            pass


@dataclass
class TrackState:
    track_id: int
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2) trên khung gốc
    smooth_bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    role: str = "student"                    # "student" | "teacher"
    ma_hs: str = ""
    ten_hs: str = ""
    lop: str = ""
    locked: bool = False
    status: str = "NORMAL"                   # "NORMAL" | "WARNING" | "ALERT" | "TEACHER"
    action_text: str = ""
    ma_vi_pham: str = ""
    prob: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    head_down: bool = False
    has_phone: bool = False
    phone_bbox: Optional[Tuple[float, float, float, float]] = None
    keypoints: Optional[List[Tuple[float, float, float]]] = None  # [(x, y, conf), ...]

    def display_name(self) -> str:
        if self.ten_hs:
            return self.ten_hs
        return f"HS #{self.track_id}"


STATUS_COLORS_RGB = {
    "NORMAL":  (16, 185, 129),   # xanh lá
    "WARNING": (245, 158, 11),   # vàng cam
    "ALERT":   (239, 68, 68),    # đỏ
    "TEACHER": (59, 130, 246),   # xanh dương
}


def _draw_pil_tag(draw, font, x, y, text, bg_color, max_w, max_h, above=True):
    if not text:
        return
    try:
        bbox = draw.textbbox((0, 0), text, font=font) if font else (0, 0, len(text) * 8, 18)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
    except Exception:
        tw, th = len(text) * 8, 18
    px, py = 6, 3
    if above:
        bg_top = max(0, y - (th + py * 2 + 2))
        bg_bottom = min(max_h - 1, bg_top + th + py * 2)
    else:
        bg_top = min(max_h - th - py * 2 - 1, max(0, y + 2))
        bg_bottom = min(max_h - 1, bg_top + th + py * 2)
    bg_left = max(0, min(max_w - tw - px * 2 - 1, x))
    bg_right = min(max_w - 1, bg_left + tw + px * 2)
    draw.rectangle([bg_left, bg_top, bg_right, bg_bottom], fill=bg_color)
    try:
        draw.text((bg_left + px, bg_top + py), text, fill=(255, 255, 255), font=font)
    except Exception:
        pass


def ve_khung_va_ten_pil(frame_bgr, faces, som_mode=False, hud_stats=None):
    """Vẽ bằng PIL dùng cho ảnh bằng chứng (full-res) và ảnh Set-of-Mark (#track_id).
    Hỗ trợ cả danh sách TrackState mới lẫn danh sách dict face cũ để tương thích ngược.
    """
    if cv2 is None or Image is None or ImageDraw is None or frame_bgr is None:
        return frame_bgr

    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil)
    font = lay_font_arial(18)
    font_sm = lay_font_arial(14)

    w, h = pil.size

    # Thanh HUD trên cùng cho ảnh bằng chứng (nếu không phải som_mode)
    if not som_mode and isinstance(hud_stats, dict):
        hud_txt = (
            f"SĨ SỐ: {hud_stats.get('total', 0)}  |  "
            f"BÌNH THƯỜNG: {hud_stats.get('normal', 0)}  |  "
            f"CẢNH BÁO: {hud_stats.get('warning', 0)}  |  "
            f"VI PHẠM: {hud_stats.get('alert', 0)}"
        )
        draw.rectangle([0, 0, w, 34], fill=(15, 23, 42))
        try:
            draw.text((12, 7), hud_txt, fill=(255, 255, 255), font=font)
        except Exception:
            pass

    for item in faces or []:
        if isinstance(item, TrackState):
            x1, y1, x2, y2 = item.bbox
            left = max(0, int(x1))
            top = max(0, int(y1))
            right = min(w - 1, int(x2))
            bottom = min(h - 1, int(y2))

            if som_mode:
                color = STATUS_COLORS_RGB.get(item.status, (245, 158, 11))
                draw.rectangle([left, top, right, bottom], outline=color, width=3)
                _draw_pil_tag(draw, font, left, top, f"#{item.track_id}", color, w, h, above=True)
                continue

            color = STATUS_COLORS_RGB.get(item.status, (16, 185, 129))
            draw.rectangle([left, top, right, bottom], outline=color, width=3)

            # Vẽ điểm vai (5,6) và cổ tay (9,10) nếu có
            if item.keypoints:
                for idx in (5, 6, 9, 10):
                    if idx < len(item.keypoints):
                        kx, ky, kc = item.keypoints[idx]
                        if kc >= CONFIG["KEYPOINT_CONF"]:
                            r_pt = 4
                            draw.ellipse([int(kx) - r_pt, int(ky) - r_pt, int(kx) + r_pt, int(ky) + r_pt], fill=(56, 189, 248))

            if item.phone_bbox is not None:
                px1, py1, px2, py2 = item.phone_bbox
                draw.rectangle([int(px1), int(py1), int(px2), int(py2)], outline=(239, 68, 68), width=2)

            parts = [item.display_name()]
            if item.lop:
                parts.append(item.lop)
            if item.action_text:
                parts.append(item.action_text)
            top_lbl = " | ".join(parts)
            _draw_pil_tag(draw, font, left, top, top_lbl, color, w, h, above=True)

            if item.role != "teacher":
                ang_lbl = f"Yaw {item.yaw:+.0f}° / Pitch {'Cúi' if item.head_down else f'{item.pitch:+.0f}°'}"
                _draw_pil_tag(draw, font_sm, left, bottom, ang_lbl, (30, 41, 59), w, h, above=False)
        else:
            # Tương thích ngược dict face cũ
            box = item.get("box")
            if not box or len(box) != 4:
                continue
            top, right, bottom, left = box
            top = max(0, int(top))
            right = min(w - 1, int(right))
            bottom = min(h - 1, int(bottom))
            left = max(0, int(left))
            match = bool(item.get("match"))
            ten = item.get("ten_hs", "")
            ma = item.get("ma_hs", "")
            lop = item.get("lop", "")
            if match:
                label = f"{ten}" if ten else "Co thong tin"
                if ma:
                    label += f" | {ma}"
                if lop:
                    label += f" | {lop}"
            else:
                label = "Khong khop"
            color = (16, 185, 129) if match else (255, 159, 67)
            draw.rectangle([left, top, right, bottom], outline=color, width=3)
            _draw_pil_tag(draw, font, left, top, label, color, w, h, above=True)

    out_rgb = np.array(pil)
    out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
    return out_bgr


@dataclass
class HocSinhInfo:
    ma_hs: str
    ten_hs: str
    lop: str
    role: str = "student"


class FaceDB:
    def __init__(self, db_json, db_dir, cache_npy=DB_FACE_CACHE):
        self.db_json = db_json
        self.db_dir = db_dir
        self.cache_npy = cache_npy
        self.data = {"version": 1, "students": {}}
        self._cache_lock = threading.Lock()
        self._known_mat: Optional[np.ndarray] = None
        self._known_infos: List[HocSinhInfo] = []
        self._load()
        self.load_or_rebuild_cache()

    def _load(self):
        self.data = doc_json(self.db_json, self.data)
        if "students" not in self.data or not isinstance(self.data["students"], dict):
            self.data["students"] = {}

    def save(self):
        ghi_json(self.db_json, self.data)

    def _db_stat(self) -> Tuple[float, int]:
        try:
            st = os.stat(self.db_json)
            return float(st.st_mtime), int(st.st_size)
        except Exception:
            return 0.0, 0

    def load_or_rebuild_cache(self):
        """Nạp face_enc_cache.npy vào RAM; tự vô hiệu nếu face_db.json đổi mtime/size."""
        mtime, size = self._db_stat()
        with self._cache_lock:
            if os.path.isfile(self.cache_npy):
                try:
                    obj = np.load(self.cache_npy, allow_pickle=True).item()
                    if isinstance(obj, dict) and obj.get("mtime") == mtime and obj.get("size") == size:
                        mat = obj.get("mat")
                        raw_infos = obj.get("infos", [])
                        self._known_mat = mat if (isinstance(mat, np.ndarray) and mat.ndim == 2 and len(mat) > 0) else None
                        self._known_infos = [HocSinhInfo(*inf) for inf in raw_infos]
                        dbg("FACE_CACHE_HIT", len(self._known_infos))
                        return
                except Exception as e:
                    dbg("FACE_CACHE_READ_ERR", e)
        self.rebuild_cache()

    def rebuild_cache(self):
        labels, encs, infos = self.get_all_encodings()
        mtime, size = self._db_stat()
        with self._cache_lock:
            if len(encs) > 0:
                mat = np.stack(encs, axis=0).astype(np.float32)
            else:
                mat = np.zeros((0, 128), dtype=np.float32)
            self._known_mat = mat if len(encs) > 0 else None
            self._known_infos = infos
            try:
                payload = {
                    "mtime": mtime,
                    "size": size,
                    "mat": mat,
                    "infos": [(x.ma_hs, x.ten_hs, x.lop, x.role) for x in infos],
                }
                np.save(self.cache_npy, payload, allow_pickle=True)
                dbg("FACE_CACHE_SAVED", len(infos))
            except Exception as e:
                dbg("FACE_CACHE_SAVE_ERR", e)

    def get_matrix(self) -> Tuple[Optional[np.ndarray], List[HocSinhInfo]]:
        with self._cache_lock:
            return self._known_mat, list(self._known_infos)

    def update_info(self, ma_hs, ten_hs, lop, role="student"):
        if ma_hs not in self.data["students"]:
            self.data["students"][ma_hs] = {"ten_hs": ten_hs, "lop": lop, "role": role, "encodings": []}
        else:
            self.data["students"][ma_hs]["ten_hs"] = ten_hs
            self.data["students"][ma_hs]["lop"] = lop
            self.data["students"][ma_hs]["role"] = role

    def add_encoding(self, ma_hs, encoding):
        if ma_hs not in self.data["students"]:
            self.data["students"][ma_hs] = {"ten_hs": "", "lop": "", "role": "student", "encodings": []}
        enc_list = self.data["students"][ma_hs].get("encodings", [])
        enc_list.append([float(x) for x in encoding.tolist()])
        self.data["students"][ma_hs]["encodings"] = enc_list

    def get_all_encodings(self):
        labels = []
        encs = []
        infos = []
        for ma, it in self.data["students"].items():
            ten = it.get("ten_hs", "")
            lop = it.get("lop", "")
            role = it.get("role", "student")
            for e in it.get("encodings", []):
                labels.append(ma)
                encs.append(np.array(e, dtype=np.float32))
                infos.append(HocSinhInfo(ma_hs=ma, ten_hs=ten, lop=lop, role=role))
        return labels, encs, infos

    def ensure_sample_folder(self, ma_hs):
        p = os.path.join(self.db_dir, ma_hs)
        os.makedirs(p, exist_ok=True)
        return p

    def save_sample_image(self, ma_hs, frame_bgr, quality=95):
        if cv2 is None or frame_bgr is None:
            return ""
        dst_dir = self.ensure_sample_folder(ma_hs)
        name = f"sample_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{int(time.time()*1000)%100000}.jpg"
        dst = os.path.join(dst_dir, name)
        try:
            cv2.imwrite(dst, frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
            dbg("LUU MAU FACE", dst)
            return dst
        except Exception:
            return ""


class FaceEngine:
    def __init__(self, facedb: FaceDB):
        self.facedb = facedb
        self.cascade = None
        haar_path = os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml")
        if cv2 is not None and os.path.isfile(haar_path):
            try:
                self.cascade = cv2.CascadeClassifier(haar_path)
            except Exception:
                self.cascade = None

    def detect_faces_haar(self, frame_bgr):
        if cv2 is None or self.cascade is None or frame_bgr is None:
            return []
        try:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape[:2]
            r = 0.5
            small = cv2.resize(gray, (int(w * r), int(h * r)))
            faces = self.cascade.detectMultiScale(small, scaleFactor=1.18, minNeighbors=4, minSize=(25, 25))
            res = []
            inv = 1.0 / r
            for (x, y, fw, fh) in faces:
                top = int(y * inv)
                left = int(x * inv)
                bottom = int((y + fh) * inv)
                right = int((x + fw) * inv)
                res.append({
                    "box": (top, right, bottom, left),
                    "match": False,
                    "ma_hs": "",
                    "ten_hs": "Hoc sinh",
                    "lop": "",
                    "distance": 1.0
                })
            return res
        except Exception:
            return []

    def _require_lib(self):
        if face_recognition is None:
            raise RuntimeError("Chua cai face_recognition")
        if cv2 is None:
            raise RuntimeError("Chua cai opencv-python")

    def encode_frame_single(self, frame_bgr):
        self._require_lib()
        img = frame_bgr
        h, w = img.shape[:2]
        max_side = CONFIG["FACE_MAX_IMPORT_SIDE"]
        if max(h, w) > max_side:
            r = max_side / float(max(h, w))
            img = cv2.resize(img, (max(64, int(w * r)), max(64, int(h * r))), interpolation=cv2.INTER_AREA)
        frame_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(frame_rgb, number_of_times_to_upsample=1, model="hog")
        if len(boxes) == 0:
            return None, "Không tìm thấy khuôn mặt"
        if len(boxes) > 1:
            return None, f"Phát hiện {len(boxes)} khuôn mặt trong ảnh (chỉ cho phép đúng 1 mặt)"
        encs = face_recognition.face_encodings(frame_rgb, boxes, num_jitters=1)
        if len(encs) == 0:
            return None, "Không trích xuất được đặc trưng khuôn mặt"
        return encs[0], boxes[0]

    def enroll_from_frame(self, ma_hs, ten_hs, lop, frame_bgr, role="student"):
        self._require_lib()
        enc, box_or_err = self.encode_frame_single(frame_bgr)
        if enc is None:
            return False, str(box_or_err or "Không tìm thấy khuôn mặt")

        self.facedb.update_info(ma_hs, ten_hs, lop, role=role)
        self.facedb.add_encoding(ma_hs, enc)
        self.facedb.save_sample_image(ma_hs, frame_bgr, quality=95)
        self.facedb.save()
        self.facedb.rebuild_cache()
        return True, "Đã thêm mẫu khuôn mặt từ Camera"

    def enroll_from_files(self, ma_hs, ten_hs, lop, file_paths: List[str], role="student", progress_cb=None):
        """Học nhiều ảnh từ ổ đĩa (hỗ trợ đường dẫn tiếng Việt) trong worker thread."""
        self._require_lib()
        ok_count = 0
        warnings_list = []
        total = len(file_paths)
        for idx, path in enumerate(file_paths):
            if progress_cb:
                progress_cb(idx + 1, total, os.path.basename(path))
            try:
                raw = np.fromfile(path, dtype=np.uint8)
                img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                if img is None:
                    warnings_list.append(f"{os.path.basename(path)}: Không đọc được ảnh")
                    continue
                enc, info_or_err = self.encode_frame_single(img)
                if enc is None:
                    warnings_list.append(f"{os.path.basename(path)}: {info_or_err}")
                    continue
                self.facedb.update_info(ma_hs, ten_hs, lop, role=role)
                self.facedb.add_encoding(ma_hs, enc)
                self.facedb.save_sample_image(ma_hs, img, quality=95)
                ok_count += 1
            except Exception as e:
                warnings_list.append(f"{os.path.basename(path)}: {e}")

        if ok_count > 0:
            self.facedb.save()
            self.facedb.rebuild_cache()
        return ok_count, warnings_list

    def _extract_head_crop(self, frame_bgr, bbox, keypoints=None):
        """Cắt crop đầu từ khung GỐC full-res theo keypoint mũi/mắt/tai nới 1.6x, fallback 25% trên bbox."""
        h0, w0 = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        kpt_conf = CONFIG["KEYPOINT_CONF"]
        pts = []
        if keypoints:
            for kidx in (0, 1, 2, 3, 4):
                if kidx < len(keypoints):
                    kx, ky, kc = keypoints[kidx]
                    if kc >= kpt_conf:
                        pts.append((kx, ky))

        if len(pts) >= 2:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            cx = 0.5 * (min(xs) + max(xs))
            cy = 0.5 * (min(ys) + max(ys))
            span = max(max(xs) - min(xs), max(ys) - min(ys), (x2 - x1) * 0.25)
            half = 0.5 * span * CONFIG["FACE_CROP_EXPAND"]
            cx1 = int(max(0, cx - half))
            cy1 = int(max(0, cy - half))
            cx2 = int(min(w0, cx + half))
            cy2 = int(min(h0, cy + half))
        else:
            bh = max(1.0, y2 - y1)
            cx1 = int(max(0, x1))
            cy1 = int(max(0, y1))
            cx2 = int(min(w0, x2))
            cy2 = int(min(h0, y1 + 0.25 * bh))

        if (cx2 - cx1) < CONFIG["FACE_MIN_CROP_PX"] or (cy2 - cy1) < CONFIG["FACE_MIN_CROP_PX"]:
            return None
        return frame_bgr[cy1:cy2, cx1:cx2]

    def recognize_crop(self, frame_bgr, bbox, keypoints=None):
        """Nhận diện khuôn mặt trên crop đầu cắt từ khung gốc full-res."""
        if face_recognition is None or cv2 is None or frame_bgr is None:
            return None
        crop = self._extract_head_crop(frame_bgr, bbox, keypoints=keypoints)
        if crop is None or crop.size == 0:
            return None

        ch, cw = crop.shape[:2]
        target = CONFIG["FACE_CROP_TARGET"]
        if max(ch, cw) != target and max(ch, cw) > 0:
            r = target / float(max(ch, cw))
            interp = cv2.INTER_AREA if r < 1.0 else cv2.INTER_LINEAR
            crop = cv2.resize(crop, (max(32, int(cw * r)), max(32, int(ch * r))), interpolation=interp)

        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(crop_rgb, number_of_times_to_upsample=1, model="hog")
        if not boxes:
            return None
        encs = face_recognition.face_encodings(crop_rgb, boxes, num_jitters=1)
        if not encs:
            return None

        known_mat, infos = self.facedb.get_matrix()
        if known_mat is None or len(infos) == 0:
            return {"match": False, "ma_hs": "", "ten_hs": "", "lop": "", "role": "student", "distance": 1.0}

        dists = np.linalg.norm(known_mat - encs[0], axis=1)
        min_idx = int(np.argmin(dists))
        min_dist = float(dists[min_idx])
        matched = min_dist <= CONFIG["FACE_DIST_THRESH"]
        if matched:
            inf = infos[min_idx]
            return {
                "match": True,
                "ma_hs": inf.ma_hs,
                "ten_hs": inf.ten_hs,
                "lop": inf.lop,
                "role": inf.role,
                "distance": min_dist,
            }
        return {"match": False, "ma_hs": "", "ten_hs": "", "lop": "", "role": "student", "distance": min_dist}

    def recognize_frame(self, frame_bgr, resize=1.0):
        self._require_lib()
        if frame_bgr is None:
            return []

        h0, w0 = frame_bgr.shape[:2]

        if resize is not None and 0.1 < float(resize) < 1.0:
            r = float(resize)
            w1 = max(120, int(w0 * r))
            h1 = max(120, int(h0 * r))
            small = cv2.resize(frame_bgr, (w1, h1), interpolation=cv2.INTER_LINEAR)
            frame_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            boxes = face_recognition.face_locations(frame_rgb, model="hog")
            encs = face_recognition.face_encodings(frame_rgb, boxes)

            scale = 1.0 / r
            boxes_scaled = []
            for (top, right, bottom, left) in boxes:
                boxes_scaled.append((
                    int(top * scale),
                    int(right * scale),
                    int(bottom * scale),
                    int(left * scale)
                ))
            boxes = boxes_scaled
        else:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            boxes = face_recognition.face_locations(frame_rgb, model="hog")
            encs = face_recognition.face_encodings(frame_rgb, boxes)

        labels, known_encs, infos = self.facedb.get_all_encodings()
        results = []

        if len(known_encs) == 0:
            for box in boxes:
                results.append({"box": box, "match": False, "ma_hs": "", "ten_hs": "", "lop": "", "distance": 1.0})
            return results

        known_mat = np.stack(known_encs, axis=0)

        for i, enc in enumerate(encs):
            dists = np.linalg.norm(known_mat - enc, axis=1)
            min_idx = int(np.argmin(dists))
            min_dist = float(dists[min_idx])

            matched = min_dist <= 0.48
            info = infos[min_idx] if matched else HocSinhInfo(ma_hs="", ten_hs="", lop="")

            results.append({
                "box": boxes[i],
                "match": bool(matched),
                "ma_hs": info.ma_hs,
                "ten_hs": info.ten_hs,
                "lop": info.lop,
                "distance": min_dist
            })

        return results


class GeminiBehaviorEngine:
    """Phân tích hành vi học sinh qua ảnh camera bằng Gemini Vision."""

    def __init__(self, model=GEMINI_MODEL):
        self.model = model
        self.api_key = ""
        self.last_key_read = 0.0
        self.key_reload_sec = 2.0

    def _reload_key_if_needed(self):
        now = time.time()
        if now - self.last_key_read >= self.key_reload_sec:
            self.last_key_read = now
            self.api_key = doc_file_key().strip()

    def _require(self):
        if requests is None:
            raise RuntimeError("Chua cai requests")
        if cv2 is None:
            raise RuntimeError("Chua cai opencv-python")
        self._reload_key_if_needed()
        if not self.api_key:
            raise RuntimeError("Thieu Gemini API key")

    def _post_gemini(self, payload):
        url = f"{GEMINI_API_BASE}/{self.model}:generateContent?key={self.api_key}"
        headers = {"Content-Type": "application/json"}
        timeout = CONFIG["GEMINI_TIMEOUT"]
        max_retry = CONFIG["GEMINI_MAX_RETRY"]

        for attempt in range(max_retry + 1):
            try:
                r = requests.post(url, headers=headers, json=payload, timeout=timeout)
                if r.status_code == 200:
                    return r.json()
                # Nếu thinkingConfig không được model hỗ trợ (400), bỏ thinkingConfig và thử lại
                if r.status_code == 400 and "thinkingConfig" in payload.get("generationConfig", {}):
                    payload["generationConfig"].pop("thinkingConfig", None)
                    continue
                dbg("GEMINI_HTTP_ERR", r.status_code, r.text[:200])
            except Exception as e:
                dbg("GEMINI_REQ_ERR", f"try={attempt}", e)
            if attempt < max_retry:
                time.sleep(0.5)
        return None

    def analyze_image(self, frame_bgr, suspects=None):
        """Phân tích ảnh bằng Gemini 2.5 Flash.
        - Nếu truyền `suspects` (list TrackState hoặc dict): chạy chế độ Set-of-Mark theo từng ID nghi vấn.
        - Nếu `suspects is None`: giữ chế độ cũ để tương thích ngược.
        """
        if not CONFIG["GEMINI_ENABLED"]:
            return None
        self._require()
        if frame_bgr is None:
            return None

        if suspects is not None:
            # Chuẩn bị ảnh Set-of-Mark trong worker thread
            work_img = frame_bgr.copy()
            h, w = work_img.shape[:2]
            max_w = CONFIG["GEMINI_MAX_IMG_W"]
            if max(h, w) > max_w:
                r = max_w / float(max(h, w))
                nh = max(64, int(h * r))
                nw = max(64, int(w * r))
                work_img = cv2.resize(work_img, (nw, nh), interpolation=cv2.INTER_AREA)
                scale = r
            else:
                scale = 1.0

            som_tracks = []
            suspect_meta = []
            sent_ids = set()
            for s in suspects:
                if isinstance(s, TrackState):
                    sx1, sy1, sx2, sy2 = s.bbox
                    som_tracks.append(TrackState(
                        track_id=s.track_id,
                        bbox=(sx1 * scale, sy1 * scale, sx2 * scale, sy2 * scale),
                        status=s.status
                    ))
                    sent_ids.add(int(s.track_id))
                    suspect_meta.append({
                        "id": int(s.track_id),
                        "trang_thai": s.status,
                        "ly_do": "co_dien_thoai" if s.has_phone else ("cui_dau" if (s.pitch < CONFIG["PITCH_WARN_DEG"] or s.head_down) else "quay_ngang")
                    })
                elif isinstance(s, dict):
                    tid = int(s.get("id", 0))
                    sent_ids.add(tid)
                    suspect_meta.append({
                        "id": tid,
                        "trang_thai": s.get("trang_thai", "WARNING"),
                        "ly_do": s.get("ly_do", "cui_dau")
                    })

            if som_tracks:
                work_img = ve_khung_va_ten_pil(work_img, som_tracks, som_mode=True)

            b64 = anh_to_base64_jpg(work_img, quality=CONFIG["GEMINI_JPEG_Q"])
            if not b64:
                return None

            prompt_text = (
                "Bạn là hệ thống giám sát lớp học. Ảnh đã vẽ khung và gắn nhãn #id cho từng người.\n"
                f"Danh sách ID nghi vấn cần xác minh: {json.dumps(suspect_meta, ensure_ascii=False)}\n"
                "Hãy phân tích TỪNG ID trong danh sách nghi vấn và trả về DUY NHẬT JSON đúng schema sau:\n"
                "{\n"
                '  "chi_tiet_tung_nguoi": [\n'
                '    {"id": 1, "hanh_dong_cu_the": "mô tả ngắn tiếng Việt", "ma_vi_pham": "binh_thuong|ngu_trong_gio_hoc|dung_dien_thoai_trong_gio_hoc|noi_chuyen_rieng_trong_gio_hoc|danh_nhau_bat_ky_dau|hut_thuoc", "prob": 0.0}\n'
                "  ],\n"
                '  "muc_do_tap_trung_chung": 0\n'
                "}\n"
                "QUY TẮC BẮT BUỘC:\n"
                "- `ma_vi_pham` CHỈ ĐƯỢC chọn 1 trong: binh_thuong, ngu_trong_gio_hoc, dung_dien_thoai_trong_gio_hoc, noi_chuyen_rieng_trong_gio_hoc, danh_nhau_bat_ky_dau, hut_thuoc.\n"
                "- `prob` (0.0 - 1.0) là xác suất của ĐÚNG `ma_vi_pham` đã chọn.\n"
                "- Phân biệt rõ: cúi đầu chép bài / đọc sách / làm bài là `binh_thuong`; chỉ gắn `ngu_trong_gio_hoc` khi gục mặt xuống bàn/nhắm mắt ngủ, hoặc `dung_dien_thoai_trong_gio_hoc` khi cầm/nhìn điện thoại.\n"
                "- Hành vi giữa nhiều người (`noi_chuyen_rieng_trong_gio_hoc`, `danh_nhau_bat_ky_dau`) phải ghi riêng từng dòng cho MỖI id tham gia.\n"
                "- Chỉ trả về các id có trong danh sách nghi vấn."
            )

            payload = {
                "contents": [{
                    "parts": [
                        {"text": prompt_text},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64}}
                    ]
                }],
                "generationConfig": {
                    "temperature": 0.1,
                    "maxOutputTokens": 768,
                    "response_mime_type": "application/json",
                    "thinkingConfig": {"thinkingBudget": 0}
                }
            }

            dbg("CALL_GEMINI_SOM", len(suspect_meta), "suspects")
            j = self._post_gemini(payload)
            if not isinstance(j, dict):
                return None
            try:
                txt = j["candidates"][0]["content"]["parts"][0]["text"]
                parsed = parse_ai_json_text(txt)
                if not isinstance(parsed, dict):
                    return None
                # Lọc bỏ ID không có trong danh sách đã gửi
                valid_items = []
                for item in parsed.get("chi_tiet_tung_nguoi", []) or []:
                    try:
                        rid = int(item.get("id"))
                    except Exception:
                        continue
                    if rid in sent_ids:
                        valid_items.append({
                            "id": rid,
                            "hanh_dong_cu_the": str(item.get("hanh_dong_cu_the", "")).strip(),
                            "ma_vi_pham": str(item.get("ma_vi_pham", "binh_thuong")).strip(),
                            "prob": max(0.0, min(1.0, float(item.get("prob", 0.0) or 0.0))),
                        })
                return {
                    "chi_tiet_tung_nguoi": valid_items,
                    "muc_do_tap_trung_chung": int(parsed.get("muc_do_tap_trung_chung", 0) or 0),
                }
            except Exception as e:
                dbg("GEMINI_SOM_PARSE_ERR", e)
                return None

        # Chế độ cũ (tương thích ngược khi suspects is None)
        frame_ai = scale_frame_for_ai(frame_bgr)
        b64 = anh_to_base64_jpg(frame_ai, quality=78)
        if b64 == "":
            dbg("anh_to_base64 rong")
            return None

        prompt_text = (
            "Phan tich hinh anh camera trong truong (lop hoc, hanh lang, san truong, cong truong, ngoai phong hoc...)."
            "\nHay tra ve DUY NHAT mot JSON theo dung schema:"
            "\n{"
            '\n  "hanh_vi": {'
            '\n    "ngu_trong_gio_hoc": {"prob": 0},'
            '\n    "dung_dien_thoai_trong_gio_hoc": {"prob": 0},'
            '\n    "noi_chuyen_rieng_trong_gio_hoc": {"prob": 0},'
            '\n    "danh_nhau_bat_ky_dau": {"prob": 0},'
            '\n    "hut_thuoc": {"prob": 0},'
            '\n    "di_hoc_muon": {"prob": 0}'
            "\n  },"
            '\n  "muc_do_tap_trung_khuon_mat": 0,'
            '\n  "ghi_chu_ngan": ""'
            "\n}"
            "\nBat buoc chi tra ve JSON dung schema tren, KHONG viet them bat ky chu nao ngoai JSON."
        )

        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt_text},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64}}
                ]
            }],
            "generationConfig": {"temperature": 0.15, "maxOutputTokens": 512, "response_mime_type": "application/json"}
        }

        dbg("CALL_GEMINI_IMAGE")
        j = self._post_gemini(payload)
        if not isinstance(j, dict):
            return None

        try:
            txt = j["candidates"][0]["content"]["parts"][0]["text"]
            parsed = parse_ai_json_text(txt)
            return parsed
        except Exception as e:
            dbg("parse gemini image loi", e)
            return None


class GeminiAudioEngine:
    """Phân tích âm thanh lớp học bằng Gemini (transcribe + phân loại hành vi)."""

    def __init__(self, model=GEMINI_MODEL, model_whisper=None):
        self.model = model
        # model_whisper giữ nguyên tham số để tương thích, Gemini tự lo transcribe
        self.api_key = ""
        self.last_key_read = 0.0
        self.key_reload_sec = 2.0

    def _reload_key_if_needed(self):
        now = time.time()
        if now - self.last_key_read >= self.key_reload_sec:
            self.last_key_read = now
            self.api_key = doc_file_key().strip()

    def _require(self):
        if requests is None:
            raise RuntimeError("Chua cai requests")
        self._reload_key_if_needed()
        if not self.api_key:
            raise RuntimeError("Thieu Gemini API key")

    def transcribe(self, wav_path):
        """Dùng Gemini để nhận dạng giọng nói từ file WAV."""
        self._require()
        if not wav_path or not os.path.isfile(wav_path):
            dbg("transcribe: khong co file", wav_path)
            return ""

        try:
            with open(wav_path, "rb") as f:
                audio_b64 = base64.b64encode(f.read()).decode("utf-8")
        except Exception as e:
            dbg("doc file audio loi", e)
            return ""

        payload = {
            "contents": [{
                "parts": [
                    {"text": "Transcribe this audio exactly as spoken. Return ONLY the transcribed text, nothing else. If silent or unclear, return empty string."},
                    {"inline_data": {"mime_type": "audio/wav", "data": audio_b64}}
                ]
            }],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 512}
        }

        url = f"{GEMINI_API_BASE}/{self.model}:generateContent?key={self.api_key}"
        headers = {"Content-Type": "application/json"}

        dbg("CALL_GEMINI_TRANSCRIBE", wav_path)
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=TIMEOUT_SEC)
        except Exception as e:
            dbg("GEMINI_TRANSCRIBE_REQUEST_LOI", e)
            return ""

        if r.status_code != 200:
            try:
                dbg("GEMINI_TRANSCRIBE_LOI", r.status_code, r.text[:300])
            except Exception:
                dbg("GEMINI_TRANSCRIBE_LOI", r.status_code)
            return ""

        try:
            j = r.json()
            txt = (j["candidates"][0]["content"]["parts"][0]["text"] or "").strip()
            dbg("GEMINI_TRANSCRIPT", txt[:100])
            return txt
        except Exception as e:
            dbg("parse gemini transcribe loi", e)
            return ""

    def analyze_audio_text(self, transcript, thoi_diem):
        self._require()
        if transcript is None:
            transcript = ""

        prompt_text = (
            "Duoi day la noi dung am thanh 10 giay trong truong hoc."
            f"\nThoi diem hien tai: {thoi_diem}."
            "\nHay danh gia va tra ve JSON DUY NHAT theo schema:"
            '\n{"audio_hanh_vi": {"ban_luan_bai": {"prob": 0}, "noi_chuyen_rieng": {"prob": 0}, "cai_nhau": {"prob": 0}, "im_lang": {"prob": 0}}, "hanh_vi_top": "", "prob_top": 0, "ghi_chu_ngan": ""}'
            "\n- ban_luan_bai: noi ve bai hoc, bai tap, de thi."
            "\n- noi_chuyen_rieng: tro chuyen khong lien quan bai."
            "\n- cai_nhau: giong cang thang, xung dot loi noi."
            "\n- im_lang: khong co tieng noi dang ke."
            "\nBat ky hanh vi NGHI NGO nao cung phai co prob > 0. Chi tra ve JSON, khong viet chu nao ngoai JSON."
            "\nTranscript:\n" + transcript
        )

        payload = {
            "contents": [{"parts": [{"text": prompt_text}]}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 256}
        }

        url = f"{GEMINI_API_BASE}/{self.model}:generateContent?key={self.api_key}"
        headers = {"Content-Type": "application/json"}

        dbg("CALL_GEMINI_AUDIO_TEXT")
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=TIMEOUT_SEC)
        except Exception as e:
            dbg("GEMINI_AUDIO_TEXT_REQUEST_LOI", e)
            return None

        if r.status_code != 200:
            try:
                dbg("GEMINI_AUDIO_TEXT_LOI", r.status_code, r.text[:300])
            except Exception:
                dbg("GEMINI_AUDIO_TEXT_LOI", r.status_code)
            return None

        try:
            j = r.json()
            txt = j["candidates"][0]["content"]["parts"][0]["text"]
            dbg("GEMINI_AUDIO_TEXT_RAW", txt[:200])
            parsed = parse_ai_json_text(txt)
            return parsed
        except Exception as e:
            dbg("parse gemini audio text loi", e)
            return None

    def analyze_audio(self, wav_path, thoi_diem):
        txt = self.transcribe(wav_path)
        result = self.analyze_audio_text(txt, thoi_diem)
        return result, txt


# Alias để tương thích với code cũ
OpenAIBehaviorEngine = GeminiBehaviorEngine
OpenAIAudioEngine = GeminiAudioEngine


class WebUploader:
    def __init__(self, api_url=API_URL):
        self.api_url = api_url

    def _require(self):
        if requests is None:
            raise RuntimeError("Chua cai requests")

    def upload_event_multipart(self, ma_hs="", ten_hs="", lop="", hanh_vi="",
                               confidence=0.0, thoi_gian="", device_id="",
                               image_path="", audio_path="",
                               extra_json=None):
        self._require()

        if thoi_gian == "":
            thoi_gian = time_str_now()

        data = {
            "action": "upload_event",
            "ma_hs": ma_hs,
            "ten_hs": ten_hs,
            "lop": lop,
            "hanh_vi": hanh_vi,
            "confidence": str(float(confidence)),
            "thoi_gian": thoi_gian,
            "device_id": device_id
        }

        if isinstance(extra_json, dict):
            try:
                data["extra_json"] = json.dumps(extra_json, ensure_ascii=False)
            except Exception:
                pass

        files = {}

        try:
            if image_path and os.path.isfile(image_path):
                files["image"] = (os.path.basename(image_path), open(image_path, "rb"), "image/jpeg")
        except Exception:
            files.pop("image", None)

        try:
            if audio_path and os.path.isfile(audio_path):
                files["audio"] = (os.path.basename(audio_path), open(audio_path, "rb"), "audio/wav")
        except Exception:
            files.pop("audio", None)

        dbg("WEB_UPLOAD_EVENT", data, "IMG", bool(image_path), "AUD", bool(audio_path))
        try:
            r = requests.post(self.api_url, data=data, files=files if files else None, timeout=TIMEOUT_SEC)
            try:
                jr = r.json()
                dbg("WEB_RESP", jr)
                return jr
            except Exception:
                dbg("WEB_RESP_TXT", r.text[:200])
                return None
        finally:
            for k, v in list(files.items()):
                try:
                    v[1].close()
                except Exception:
                    pass

    def upload_event_base64(self, ma_hs="", ten_hs="", lop="", hanh_vi="",
                            confidence=0.0, thoi_gian="", device_id="",
                            frame_bgr=None, audio_path="", extra_json=None):
        self._require()

        if thoi_gian == "":
            thoi_gian = time_str_now()

        image_base64 = ""
        if frame_bgr is not None:
            frame_ai = scale_frame_for_ai(frame_bgr)
            image_base64 = anh_to_base64_jpg(frame_ai, quality=82)

        audio_base64 = ""
        if audio_path:
            audio_base64 = read_file_base64(audio_path)

        payload = {
            "action": "upload_event",
            "ma_hs": ma_hs,
            "ten_hs": ten_hs,
            "lop": lop,
            "hanh_vi": hanh_vi,
            "confidence": float(confidence),
            "thoi_gian": thoi_gian,
            "device_id": device_id,
            "image_base64": image_base64,
            "audio_base64": audio_base64
        }

        if isinstance(extra_json, dict):
            payload["extra_json"] = extra_json

        dbg("WEB_UPLOAD_EVENT_BASE64", {
            "ma_hs": ma_hs,
            "ten_hs": ten_hs,
            "lop": lop,
            "hanh_vi": hanh_vi,
            "confidence": confidence,
            "have_img": bool(image_base64),
            "have_audio": bool(audio_base64)
        })

        r = requests.post(self.api_url, json=payload, timeout=TIMEOUT_SEC)
        try:
            jr = r.json()
            dbg("WEB_RESP", jr)
            return jr
        except Exception:
            dbg("WEB_RESP_TXT", r.text[:200])
            return None

    def upload_event(self, ma_hs="", ten_hs="", lop="", hanh_vi="",
                     confidence=0.0, thoi_gian="", device_id="",
                     frame_bgr=None, image_path="", audio_path="",
                     extra_json=None):
        if image_path or audio_path:
            return self.upload_event_multipart(
                ma_hs=ma_hs, ten_hs=ten_hs, lop=lop,
                hanh_vi=hanh_vi, confidence=confidence,
                thoi_gian=thoi_gian, device_id=device_id,
                image_path=image_path, audio_path=audio_path,
                extra_json=extra_json
            )
        return self.upload_event_base64(
            ma_hs=ma_hs, ten_hs=ten_hs, lop=lop,
            hanh_vi=hanh_vi, confidence=confidence,
            thoi_gian=thoi_gian, device_id=device_id,
            frame_bgr=frame_bgr, audio_path=audio_path,
            extra_json=extra_json
        )


def bbox_iou(b1: Tuple[float, float, float, float], b2: Tuple[float, float, float, float]) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    a1 = max(1.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / (a1 + a2 - inter)


class SmartClassTracker:
    """Quản lý YOLO11n-pose + ByteTrack + YOLO11n phone detection + Identity Binding & Re-link."""

    def __init__(self):
        self.pose_model = None
        self.phone_model = None
        self.device = "cpu"
        self.use_half = False
        self.ready = False
        self.loading = False
        self.load_error = ""
        self._load_lock = threading.Lock()

        # Identity Binding: track_id -> {ma_hs, ten_hs, lop, role, locked, votes, last_seen, last_bbox}
        self._id_lock = threading.Lock()
        self.track_identities: Dict[int, dict] = {}
        self.lost_locked_tracks: Dict[int, dict] = {}

        # Phone cache (TTL 1.0s)
        self._turn_idx = 0
        self._last_phones: List[Tuple[float, float, float, float]] = []
        self._last_phone_ts = 0.0

    @staticmethod
    def _select_device() -> Tuple[str, bool]:
        if torch is None:
            return "cpu", False
        try:
            if torch.cuda.is_available():
                return "cuda", True
        except Exception:
            pass
        try:
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps", False
        except Exception:
            pass
        return "cpu", False

    def load_and_warmup(self):
        """Nạp & warm-up 2 model YOLO trong thread nền lúc khởi động."""
        with self._load_lock:
            if self.ready or self.loading:
                return
            self.loading = True
        try:
            if YOLO is None:
                self.load_error = "Chưa cài ultralytics (chạy chế độ fallback)"
                dbg("SMART_TRACKER", self.load_error)
                return

            self.device, self.use_half = self._select_device()
            pose_path = os.path.join(BASE_DIR, CONFIG["POSE_MODEL"])
            if not os.path.isfile(pose_path):
                pose_path = CONFIG["POSE_MODEL"]
            phone_path = os.path.join(BASE_DIR, CONFIG["PHONE_MODEL"])
            if not os.path.isfile(phone_path):
                phone_path = CONFIG["PHONE_MODEL"]

            dbg("LOADING_YOLO", pose_path, phone_path, "device=", self.device)
            self.pose_model = YOLO(pose_path)
            self.phone_model = YOLO(phone_path)

            # Warm-up 1 lượt infer giả (fallback cpu nếu mps lỗi)
            dummy = np.zeros((320, 480, 3), dtype=np.uint8)
            try:
                self.pose_model.predict(dummy, imgsz=320, device=self.device, half=self.use_half, verbose=False)
                self.phone_model.predict(dummy, imgsz=320, device=self.device, half=self.use_half, verbose=False)
            except Exception as e:
                if self.device == "mps":
                    dbg("MPS_WARMUP_FAIL -> FALLBACK CPU", e)
                    self.device = "cpu"
                    self.use_half = False
                    self.pose_model.predict(dummy, imgsz=320, device="cpu", half=False, verbose=False)
                    self.phone_model.predict(dummy, imgsz=320, device="cpu", half=False, verbose=False)
                else:
                    raise

            self.ready = True
            self.load_error = ""
            dbg("YOLO_READY", "device=", self.device)
        except Exception as e:
            self.load_error = f"Lỗi nạp YOLO: {e}"
            dbg("YOLO_LOAD_ERR", e)
        finally:
            with self._load_lock:
                self.loading = False

    def clear_identities(self):
        with self._id_lock:
            self.track_identities.clear()
            self.lost_locked_tracks.clear()
        dbg("CLEAR_TRACK_IDENTITIES")

    def get_identity(self, track_id: int) -> Optional[dict]:
        with self._id_lock:
            it = self.track_identities.get(track_id)
            return dict(it) if it else None

    def set_identity_vote(self, track_id: int, ma_hs: str, ten_hs: str, lop: str, role: str, dist: float):
        """Ghi nhận 1 lần khớp khuôn mặt; khóa sau >= FACE_LOCK_VOTES lần nhất quán."""
        with self._id_lock:
            it = self.track_identities.setdefault(track_id, {
                "ma_hs": "", "ten_hs": "", "lop": "", "role": "student",
                "locked": False, "votes": {}, "best_dist": 9.0,
                "last_seen": time.monotonic(), "last_bbox": (0.0, 0.0, 0.0, 0.0)
            })
            if it["locked"]:
                return
            votes = it["votes"]
            v = votes.get(ma_hs, 0) + 1
            votes[ma_hs] = v
            if dist < it.get("best_dist", 9.0):
                it["best_dist"] = dist
            if v >= CONFIG["FACE_LOCK_VOTES"]:
                # Kiểm tra xung đột: 1 ma_hs chỉ gắn cho 1 track
                for other_id, other in list(self.track_identities.items()):
                    if other_id != track_id and other.get("locked") and other.get("ma_hs") == ma_hs:
                        if other.get("best_dist", 9.0) <= it.get("best_dist", 9.0):
                            # Track kia khớp gần hơn -> giữ track kia
                            return
                        else:
                            # Track mới khớp gần hơn -> mở khóa track cũ
                            other["locked"] = False
                            other["ma_hs"] = ""
                            other["ten_hs"] = ""
                            other["lop"] = ""
                            other["role"] = "student"
                            other["votes"] = {}
                it["ma_hs"] = ma_hs
                it["ten_hs"] = ten_hs
                it["lop"] = lop
                it["role"] = role or "student"
                it["locked"] = True
                dbg("LOCK_IDENTITY", f"track=#{track_id}", ma_hs, ten_hs, it["role"])

    def _relink_and_cleanup(self, active_boxes: Dict[int, Tuple[float, float, float, float]], now: float):
        with self._id_lock:
            # Cập nhật last_seen & last_bbox cho các track đang thấy; chuyển track mất sang lost_locked_tracks
            for tid, bbox in active_boxes.items():
                if tid in self.track_identities:
                    self.track_identities[tid]["last_seen"] = now
                    self.track_identities[tid]["last_bbox"] = bbox
                else:
                    # Thử re-link với track đã khóa vừa mất <= RE_LINK_MAX_AGE
                    best_lost_id = None
                    best_iou = CONFIG["RE_LINK_IOU"]
                    for lid, linfo in self.lost_locked_tracks.items():
                        if now - linfo["lost_at"] <= CONFIG["RE_LINK_MAX_AGE"]:
                            iou = bbox_iou(bbox, linfo["last_bbox"])
                            if iou > best_iou:
                                best_iou = iou
                                best_lost_id = lid
                    if best_lost_id is not None:
                        inherited = self.lost_locked_tracks.pop(best_lost_id)
                        self.track_identities[tid] = {
                            "ma_hs": inherited["ma_hs"],
                            "ten_hs": inherited["ten_hs"],
                            "lop": inherited["lop"],
                            "role": inherited["role"],
                            "locked": True,
                            "votes": {},
                            "best_dist": inherited.get("best_dist", 0.3),
                            "last_seen": now,
                            "last_bbox": bbox,
                        }
                        dbg("RELINK_TRACK", f"#{best_lost_id} -> #{tid}", inherited["ma_hs"], f"iou={best_iou:.2f}")
                    else:
                        self.track_identities[tid] = {
                            "ma_hs": "", "ten_hs": "", "lop": "", "role": "student",
                            "locked": False, "votes": {}, "best_dist": 9.0,
                            "last_seen": now, "last_bbox": bbox
                        }

            # Chuyển track đã khóa vừa mất vào lost_locked_tracks và dọn track mất > TRACK_EXPIRE_SEC
            for tid in list(self.track_identities.keys()):
                if tid not in active_boxes:
                    it = self.track_identities[tid]
                    age = now - it["last_seen"]
                    if it["locked"] and age <= CONFIG["RE_LINK_MAX_AGE"] and tid not in self.lost_locked_tracks:
                        self.lost_locked_tracks[tid] = {
                            "ma_hs": it["ma_hs"],
                            "ten_hs": it["ten_hs"],
                            "lop": it["lop"],
                            "role": it["role"],
                            "best_dist": it.get("best_dist", 0.3),
                            "last_bbox": it["last_bbox"],
                            "lost_at": it["last_seen"],
                        }
                    if age > CONFIG["TRACK_EXPIRE_SEC"]:
                        del self.track_identities[tid]

            for lid in list(self.lost_locked_tracks.keys()):
                if now - self.lost_locked_tracks[lid]["lost_at"] > CONFIG["RE_LINK_MAX_AGE"]:
                    del self.lost_locked_tracks[lid]

    def process(self, frame_bgr) -> Tuple[List[dict], List[Tuple[float, float, float, float]]]:
        """Chạy YOLO pose+track và định kỳ phone detection. Trả về (persons, phones) trên tọa độ khung gốc."""
        if not self.ready or self.pose_model is None or frame_bgr is None or cv2 is None:
            return [], []

        prof = get_profile()
        h0, w0 = frame_bgr.shape[:2]
        max_w = CONFIG["POSE_MAX_W"]
        if w0 > max_w:
            r = max_w / float(w0)
            nw = max_w
            nh = max(64, int(h0 * r))
            frame_nho = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
            inv_scale = 1.0 / r
        else:
            frame_nho = frame_bgr
            inv_scale = 1.0

        now = time.monotonic()
        self._turn_idx += 1

        tracker_yaml = CONFIG.get("TRACKER_YAML", "bytetrack.yaml")
        try:
            results = self.pose_model.track(
                frame_nho,
                persist=True,
                tracker=tracker_yaml,
                classes=[0],
                conf=CONFIG["POSE_CONF"],
                iou=CONFIG.get("POSE_IOU", 0.55),
                imgsz=prof["imgsz_pose"],
                device=self.device,
                half=self.use_half,
                verbose=False
            )
        except Exception as e:
            if self.device == "mps":
                dbg("MPS_POSE_ERR -> FALLBACK CPU", e)
                self.device = "cpu"
                self.use_half = False
                results = self.pose_model.track(
                    frame_nho, persist=True, tracker=tracker_yaml, classes=[0],
                    conf=CONFIG["POSE_CONF"], iou=CONFIG.get("POSE_IOU", 0.55),
                    imgsz=prof["imgsz_pose"], device="cpu", half=False, verbose=False
                )
            else:
                dbg("YOLO_POSE_ERR", e)
                return [], []

        persons = []
        active_boxes: Dict[int, Tuple[float, float, float, float]] = {}

        if results and len(results) > 0:
            res = results[0]
            boxes = res.boxes
            kpts = res.keypoints
            if boxes is not None and len(boxes) > 0:
                xyxy_arr = boxes.xyxy.cpu().numpy()
                ids_arr = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else np.arange(1, len(xyxy_arr) + 1)
                kpt_data = kpts.data.cpu().numpy() if (kpts is not None and kpts.data is not None) else None

                for i in range(len(xyxy_arr)):
                    tid = int(ids_arr[i])
                    x1, y1, x2, y2 = xyxy_arr[i] * inv_scale
                    bbox = (float(x1), float(y1), float(x2), float(y2))
                    active_boxes[tid] = bbox

                    pt_list = None
                    if kpt_data is not None and i < len(kpt_data):
                        pt_list = []
                        for kp in kpt_data[i]:
                            pt_list.append((float(kp[0]) * inv_scale, float(kp[1]) * inv_scale, float(kp[2])))

                    persons.append({
                        "track_id": tid,
                        "bbox": bbox,
                        "keypoints": pt_list,
                    })

        self._relink_and_cleanup(active_boxes, now)

        # Phone + Person detection mỗi PHONE_EVERY lượt, giữ TTL 1.0s
        if self.phone_model is not None and (self._turn_idx % prof["PHONE_EVERY"] == 0):
            try:
                p_res = self.phone_model.predict(
                    frame_nho,
                    classes=[0, 67],      # 0=person, 67=cell phone
                    conf=CONFIG["PHONE_CONF"],
                    imgsz=prof["imgsz_phone"],
                    device=self.device,
                    half=self.use_half,
                    verbose=False
                )
                phones = []
                extra_persons_boxes = []  # person boxes từ phone_model (Person Fusion)
                if p_res and len(p_res) > 0 and p_res[0].boxes is not None:
                    cls_arr = p_res[0].boxes.cls.cpu().numpy() if p_res[0].boxes.cls is not None else []
                    for i, b in enumerate(p_res[0].boxes.xyxy.cpu().numpy()):
                        bx1, by1, bx2, by2 = (
                            float(b[0]) * inv_scale,
                            float(b[1]) * inv_scale,
                            float(b[2]) * inv_scale,
                            float(b[3]) * inv_scale,
                        )
                        if int(cls_arr[i]) == 67:
                            phones.append((bx1, by1, bx2, by2))
                        elif int(cls_arr[i]) == 0:
                            extra_persons_boxes.append((bx1, by1, bx2, by2))

                self._last_phones = phones
                self._last_phone_ts = now

                # === PERSON FUSION: bổ sung người bị pose model bỏ sót ===
                fusion_thresh = CONFIG.get("PERSON_FUSION_IOU", 0.3)
                pose_boxes = [p["bbox"] for p in persons]
                next_virtual_id = -1  # ID âm = track ảo chưa có ByteTrack ID
                for pb in extra_persons_boxes:
                    # Tính IoU với tất cả bbox đã có từ pose model
                    max_iou = 0.0
                    for existing_bbox in pose_boxes:
                        iou = bbox_iou(pb, existing_bbox)
                        if iou > max_iou:
                            max_iou = iou
                    if max_iou < fusion_thresh:
                        # Người này không có trong pose results → bổ sung
                        persons.append({
                            "track_id": next_virtual_id,
                            "bbox": pb,
                            "keypoints": None,  # không có keypoint
                        })
                        active_boxes[next_virtual_id] = pb
                        pose_boxes.append(pb)
                        next_virtual_id -= 1
            except Exception as e:
                dbg("YOLO_PHONE_ERR", e)

        active_phones = self._last_phones if (now - self._last_phone_ts <= CONFIG["PHONE_TTL"]) else []
        return persons, active_phones


class PoseBehaviorStateMachine:
    """Tính Yaw/Pitch từ keypoint COCO, phát hiện cầm điện thoại quanh cổ tay & máy trạng thái có hysteresis."""

    def __init__(self):
        self._lock = threading.Lock()
        self._states: Dict[int, dict] = {}

    @staticmethod
    def _kp(kpts, idx):
        if not kpts or idx >= len(kpts):
            return None
        x, y, c = kpts[idx]
        if c < CONFIG["KEYPOINT_CONF"]:
            return None
        return float(x), float(y)

    @classmethod
    def compute_yaw_pitch(cls, kpts) -> Tuple[float, float, bool]:
        nose = cls._kp(kpts, 0)
        eye_l = cls._kp(kpts, 1)
        eye_r = cls._kp(kpts, 2)
        ear_l = cls._kp(kpts, 3)
        ear_r = cls._kp(kpts, 4)
        sh_l = cls._kp(kpts, 5)
        sh_r = cls._kp(kpts, 6)

        yaw = 0.0
        pitch = 0.0
        head_down = False

        if ear_l and ear_r and nose:
            mid_ear_x = 0.5 * (ear_l[0] + ear_r[0])
            ear_dist = max(1.0, abs(ear_l[0] - ear_r[0]))
            ratio = max(-1.0, min(1.0, 2.0 * (nose[0] - mid_ear_x) / ear_dist))
            yaw = math.degrees(math.asin(ratio))

            eyes = [p for p in (eye_l, eye_r) if p is not None]
            if eyes:
                eye_mid_y = sum(p[1] for p in eyes) / len(eyes)
                ear_mid_y = 0.5 * (ear_l[1] + ear_r[1])
                # Quy ước cúi = âm (eye_mid.y > ear_mid.y khi cúi -> âm)
                pitch = -((eye_mid_y - ear_mid_y) / ear_dist) * CONFIG["PITCH_SCALE"] + CONFIG["PITCH_OFFSET"]
        elif nose and (ear_l or ear_r):
            ear = ear_l or ear_r
            yaw = 55.0 if nose[0] >= ear[0] else -55.0
            eyes = [p for p in (eye_l, eye_r) if p is not None]
            if eyes:
                eye_mid_y = sum(p[1] for p in eyes) / len(eyes)
                dist = max(10.0, abs(nose[0] - ear[0]))
                pitch = -((eye_mid_y - ear[1]) / dist) * CONFIG["PITCH_SCALE"] + CONFIG["PITCH_OFFSET"]
        elif (sh_l or sh_r) and (ear_l is None and ear_r is None):
            # Mất conf mặt/tai nhưng vai còn -> coi là đầu cúi
            head_down = True
            pitch = -35.0

        return yaw, pitch, head_down

    @classmethod
    def check_phone_near_wrist(cls, bbox, kpts, phones: List[Tuple[float, float, float, float]]) -> Optional[Tuple[float, float, float, float]]:
        if not phones:
            return None
        sh_l = cls._kp(kpts, 5)
        sh_r = cls._kp(kpts, 6)
        wr_l = cls._kp(kpts, 9)
        wr_r = cls._kp(kpts, 10)

        if sh_l and sh_r:
            sh_w = math.hypot(sh_l[0] - sh_r[0], sh_l[1] - sh_r[1])
        else:
            sh_w = max(40.0, (bbox[2] - bbox[0]) * 0.6)
        wrist_rad = max(20.0, CONFIG["WRIST_RADIUS_RATIO"] * sh_w)

        wrists = [w for w in (wr_l, wr_r) if w is not None]
        if not wrists:
            return None

        exp = CONFIG["PHONE_EXPAND"]
        for pb in phones:
            px1, py1, px2, py2 = pb
            pcx = 0.5 * (px1 + px2)
            pcy = 0.5 * (py1 + py2)
            hw = 0.5 * (px2 - px1) * exp
            hh = 0.5 * (py2 - py1) * exp
            ex1, ey1, ex2, ey2 = pcx - hw, pcy - hh, pcx + hw, pcy + hh

            for wx, wy in wrists:
                # Khoảng cách từ tâm cổ tay tới bbox phone đã nới 1.3x
                cx = max(ex1, min(wx, ex2))
                cy = max(ey1, min(wy, ey2))
                if math.hypot(wx - cx, wy - cy) <= wrist_rad:
                    return pb
        return None

    def apply_gemini_override(self, track_id: int, ma_vi_pham: str, hanh_dong: str, prob: float, now: float):
        """Hợp nhất kết quả Gemini từ InferThread (có lock)."""
        with self._lock:
            st = self._states.get(track_id)
            if st is None:
                return
            st["gemini_ts"] = now
            st["gemini_action"] = hanh_dong
            st["gemini_ma"] = ma_vi_pham
            st["gemini_prob"] = prob
            if ma_vi_pham == "binh_thuong":
                st["status"] = "NORMAL"
                st["warn_since"] = None
                st["exempt_until"] = now + CONFIG["GEMINI_EXEMPT_NORMAL_SEC"]
                st["reason"] = ""
            elif prob >= CONFIG["EVID_PROB_THRESH"]:
                st["status"] = "ALERT"

    def update_track(self, tid: int, bbox, kpts, role: str, phones: List[Tuple[float, float, float, float]], now: float) -> dict:
        with self._lock:
            st = self._states.setdefault(tid, {
                "yaw": 0.0, "pitch": 0.0, "head_down": False,
                "status": "NORMAL", "reason": "",
                "warn_since": None, "normal_since": None,
                "phone_since": None, "exempt_until": 0.0,
                "gemini_ts": 0.0, "gemini_action": "", "gemini_ma": "", "gemini_prob": 0.0,
                "last_seen": now,
            })
            st["last_seen"] = now

            if role == "teacher":
                st["status"] = "TEACHER"
                st["reason"] = ""
                return {
                    "status": "TEACHER", "yaw": 0.0, "pitch": 0.0, "head_down": False,
                    "reason": "", "action_text": "Giáo viên", "ma_vi_pham": "", "prob": 0.0,
                    "phone_bbox": None,
                }

            raw_yaw, raw_pitch, head_down = self.compute_yaw_pitch(kpts)
            a = CONFIG["EMA_ANGLE_ALPHA"]
            st["yaw"] = st["yaw"] + a * (raw_yaw - st["yaw"])
            st["pitch"] = st["pitch"] + a * (raw_pitch - st["pitch"])
            st["head_down"] = head_down

            # Kiểm tra điện thoại gần cổ tay
            phone_hit = self.check_phone_near_wrist(bbox, kpts, phones)
            if phone_hit is not None:
                if st["phone_since"] is None:
                    st["phone_since"] = now
                if now - st["phone_since"] >= CONFIG["PHONE_SECONDS"]:
                    st["status"] = "ALERT"
                    st["reason"] = "co_dien_thoai"
            else:
                st["phone_since"] = None
                if st["reason"] == "co_dien_thoai" and (now - st["gemini_ts"] > CONFIG["GEMINI_TTL"]):
                    st["status"] = "NORMAL"
                    st["reason"] = ""

            # Kiểm tra kết luận Gemini còn hạn TTL (20s)
            gemini_valid = (now - st["gemini_ts"] <= CONFIG["GEMINI_TTL"]) and bool(st["gemini_ma"])
            if gemini_valid:
                if st["gemini_ma"] == "binh_thuong":
                    if st["status"] != "ALERT" or st["reason"] != "co_dien_thoai":
                        st["status"] = "NORMAL"
                elif st["gemini_prob"] >= CONFIG["EVID_PROB_THRESH"]:
                    st["status"] = "ALERT"
            elif st["status"] != "ALERT" or st["reason"] != "co_dien_thoai":
                # Máy trạng thái cục bộ với hysteresis + miễn WARNING 45s nếu Gemini vừa báo bình thường
                if now < st["exempt_until"]:
                    st["status"] = "NORMAL"
                    st["warn_since"] = None
                    st["reason"] = ""
                else:
                    yaw_bad = abs(st["yaw"]) > CONFIG["YAW_WARN_DEG"]
                    pitch_bad = (st["pitch"] < CONFIG["PITCH_WARN_DEG"]) or head_down
                    is_bad = yaw_bad or pitch_bad

                    exit_ratio = CONFIG["EXIT_RATIO"]
                    is_safe = (
                        abs(st["yaw"]) < CONFIG["YAW_WARN_DEG"] * exit_ratio
                        and st["pitch"] > CONFIG["PITCH_WARN_DEG"] * exit_ratio
                        and not head_down
                    )

                    if st["status"] == "NORMAL":
                        if is_bad:
                            if st["warn_since"] is None:
                                st["warn_since"] = now
                            if now - st["warn_since"] >= CONFIG["WARN_SECONDS"]:
                                st["status"] = "WARNING"
                                st["normal_since"] = None
                                st["reason"] = "cui_dau" if pitch_bad else "quay_ngang"
                        else:
                            st["warn_since"] = None
                    elif st["status"] == "WARNING":
                        if is_safe:
                            if st["normal_since"] is None:
                                st["normal_since"] = now
                            if now - st["normal_since"] >= CONFIG["EXIT_SECONDS"]:
                                st["status"] = "NORMAL"
                                st["warn_since"] = None
                                st["normal_since"] = None
                                st["reason"] = ""
                        else:
                            st["normal_since"] = None
                            st["reason"] = "cui_dau" if pitch_bad else ("quay_ngang" if yaw_bad else st["reason"])

            action_text = ""
            ma_vp = ""
            prob = 0.0
            if gemini_valid:
                action_text = st["gemini_action"]
                ma_vp = st["gemini_ma"]
                prob = st["gemini_prob"]
            elif st["status"] == "ALERT" and st["reason"] == "co_dien_thoai":
                action_text = "Cầm điện thoại"
                ma_vp = "dung_dien_thoai_trong_gio_hoc"
                prob = 0.85
            elif st["status"] == "WARNING":
                action_text = "Cúi đầu" if st["reason"] == "cui_dau" else "Quay ngang"

            return {
                "status": st["status"],
                "yaw": st["yaw"],
                "pitch": st["pitch"],
                "head_down": st["head_down"],
                "reason": st["reason"],
                "action_text": action_text,
                "ma_vi_pham": ma_vp,
                "prob": prob,
                "phone_bbox": phone_hit,
            }

    def cleanup(self, now: float):
        with self._lock:
            for tid in list(self._states.keys()):
                if now - self._states[tid]["last_seen"] > CONFIG["TRACK_EXPIRE_SEC"]:
                    del self._states[tid]


class CaptureThread(threading.Thread):
    """Đọc camera/video liên tục, luôn ghi đè frame mới nhất vào LatestSlot."""
    def __init__(self, frame_slot: LatestSlot, error_slot: LatestSlot, stop_evt: threading.Event,
                 source_type="camera", cam_id=0, video_path="", fps=30):
        super().__init__(daemon=True)
        self.frame_slot = frame_slot
        self.error_slot = error_slot
        self.stop_evt = stop_evt
        self.source_type = source_type
        self.cam_id = cam_id
        self.video_path = video_path
        self.fps = max(1, int(fps))
        self.cap = None

    def open(self):
        if cv2 is None:
            return False
        try:
            if self.source_type == "video":
                dbg("MO VIDEO", self.video_path)
                self.cap = cv2.VideoCapture(self.video_path)
            elif self.source_type == "stream":
                dbg("MO STREAM RTSP/IP", self.video_path)
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
                self.cap = cv2.VideoCapture(self.video_path, cv2.CAP_FFMPEG)
                if not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(self.video_path)
            else:
                dbg("MO CAMERA", self.cam_id)
                cid = int(self.cam_id)
                try:
                    self.cap = cv2.VideoCapture(cid, cv2.CAP_AVFOUNDATION)
                except Exception:
                    self.cap = cv2.VideoCapture(cid)
                if self.cap is None or not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(cid)

            if self.cap is not None:
                try:
                    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
                if self.source_type == "camera":
                    try:
                        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                    except Exception:
                        pass

            if self.cap is None or not self.cap.isOpened():
                dbg("MO NGUON THAT BAI")
                return False
            return True
        except Exception as e:
            dbg("LOI_MO_NGUON_EXCEPTION", e)
            return False

    def close(self):
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass
        self.cap = None
        dbg("DONG NGUON VIDEO")

    def run(self):
        try:
            if not self.open():
                dbg("KHONG THE MO NGUON VIDEO/CAM")
                src_desc = self.video_path if self.video_path else f"Camera {self.cam_id}"
                self.error_slot.set(f"Không thể mở nguồn ({src_desc}). Vui lòng kiểm tra quyền hoặc kết nối!")
                return

            # Nếu là video file, lấy fps gốc của video để phát đúng tốc độ thực
            if self.source_type == "video":
                try:
                    v_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    if 5.0 <= v_fps <= 60.0:
                        self.fps = int(round(v_fps))
                except Exception:
                    pass

            period = 1.0 / float(self.fps)

            while not self.stop_evt.is_set():
                t0 = time.monotonic()
                ok, frame = self.cap.read()

                if self.source_type == "video" and (not ok or frame is None):
                    try:
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        dbg("LOOP VIDEO VE DAU")
                    except Exception:
                        pass
                    time.sleep(0.01)
                    continue
                elif not ok or frame is None:
                    time.sleep(0.03)
                    continue

                if ok and frame is not None:
                    self.frame_slot.set((frame, time.monotonic()))

                dt = time.monotonic() - t0
                if dt < period:
                    time.sleep(period - dt)
        except Exception as e:
            dbg("CAPTURE_THREAD_ERR", e)
            self.error_slot.set(f"Lỗi luồng camera: {e}")
        finally:
            self.close()


class FaceThread(threading.Thread):
    """Nhận diện khuôn mặt trên crop đầu cho các track chưa khóa danh tính (round-robin, >= 1.2s retry)."""
    def __init__(self, face_req_slot: LatestSlot, face_stat_slot: LatestSlot,
                 stop_evt: threading.Event, face_engine: FaceEngine, tracker: SmartClassTracker):
        super().__init__(daemon=True)
        self.face_req_slot = face_req_slot
        self.face_stat_slot = face_stat_slot
        self.stop_evt = stop_evt
        self.face_engine = face_engine
        self.tracker = tracker
        self._last_try: Dict[int, float] = {}
        self._rr_cursor = 0
        self._ema_ms = 0.0
        self._last_seq = 0

    def run(self):
        dbg("BAT_FACE_THREAD")
        while not self.stop_evt.is_set():
            try:
                seq, pack = self.face_req_slot.get_if_new(self._last_seq)
                if pack is None:
                    time.sleep(0.05)
                    continue
                self._last_seq = seq
                if face_recognition is None:
                    time.sleep(0.2)
                    continue

                frame_bgr, candidates = pack  # candidates: list of (track_id, bbox, keypoints, age_frames)
                if frame_bgr is None or not candidates:
                    continue

                now = time.monotonic()
                eligible = []
                for cand in candidates:
                    tid, bbox, kpts, age_frames = cand
                    if age_frames < CONFIG["FACE_MIN_AGE_FRAMES"]:
                        continue
                    ident = self.tracker.get_identity(tid)
                    if ident and ident.get("locked"):
                        continue
                    if now - self._last_try.get(tid, 0.0) < CONFIG["FACE_RETRY_SEC"]:
                        continue
                    eligible.append(cand)

                if not eligible:
                    continue

                prof = get_profile()
                max_n = prof["FACE_PER_CYCLE"]
                n = len(eligible)
                picked = []
                for k in range(min(max_n, n)):
                    picked.append(eligible[(self._rr_cursor + k) % n])
                self._rr_cursor = (self._rr_cursor + len(picked)) % max(1, n)

                t0 = time.monotonic()
                for tid, bbox, kpts, _ in picked:
                    if self.stop_evt.is_set():
                        break
                    self._last_try[tid] = time.monotonic()
                    res = self.face_engine.recognize_crop(frame_bgr, bbox, keypoints=kpts)
                    if res and res.get("match"):
                        self.tracker.set_identity_vote(
                            tid,
                            res["ma_hs"],
                            res["ten_hs"],
                            res["lop"],
                            res.get("role", "student"),
                            res["distance"]
                        )
                ms = (time.monotonic() - t0) * 1000.0
                self._ema_ms = ms if self._ema_ms == 0.0 else (0.7 * self._ema_ms + 0.3 * ms)
                self.face_stat_slot.set(self._ema_ms)
            except Exception as e:
                dbg("FACE_THREAD_ERR", e)
                time.sleep(0.1)


class NguonAmThanh(threading.Thread):
    def __init__(self, out_q: queue.Queue, stop_evt: threading.Event,
                 record_sec=AUDIO_RECORD_SEC, sr=AUDIO_SR):
        super().__init__(daemon=True)
        self.out_q = out_q
        self.stop_evt = stop_evt
        self.record_sec = float(record_sec)
        self.sr = int(sr)
        self.enable = False
        self.lock = threading.Lock()

    def set_enable(self, v):
        with self.lock:
            self.enable = bool(v)

    def is_enable(self):
        with self.lock:
            return self.enable

    def _push_latest(self, item):
        try:
            while self.out_q.qsize() > 0:
                try:
                    self.out_q.get_nowait()
                except Exception:
                    break
            self.out_q.put_nowait(item)
        except Exception:
            pass

    def run(self):
        if sd is None:
            dbg("THIEU sounddevice -> KHONG GHI AM DUOC")
            while not self.stop_evt.is_set():
                time.sleep(0.5)
            return

        dbg("BAT THREAD AM THANH")
        while not self.stop_evt.is_set():
            if not self.is_enable():
                time.sleep(0.12)
                continue

            try:
                dur = self.record_sec
                frames = int(self.sr * dur)
                dbg("BAT GHI AM", dur, "s")
                audio = sd.rec(frames, samplerate=self.sr, channels=1, dtype="float32")
                sd.wait()
                samples = audio.reshape(-1)
                wav_path = save_audio_wav(samples, sr=self.sr, prefix="audio10s")
                if wav_path:
                    self._push_latest({
                        "wav_path": wav_path,
                        "ts": time.time()
                    })
                    dbg("GHI AM XONG", wav_path)
                else:
                    dbg("KHONG LUU DUOC AM THANH")
            except Exception as e:
                dbg("GHI AM LOI", e)
                time.sleep(0.3)


class InferThread(threading.Thread):
    """Luồng AI trung tâm: đọc latest frame -> SmartClassTracker -> PoseBehaviorStateMachine ->
    điều phối FaceThread, Gemini Set-of-Mark (executor) và upload bằng chứng (executor)."""

    def __init__(self,
                 frame_slot: LatestSlot,
                 infer_slot: LatestSlot,
                 face_req_slot: LatestSlot,
                 face_stat_slot: LatestSlot,
                 gemini_slot: LatestSlot,
                 audio_q: queue.Queue,
                 stop_evt: threading.Event,
                 tracker: SmartClassTracker,
                 pose_sm: PoseBehaviorStateMachine,
                 face_engine: FaceEngine,
                 beh_engine: GeminiBehaviorEngine,
                 audio_engine: GeminiAudioEngine,
                 web_up: WebUploader,
                 executor: BoundedExecutor,
                 device_id="pc_cam",
                 enable_behavior=True):
        super().__init__(daemon=True)
        self.frame_slot = frame_slot
        self.infer_slot = infer_slot
        self.face_req_slot = face_req_slot
        self.face_stat_slot = face_stat_slot
        self.gemini_slot = gemini_slot
        self.audio_q = audio_q
        self.stop_evt = stop_evt

        self.tracker = tracker
        self.pose_sm = pose_sm
        self.face_engine = face_engine
        self.beh_engine = beh_engine
        self.audio_engine = audio_engine
        self.web_up = web_up
        self.executor = executor
        self.device_id = device_id
        self.enable_behavior = bool(enable_behavior)

        self._last_frame_seq = 0
        self._last_gemini_seq = 0
        self._gemini_inflight = False
        self._last_gemini_ts = 0.0
        self._gemini_lock = threading.Lock()
        self._focus_pct = 0

        self._infer_fps = float(get_profile()["INFER_FPS"])
        self._ema_infer_ms = 0.0
        self._track_ages: Dict[int, int] = {}
        self._upload_cooldowns: Dict[str, float] = {}

        self._last_audio_wav = ""
        self._audio_inflight = False
        self._audio_lock = threading.Lock()
        self._audio_top = ""
        self._audio_prob = 0.0
        self._audio_transcript = ""
        self._sync_status = "Đồng bộ máy chủ: Sẵn sàng"
        self._sync_color = "#64748b"

    def set_enable_behavior(self, v: bool):
        self.enable_behavior = bool(v)

    def _pop_latest_audio_wav(self) -> str:
        last = None
        while True:
            try:
                p = self.audio_q.get_nowait()
            except Exception:
                break
            last = p
            if self.audio_q.qsize() <= 0:
                break
        if isinstance(last, dict) and last.get("wav_path"):
            self._last_audio_wav = last["wav_path"]
        return self._last_audio_wav

    def _run_gemini_som(self, frame_copy, suspects_copy: List[TrackState]):
        try:
            res = self.beh_engine.analyze_image(frame_copy, suspects=suspects_copy)
            if isinstance(res, dict):
                self.gemini_slot.set(res)
        except Exception as e:
            dbg("GEMINI_SOM_ERR", e)
        finally:
            with self._gemini_lock:
                self._gemini_inflight = False
                self._last_gemini_ts = time.monotonic()

    def _run_audio_task(self, wav_path: str, thoi_diem: str):
        try:
            res, txt = self.audio_engine.analyze_audio(wav_path, thoi_diem)
            if isinstance(res, dict):
                top = str(res.get("hanh_vi_top") or "").strip()
                prob = float(res.get("prob_top") or 0.0)
                with self._audio_lock:
                    self._audio_top = top
                    self._audio_prob = prob
                    self._audio_transcript = txt or ""
        except Exception as e:
            dbg("AUDIO_TASK_ERR", e)
        finally:
            with self._audio_lock:
                self._audio_inflight = False

    def _run_evidence_upload(self, frame_copy, tracks_copy: List[TrackState], hud_stats: dict,
                             target: TrackState, wav_path: str):
        try:
            annotated = ve_khung_va_ten_pil(frame_copy, tracks_copy, som_mode=False, hud_stats=hud_stats)
            evid_full = save_evidence_image(annotated, prefix=f"vp_{target.ma_vi_pham}")

            # Lưu thêm crop riêng của học sinh vi phạm
            h0, w0 = frame_copy.shape[:2]
            x1, y1, x2, y2 = target.bbox
            cx1, cy1 = max(0, int(x1)), max(0, int(y1))
            cx2, cy2 = min(w0, int(x2)), min(h0, int(y2))
            if cx2 - cx1 >= 20 and cy2 - cy1 >= 20:
                save_evidence_image(frame_copy[cy1:cy2, cx1:cx2], prefix=f"crop_id{target.track_id}")

            if not target.ma_hs:
                dbg("LOCAL_ONLY_EVIDENCE (track chưa nhận diện ma_hs)", f"#{target.track_id}", target.ma_vi_pham)

            label = HANH_VI_LABEL.get(target.ma_vi_pham, target.ma_vi_pham)
            resp = self.web_up.upload_event(
                ma_hs=target.ma_hs,
                ten_hs=target.display_name(),
                lop=target.lop,
                hanh_vi=label,
                confidence=target.prob * 100.0,
                thoi_gian=time_str_now(),
                device_id=self.device_id,
                frame_bgr=None,
                image_path=evid_full,
                audio_path=wav_path,
                extra_json={
                    "track_id": target.track_id,
                    "hanh_dong_cu_the": target.action_text,
                    "yaw": round(target.yaw, 1),
                    "pitch": round(target.pitch, 1),
                }
            )
            if isinstance(resp, dict) and resp.get("ok"):
                self._sync_status = f"Đã đồng bộ: {target.display_name()}"
                self._sync_color = "#10b981"
            else:
                self._sync_status = "Đồng bộ: Lưu local"
                self._sync_color = "#f59e0b"
        except Exception as e:
            dbg("UPLOAD_EVID_ERR", e)

    def _fallback_detect(self, frame) -> List[dict]:
        """Chế độ fallback an toàn khi chưa cài ultralytics."""
        faces = self.face_engine.detect_faces_haar(frame)
        persons = []
        for idx, f in enumerate(faces, start=1):
            top, right, bottom, left = f["box"]
            persons.append({
                "track_id": idx,
                "bbox": (float(left), float(top), float(right), float(bottom)),
                "keypoints": None,
            })
        return persons

    def run(self):
        dbg("BAT_INFER_THREAD", f"infer_fps={self._infer_fps}")
        last_processed_wav = ""

        while not self.stop_evt.is_set():
            try:
                t_loop = time.monotonic()
                seq, f_pack = self.frame_slot.get_if_new(self._last_frame_seq)
                if f_pack is None:
                    time.sleep(0.015)
                    continue
                self._last_frame_seq = seq
                frame = f_pack[0]
                if frame is None:
                    continue

                now = time.monotonic()

                # 1. Hợp nhất kết quả Gemini Set-of-Mark (nếu có)
                g_seq, g_res = self.gemini_slot.get_if_new(self._last_gemini_seq)
                if isinstance(g_res, dict):
                    self._last_gemini_seq = g_seq
                    self._focus_pct = int(g_res.get("muc_do_tap_trung_chung", 0) or 0)
                    for item in g_res.get("chi_tiet_tung_nguoi", []):
                        self.pose_sm.apply_gemini_override(
                            int(item["id"]),
                            item["ma_vi_pham"],
                            item["hanh_dong_cu_the"],
                            float(item["prob"]),
                            now
                        )

                # 2. Chạy YOLO pose+track + phone (hoặc fallback nếu thiếu ultralytics)
                if self.tracker.ready:
                    persons, phones = self.tracker.process(frame)
                else:
                    persons = self._fallback_detect(frame)
                    phones = []

                # 3. Gửi ứng viên chưa khóa danh tính sang FaceThread
                face_candidates = []
                active_ids = set()
                for p in persons:
                    tid = p["track_id"]
                    active_ids.add(tid)
                    age = self._track_ages.get(tid, 0) + 1
                    self._track_ages[tid] = age
                    ident = self.tracker.get_identity(tid)
                    if not (ident and ident.get("locked")):
                        face_candidates.append((tid, p["bbox"], p["keypoints"], age))

                for stale in list(self._track_ages.keys()):
                    if stale not in active_ids:
                        del self._track_ages[stale]

                if face_candidates:
                    self.face_req_slot.set((frame, face_candidates))

                # 4. Cập nhật máy trạng thái Yaw/Pitch/Phone và tạo danh sách TrackState
                tracks: List[TrackState] = []
                suspects: List[TrackState] = []
                total_st = normal_st = warn_st = alert_st = 0

                for p in persons:
                    tid = p["track_id"]
                    ident = self.tracker.get_identity(tid) or {}
                    role = ident.get("role", "student")
                    sm_res = self.pose_sm.update_track(tid, p["bbox"], p["keypoints"], role, phones, now)

                    tr = TrackState(
                        track_id=tid,
                        bbox=p["bbox"],
                        role=role,
                        ma_hs=ident.get("ma_hs", ""),
                        ten_hs=ident.get("ten_hs", ""),
                        lop=ident.get("lop", ""),
                        locked=bool(ident.get("locked", False)),
                        status=sm_res["status"],
                        action_text=sm_res["action_text"],
                        ma_vi_pham=sm_res["ma_vi_pham"],
                        prob=sm_res["prob"],
                        yaw=sm_res["yaw"],
                        pitch=sm_res["pitch"],
                        head_down=sm_res["head_down"],
                        has_phone=(sm_res["phone_bbox"] is not None),
                        phone_bbox=sm_res["phone_bbox"],
                        keypoints=p["keypoints"],
                    )
                    tracks.append(tr)

                    if role != "teacher":
                        total_st += 1
                        if tr.status == "ALERT":
                            alert_st += 1
                            suspects.append(tr)
                        elif tr.status == "WARNING":
                            warn_st += 1
                            suspects.append(tr)
                        else:
                            normal_st += 1

                self.pose_sm.cleanup(now)
                hud_stats = {"total": total_st, "normal": normal_st, "warning": warn_st, "alert": alert_st}

                # 5. Kích hoạt Gemini Set-of-Mark bất đồng bộ (nếu đủ điều kiện)
                if self.enable_behavior and CONFIG["GEMINI_ENABLED"] and suspects:
                    with self._gemini_lock:
                        can_call = (not self._gemini_inflight) and (now - self._last_gemini_ts >= CONFIG["GEMINI_COOLDOWN"])
                        if can_call:
                            self._gemini_inflight = True
                            self._last_gemini_ts = now
                    if can_call:
                        ok_sub = self.executor.submit_nowait(self._run_gemini_som, frame.copy(), list(suspects))
                        if not ok_sub:
                            with self._gemini_lock:
                                self._gemini_inflight = False

                # 6. Xử lý âm thanh bất đồng bộ nếu có file wav mới
                thoi_diem = phan_loai_thoi_diem()
                wav_path = self._pop_latest_audio_wav()
                if self.enable_behavior and CONFIG["GEMINI_ENABLED"] and wav_path and wav_path != last_processed_wav:
                    with self._audio_lock:
                        if not self._audio_inflight:
                            self._audio_inflight = True
                            last_processed_wav = wav_path
                            ok_aud = self.executor.submit_nowait(self._run_audio_task, wav_path, thoi_diem)
                            if not ok_aud:
                                self._audio_inflight = False

                # 7. Lưu bằng chứng & đồng bộ web cho từng học sinh có prob > 0.35 (cooldown 60s)
                if self.enable_behavior:
                    for tr in tracks:
                        if tr.role == "teacher":
                            continue
                        if tr.prob > CONFIG["EVID_PROB_THRESH"] and tr.ma_vi_pham and tr.ma_vi_pham != "binh_thuong":
                            ckey = (tr.ma_hs or f"track_{tr.track_id}") + "|" + tr.ma_vi_pham
                            last_up = self._upload_cooldowns.get(ckey, 0.0)
                            if now - last_up >= CONFIG["WEB_UPLOAD_COOLDOWN"]:
                                self._upload_cooldowns[ckey] = now
                                self.executor.submit_nowait(
                                    self._run_evidence_upload,
                                    frame.copy(),
                                    list(tracks),
                                    dict(hud_stats),
                                    tr,
                                    wav_path
                                )

                # 8. Tự điều tiết INFER_FPS (P4)
                infer_ms = (time.monotonic() - t_loop) * 1000.0
                self._ema_infer_ms = infer_ms if self._ema_infer_ms == 0.0 else (0.7 * self._ema_infer_ms + 0.3 * infer_ms)
                budget_ms = 1000.0 / max(1.0, self._infer_fps)
                if self._ema_infer_ms > budget_ms:
                    self._infer_fps = max(float(CONFIG["INFER_FPS_MIN"]), self._infer_fps - 0.5)
                elif self._ema_infer_ms < budget_ms * 0.65:
                    self._infer_fps = min(float(CONFIG["INFER_FPS_MAX"]), self._infer_fps + 0.25)

                _, face_ms = self.face_stat_slot.get()
                face_ms = float(face_ms or 0.0)

                # Chuẩn bị tóm tắt cho sidebar
                if alert_st > 0:
                    st_txt = f"⚠️ Phát hiện {alert_st} vi phạm"
                    st_col = "#ef4444"
                elif warn_st > 0:
                    st_txt = f"🔔 {warn_st} học sinh cần chú ý"
                    st_col = "#f59e0b"
                else:
                    st_txt = "✅ Bình thường (Đang giám sát)"
                    st_col = "#10b981"

                locked_names = [f"{tr.display_name()}" for tr in tracks if tr.locked and tr.role != "teacher"]
                if locked_names:
                    face_txt = "Đã nhận diện: " + ", ".join(locked_names[:3]) + (f" (+{len(locked_names)-3})" if len(locked_names) > 3 else "")
                else:
                    face_txt = f"Đang theo dõi: {total_st} học sinh"

                with self._audio_lock:
                    a_top, a_prob = self._audio_top, self._audio_prob
                if a_top and a_top != "im_lang":
                    a_lbl = HANH_VI_AUDIO_LABEL.get(a_top, a_top)
                    audio_txt = f"Âm thanh: {a_lbl} ({a_prob*100:.0f}%)"
                else:
                    audio_txt = "Âm thanh: Bình thường"

                self.infer_slot.set({
                    "tracks": tracks,
                    "hud_stats": hud_stats,
                    "status_txt": st_txt,
                    "status_color": st_col,
                    "sync_txt": self._sync_status,
                    "sync_color": self._sync_color,
                    "face_txt": face_txt,
                    "time_txt": f"Thời điểm: {thoi_diem} | Sĩ số: {total_st}",
                    "beh_txt": f"Cảnh báo: {warn_st} | Vi phạm: {alert_st}",
                    "focus_txt": f"Tập trung: {self._focus_pct}%" if self._focus_pct else "Tập trung: -",
                    "audio_txt": audio_txt,
                    "debug_info": {
                        "infer_fps": round(self._infer_fps, 1),
                        "infer_ms": self._ema_infer_ms,
                        "face_ms": face_ms,
                        "device": self.tracker.device,
                    }
                })

                sleep_t = (1.0 / max(1.0, self._infer_fps)) - (time.monotonic() - t_loop)
                if sleep_t > 0.002:
                    time.sleep(sleep_t)
            except Exception as e:
                dbg("INFER_THREAD_ERR", e)
                time.sleep(0.05)


class VideoWidget(QtWidgets.QWidget):
    """Widget video tuỳ biến vẽ frame + overlay bằng QPainter, zero-copy QImage, tái dùng QPen/QBrush/QFont."""
    _HAS_BGR888 = hasattr(QtGui.QImage, "Format_BGR888")

    def __init__(self):
        super().__init__()
        self.setMinimumSize(480, 320)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.setAttribute(QtCore.Qt.WA_OpaquePaintEvent, True)

        self._img_buf = None   # giữ tham chiếu mảng numpy tránh GC
        self._qimg: Optional[QtGui.QImage] = None
        self._frame_w = 0
        self._frame_h = 0

        self._tracks: List[TrackState] = []
        self._smooth_boxes: Dict[int, Tuple[float, float, float, float]] = {}
        self._hud_stats = {"total": 0, "normal": 0, "warning": 0, "alert": 0}
        self._placeholder = "📹 Chọn nguồn và nhấn '▶ Chạy AI' để bắt đầu"
        self._status_banner = ""

        # Debug overlay (F3)
        self.show_debug = False
        self._debug_info = {}

        # Pre-allocate QPen / QBrush / QFont (tạo 1 lần, tái dùng)
        self._bg_brush = QtGui.QBrush(QtGui.QColor(9, 13, 22))
        self._hud_brush = QtGui.QBrush(QtGui.QColor(15, 23, 42, 205))
        self._dbg_brush = QtGui.QBrush(QtGui.QColor(15, 23, 42, 215))
        self._ang_brush = QtGui.QBrush(QtGui.QColor(30, 41, 59, 210))
        self._kpt_brush = QtGui.QBrush(QtGui.QColor(56, 189, 248))

        self._pens = {
            "NORMAL":  QtGui.QPen(QtGui.QColor(16, 185, 129), 2.5),
            "WARNING": QtGui.QPen(QtGui.QColor(245, 158, 11), 2.5),
            "ALERT":   QtGui.QPen(QtGui.QColor(239, 68, 68), 3.0),
            "TEACHER": QtGui.QPen(QtGui.QColor(59, 130, 246), 2.5),
        }
        self._brushes = {
            "NORMAL":  QtGui.QBrush(QtGui.QColor(16, 185, 129, 225)),
            "WARNING": QtGui.QBrush(QtGui.QColor(245, 158, 11, 225)),
            "ALERT":   QtGui.QBrush(QtGui.QColor(239, 68, 68, 230)),
            "TEACHER": QtGui.QBrush(QtGui.QColor(59, 130, 246, 225)),
        }
        self._phone_pen = QtGui.QPen(QtGui.QColor(239, 68, 68), 2.0, QtCore.Qt.DashLine)
        self._white_pen = QtGui.QPen(QtGui.QColor(255, 255, 255))
        self._muted_pen = QtGui.QPen(QtGui.QColor(148, 163, 184))
        self._cyan_pen = QtGui.QPen(QtGui.QColor(56, 189, 248))

        font_family = "Arial"
        self._font_hud = QtGui.QFont(font_family, 11, QtGui.QFont.Bold)
        self._font_tag = QtGui.QFont(font_family, 10, QtGui.QFont.Bold)
        self._font_sub = QtGui.QFont(font_family, 9)
        self._font_dbg = QtGui.QFont("Menlo", 10)
        self._fm_tag = QtGui.QFontMetrics(self._font_tag)
        self._fm_sub = QtGui.QFontMetrics(self._font_sub)

    def set_placeholder(self, text: str):
        self._placeholder = text
        self.update()

    def set_status_banner(self, text: str):
        self._status_banner = text
        self.update()

    def update_frame(self, frame_bgr, tracks: Optional[List[TrackState]] = None,
                     hud_stats: Optional[dict] = None, debug_info: Optional[dict] = None):
        if frame_bgr is not None and cv2 is not None:
            h, w = frame_bgr.shape[:2]
            if self._HAS_BGR888:
                buf = np.ascontiguousarray(frame_bgr)
                qimg = QtGui.QImage(buf.data, w, h, buf.strides[0], QtGui.QImage.Format_BGR888)
            else:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                buf = np.ascontiguousarray(rgb)
                qimg = QtGui.QImage(buf.data, w, h, buf.strides[0], QtGui.QImage.Format_RGB888)
            self._img_buf = buf
            self._qimg = qimg
            self._frame_w = w
            self._frame_h = h

        if tracks is not None:
            alpha = CONFIG["EMA_BBOX_ALPHA"]
            active_ids = set()
            for tr in tracks:
                tid = tr.track_id
                active_ids.add(tid)
                bx = tr.bbox
                if tid in self._smooth_boxes:
                    px1, py1, px2, py2 = self._smooth_boxes[tid]
                    sb = (
                        px1 + alpha * (bx[0] - px1),
                        py1 + alpha * (bx[1] - py1),
                        px2 + alpha * (bx[2] - px2),
                        py2 + alpha * (bx[3] - py2),
                    )
                else:
                    sb = bx
                self._smooth_boxes[tid] = sb
                tr.smooth_bbox = sb
            # Dọn smooth_boxes không còn trong tracks
            for stale_id in list(self._smooth_boxes.keys()):
                if stale_id not in active_ids:
                    del self._smooth_boxes[stale_id]
            self._tracks = tracks

        if hud_stats is not None:
            self._hud_stats = hud_stats
        if debug_info is not None:
            self._debug_info = debug_info
        self.update()

    def clear_frame(self):
        self._qimg = None
        self._img_buf = None
        self._tracks = []
        self._smooth_boxes.clear()
        self.update()

    def paintEvent(self, event):
        t0 = time.monotonic()
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, False)
        w_wid = self.width()
        h_wid = self.height()
        painter.fillRect(0, 0, w_wid, h_wid, self._bg_brush)

        if self._qimg is None or self._frame_w <= 0 or self._frame_h <= 0:
            painter.setPen(self._muted_pen)
            painter.setFont(self._font_hud)
            msg = self._status_banner or self._placeholder
            painter.drawText(self.rect(), QtCore.Qt.AlignCenter, msg)
            painter.end()
            return

        # Tính vùng vẽ giữ nguyên tỷ lệ khung hình
        scale = min(w_wid / float(self._frame_w), h_wid / float(self._frame_h))
        dw = int(self._frame_w * scale)
        dh = int(self._frame_h * scale)
        ox = (w_wid - dw) // 2
        oy = (h_wid - dh) // 2
        target_rect = QtCore.QRect(ox, oy, dw, dh)
        painter.drawImage(target_rect, self._qimg)

        # Vẽ từng TrackState
        for tr in self._tracks:
            x1, y1, x2, y2 = tr.smooth_bbox if tr.smooth_bbox != (0.0, 0.0, 0.0, 0.0) else tr.bbox
            sx1 = int(ox + x1 * scale)
            sy1 = int(oy + y1 * scale)
            sx2 = int(ox + x2 * scale)
            sy2 = int(oy + y2 * scale)
            bw = max(4, sx2 - sx1)
            bh = max(4, sy2 - sy1)

            st = tr.status if tr.status in self._pens else "NORMAL"
            painter.setPen(self._pens[st])
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawRect(sx1, sy1, bw, bh)

            # Vẽ điểm vai (5,6) và cổ tay (9,10)
            if tr.keypoints:
                painter.setPen(QtCore.Qt.NoPen)
                painter.setBrush(self._kpt_brush)
                for kidx in (5, 6, 9, 10):
                    if kidx < len(tr.keypoints):
                        kx, ky, kc = tr.keypoints[kidx]
                        if kc >= CONFIG["KEYPOINT_CONF"]:
                            px = int(ox + kx * scale)
                            py = int(oy + ky * scale)
                            painter.drawEllipse(px - 3, py - 3, 6, 6)

            # Vẽ khung điện thoại nếu có
            if tr.phone_bbox is not None:
                px1, py1, px2, py2 = tr.phone_bbox
                painter.setPen(self._phone_pen)
                painter.setBrush(QtCore.Qt.NoBrush)
                painter.drawRect(
                    int(ox + px1 * scale),
                    int(oy + py1 * scale),
                    max(4, int((px2 - px1) * scale)),
                    max(4, int((py2 - py1) * scale))
                )

            # Nhãn trên đầu: "Tên HS | Lớp | Hành động cụ thể"
            parts = [tr.display_name()]
            if tr.lop:
                parts.append(tr.lop)
            if tr.action_text:
                parts.append(tr.action_text)
            top_lbl = " | ".join(parts)

            painter.setFont(self._font_tag)
            tw = self._fm_tag.horizontalAdvance(top_lbl) + 12
            th = self._fm_tag.height() + 4
            tx = max(ox, min(ox + dw - tw, sx1))
            ty = max(oy + 32, sy1 - th - 2)
            painter.fillRect(tx, ty, tw, th, self._brushes[st])
            painter.setPen(self._white_pen)
            painter.drawText(tx + 6, ty + th - self._fm_tag.descent() - 2, top_lbl)

            # Nhãn dưới khung: "Yaw/Pitch" (bỏ qua giáo viên)
            if tr.role != "teacher":
                ang_lbl = f"Yaw {tr.yaw:+.0f}° / Pitch {'Cúi' if tr.head_down else f'{tr.pitch:+.0f}°'}"
                painter.setFont(self._font_sub)
                aw = self._fm_sub.horizontalAdvance(ang_lbl) + 10
                ah = self._fm_sub.height() + 3
                ax = max(ox, min(ox + dw - aw, sx1))
                ay = min(oy + dh - ah, sy2 + 2)
                painter.fillRect(ax, ay, aw, ah, self._ang_brush)
                painter.setPen(self._white_pen)
                painter.drawText(ax + 5, ay + ah - self._fm_sub.descent() - 1, ang_lbl)

        # Thanh HUD trên cùng
        hud_h = 30
        painter.fillRect(ox, oy, dw, hud_h, self._hud_brush)
        painter.setFont(self._font_hud)
        painter.setPen(self._white_pen)
        hud_text = (
            f"  SĨ SỐ: {self._hud_stats.get('total', 0)}   |   "
            f"BÌNH THƯỜNG: {self._hud_stats.get('normal', 0)}   |   "
            f"CẢNH BÁO: {self._hud_stats.get('warning', 0)}   |   "
            f"VI PHẠM: {self._hud_stats.get('alert', 0)}"
        )
        if self._status_banner:
            hud_text += f"   |   {self._status_banner}"
        painter.drawText(ox + 6, oy + 20, hud_text)

        # Debug overlay (F3)
        if self.show_debug and self._debug_info:
            dbg_lines = [
                f"UI FPS    : {self._debug_info.get('ui_fps', 0.0):.1f}",
                f"INFER FPS : {self._debug_info.get('infer_fps', 0)} (avg {self._debug_info.get('infer_ms', 0.0):.1f} ms)",
                f"FACE MS   : {self._debug_info.get('face_ms', 0.0):.1f} ms",
                f"PENDING   : {self._debug_info.get('pending', 0)} jobs",
                f"PROFILE   : {CONFIG['PERF_PROFILE']} ({self._debug_info.get('device', 'cpu')})",
            ]
            painter.setFont(self._font_dbg)
            box_w = 290
            box_h = len(dbg_lines) * 18 + 14
            dx = ox + dw - box_w - 10
            dy = oy + hud_h + 10
            painter.fillRect(dx, dy, box_w, box_h, self._dbg_brush)
            painter.setPen(self._cyan_pen)
            for idx_l, line in enumerate(dbg_lines):
                painter.drawText(dx + 10, dy + 18 + idx_l * 18, line)

        painter.end()
        dt_ms = (time.monotonic() - t0) * 1000.0
        if dt_ms > 50.0:
            dbg("WARN_PAINT_SLOW", f"{dt_ms:.1f}ms")


ImageLabel = VideoWidget  # Alias tương thích ngược


class MainUI(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Hệ thống Giám sát vi phạm học sinh")
        self.resize(1320, 760)
        self.setMinimumSize(1024, 600)

        dam_bao_thu_muc()

        self.facedb = FaceDB(DB_FACE_JSON, DB_FACE_DIR)
        self.face_engine = FaceEngine(self.facedb)
        self.tracker = SmartClassTracker()
        self.pose_sm = PoseBehaviorStateMachine()
        self.beh_engine = GeminiBehaviorEngine(GEMINI_MODEL)
        self.audio_engine = GeminiAudioEngine(GEMINI_MODEL)
        self.web_up = WebUploader(API_URL)

        self.stop_evt = threading.Event()

        # Latest-only slots (P2)
        self.frame_slot = LatestSlot()
        self.error_slot = LatestSlot()
        self.infer_slot = LatestSlot()
        self.face_req_slot = LatestSlot()
        self.face_stat_slot = LatestSlot()
        self.gemini_slot = LatestSlot()
        self.q_audio = queue.Queue(maxsize=2)

        self.executor = BoundedExecutor(
            max_workers=CONFIG["EXECUTOR_WORKERS"],
            max_pending=CONFIG["EXECUTOR_MAX_PENDING"]
        )

        self.th_src = None
        self.th_ai = None
        self.th_face = None
        self.th_audio = None

        self.device_id = "pc_cam"
        self.frame_last = None
        self._last_frame_seq = 0
        self._last_infer_seq = 0
        self._last_err_seq = 0
        self.hoc_panel_visible = False
        self.video_path = ""
        self.audio_running = False

        # Hiệu năng & Debug (F3)
        self._ui_fps = 0.0
        self._last_ui_ts = time.monotonic()
        self._last_dbg_log_ts = time.monotonic()
        self._last_sidebar_ts = 0.0
        self._last_sidebar_hash = ""
        self._alert_rows: List[QtWidgets.QLabel] = []

        self._build_ui()
        self._apply_style()

        self._sig_enroll_progress.connect(self._on_enroll_progress)
        self._sig_enroll_done.connect(self._on_enroll_done)

        self._shortcut_f3 = QtWidgets.QShortcut(QtGui.QKeySequence("F3"), self)
        self._shortcut_f3.activated.connect(self._toggle_debug_overlay)

        self._start_audio_thread()

        # Nạp + warm-up YOLO model trong thread nền (P7)
        self.view.set_status_banner("Đang tải model…")
        self.executor.submit_nowait(self.tracker.load_and_warmup)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._on_timer)
        self.timer.start(CONFIG["UI_TIMER_MS"])

    def _toggle_debug_overlay(self):
        self.view.show_debug = not self.view.show_debug
        self.view.update()
        dbg("DEBUG_OVERLAY", "ON" if self.view.show_debug else "OFF")

    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)

        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # ---------------- HEADER ----------------
        header = QtWidgets.QFrame()
        header.setObjectName("header")
        hl = QtWidgets.QHBoxLayout(header)
        hl.setContentsMargins(14, 8, 14, 8)
        hl.setSpacing(12)

        self.lbl_logo = QtWidgets.QLabel()
        self.lbl_logo.setFixedSize(36, 36)
        if os.path.isfile(SCHOOL_LOGO):
            pix = QtGui.QPixmap(SCHOOL_LOGO)
            self.lbl_logo.setPixmap(pix.scaled(36, 36, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
        else:
            self.lbl_logo.setText("🏫")
            self.lbl_logo.setAlignment(QtCore.Qt.AlignCenter)

        self.lbl_title = QtWidgets.QLabel("Giám Sát Học Sinh")
        self.lbl_title.setStyleSheet("font-size:16px; font-weight:800; color:#0f172a;")

        self.lbl_key_status = QtWidgets.QLabel("Key: - | Face: - | CV: - | HTTP: -")
        self.lbl_key_status.setStyleSheet("font-size:11.5px; font-weight:600; color:#475569; background:#f1f5f9; border-radius:6px; padding:4px 8px;")

        left_header_box = QtWidgets.QHBoxLayout()
        left_header_box.setSpacing(8)
        left_header_box.addWidget(self.lbl_logo)
        left_header_box.addWidget(self.lbl_title)
        left_header_box.addSpacing(6)
        left_header_box.addWidget(self.lbl_key_status)

        left_wrap = QtWidgets.QWidget()
        left_wrap.setLayout(left_header_box)

        # Action Buttons
        self.btn_run_ai = QtWidgets.QPushButton("▶ Chạy AI")
        self.btn_run_ai.setObjectName("btn_run_ai")
        self.btn_run_ai.clicked.connect(self._start_with_ai)

        self.btn_run_face = QtWidgets.QPushButton("👤 Nhận diện")
        self.btn_run_face.setObjectName("btn_run_face")
        self.btn_run_face.clicked.connect(self._start_face_only)

        self.btn_stop = QtWidgets.QPushButton("⏹ Dừng")
        self.btn_stop.setObjectName("btn_stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_monitor)

        self.btn_audio_toggle = QtWidgets.QPushButton("🎙️ Micro: TẮT")
        self.btn_audio_toggle.setObjectName("btn_toggle")
        self.btn_audio_toggle.clicked.connect(self._toggle_audio)

        self.btn_hoc_toggle = QtWidgets.QPushButton("🎓 Học mặt")
        self.btn_hoc_toggle.setObjectName("btn_toggle")
        self.btn_hoc_toggle.clicked.connect(self._toggle_hoc_panel)

        self.btn_gemini_toggle = QtWidgets.QPushButton("🤖 Gemini: BẬT" if CONFIG["GEMINI_ENABLED"] else "🤖 Gemini: TẮT")
        self.btn_gemini_toggle.setObjectName("btn_toggle")
        self.btn_gemini_toggle.clicked.connect(self._toggle_gemini)

        right_header_box = QtWidgets.QHBoxLayout()
        right_header_box.setSpacing(8)
        right_header_box.addWidget(self.btn_run_ai)
        right_header_box.addWidget(self.btn_run_face)
        right_header_box.addWidget(self.btn_stop)
        right_header_box.addWidget(self.btn_audio_toggle)
        right_header_box.addWidget(self.btn_hoc_toggle)
        right_header_box.addWidget(self.btn_gemini_toggle)

        right_wrap = QtWidgets.QWidget()
        right_wrap.setLayout(right_header_box)

        hl.addWidget(left_wrap)
        hl.addStretch(1)
        hl.addWidget(right_wrap)

        # ---------------- BODY (SPLIT 2 COLUMNS) ----------------
        body_split = QtWidgets.QHBoxLayout()
        body_split.setSpacing(10)

        # --- CỘT TRÁI: VIDEO & CHỌN NGUỒN (70%) ---
        left_col = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left_col)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(8)

        # Thanh chọn nguồn
        source_bar = QtWidgets.QFrame()
        source_bar.setObjectName("source_bar")
        s_layout = QtWidgets.QHBoxLayout(source_bar)
        s_layout.setContentsMargins(10, 6, 10, 6)
        s_layout.setSpacing(8)

        lbl_src_title = QtWidgets.QLabel("Nguồn camera:")
        lbl_src_title.setStyleSheet("font-size:12.5px; font-weight:700; color:#334155;")

        self.cbo_source = QtWidgets.QComboBox()
        self.cbo_source.addItems([
            "🎬 Video tệp (.mp4, .avi)",
            "📹 Webcam 0 (Mặc định)",
            "📹 Webcam 1 (Phụ / USB)",
            "🌐 Luồng IP / RTSP Camera"
        ])
        self.cbo_source.currentIndexChanged.connect(self._on_source_changed)

        self.btn_chon_video = QtWidgets.QPushButton("📂 Chọn file video...")
        self.btn_chon_video.setObjectName("btn_secondary")
        self.btn_chon_video.clicked.connect(self._chon_video)

        self.lbl_video = QtWidgets.QLabel("")
        self.lbl_video.setStyleSheet("font-size:12px; color:#475569; font-weight:600;")

        self.ed_stream_url = QtWidgets.QLineEdit()
        self.ed_stream_url.setPlaceholderText("Nhập URL: rtsp://username:password@192.168.1.100:554/stream hoặc http://...")
        self.ed_stream_url.setVisible(False)

        # Mặc định nạp video mẫu nếu có
        sample_video = os.path.join(os.path.dirname(BASE_DIR), "4407780714161726022.mp4")
        if os.path.isfile(sample_video):
            self.video_path = sample_video
            self.lbl_video.setText(os.path.basename(sample_video))

        s_layout.addWidget(lbl_src_title)
        s_layout.addWidget(self.cbo_source)
        s_layout.addWidget(self.btn_chon_video)
        s_layout.addWidget(self.lbl_video)
        s_layout.addWidget(self.ed_stream_url)
        s_layout.addStretch(1)

        # Màn hình video
        self.view = ImageLabel()

        left_layout.addWidget(source_bar)
        left_layout.addWidget(self.view, 1)

        # --- CỘT PHẢI: DASHBOARD THỐNG KÊ & PHÂN TÍCH (30%) ---
        self.sidebar = QtWidgets.QFrame()
        self.sidebar.setObjectName("sidebar")
        self.sidebar.setFixedWidth(360)
        sb_layout = QtWidgets.QVBoxLayout(self.sidebar)
        sb_layout.setContentsMargins(12, 12, 12, 12)
        sb_layout.setSpacing(10)

        # Card 1: Trạng thái & Vi phạm
        card_status = QtWidgets.QFrame()
        card_status.setObjectName("card")
        c1_l = QtWidgets.QVBoxLayout(card_status)
        c1_l.setContentsMargins(10, 8, 10, 8)
        c1_l.setSpacing(4)
        lbl_c1_title = QtWidgets.QLabel("🚨 TRẠNG THÁI GIÁM SÁT")
        lbl_c1_title.setStyleSheet("font-size:11px; font-weight:800; color:#64748b;")
        self.lbl_info_vi_pham = QtWidgets.QLabel("Chưa bắt đầu")
        self.lbl_info_vi_pham.setStyleSheet("font-size:14px; font-weight:800; color:#2563eb;")
        self.lbl_info_state = QtWidgets.QLabel("Đồng bộ máy chủ: Sẵn sàng")
        self.lbl_info_state.setStyleSheet("font-size:12px; font-weight:600; color:#64748b;")
        c1_l.addWidget(lbl_c1_title)
        c1_l.addWidget(self.lbl_info_vi_pham)
        c1_l.addWidget(self.lbl_info_state)

        # Card 2: Thông tin học sinh
        card_student = QtWidgets.QFrame()
        card_student.setObjectName("card")
        c2_l = QtWidgets.QVBoxLayout(card_student)
        c2_l.setContentsMargins(10, 8, 10, 8)
        c2_l.setSpacing(4)
        lbl_c2_title = QtWidgets.QLabel("👤 NHẬN DIỆN HỌC SINH")
        lbl_c2_title.setStyleSheet("font-size:11px; font-weight:800; color:#64748b;")
        self.lbl_info_face = QtWidgets.QLabel("Khuôn mặt: -")
        self.lbl_info_face.setStyleSheet("font-size:13px; font-weight:700; color:#0f172a;")
        self.lbl_info_time = QtWidgets.QLabel("Thời điểm: -")
        self.lbl_info_time.setStyleSheet("font-size:12px; color:#475569;")
        c2_l.addWidget(lbl_c2_title)
        c2_l.addWidget(self.lbl_info_face)
        c2_l.addWidget(self.lbl_info_time)

        # Card 3: Phân tích AI & Âm thanh
        card_ai = QtWidgets.QFrame()
        card_ai.setObjectName("card")
        c3_l = QtWidgets.QVBoxLayout(card_ai)
        c3_l.setContentsMargins(10, 8, 10, 8)
        c3_l.setSpacing(4)
        lbl_c3_title = QtWidgets.QLabel("🧠 PHÂN TÍCH AI (Google Gemini 2.5)")
        lbl_c3_title.setStyleSheet("font-size:11px; font-weight:800; color:#64748b;")
        self.lbl_info_beh = QtWidgets.QLabel("Hành vi: -")
        self.lbl_info_beh.setStyleSheet("font-size:12.5px; font-weight:600; color:#0f172a;")
        self.lbl_info_focus = QtWidgets.QLabel("Tập trung: -")
        self.lbl_info_focus.setStyleSheet("font-size:12.5px; font-weight:600; color:#0f172a;")
        self.lbl_info_audio = QtWidgets.QLabel("Âm thanh: -")
        self.lbl_info_audio.setStyleSheet("font-size:12.5px; font-weight:600; color:#0f172a;")
        c3_l.addWidget(lbl_c3_title)
        c3_l.addWidget(self.lbl_info_beh)
        c3_l.addWidget(self.lbl_info_focus)
        c3_l.addWidget(self.lbl_info_audio)

        # Card 3.5: Danh sách học sinh cảnh báo / vi phạm (tái dùng QLabel item)
        self.card_alerts = QtWidgets.QFrame()
        self.card_alerts.setObjectName("card")
        c4_l = QtWidgets.QVBoxLayout(self.card_alerts)
        c4_l.setContentsMargins(10, 8, 10, 8)
        c4_l.setSpacing(4)
        lbl_c4_title = QtWidgets.QLabel("⚠️ CẢNH BÁO / VI PHẠM TRONG LỚP")
        lbl_c4_title.setStyleSheet("font-size:11px; font-weight:800; color:#64748b;")
        c4_l.addWidget(lbl_c4_title)
        for _ in range(8):
            row_lbl = QtWidgets.QLabel("")
            row_lbl.setWordWrap(True)
            row_lbl.setVisible(False)
            row_lbl.setStyleSheet("font-size:12px; font-weight:600; color:#0f172a; padding:2px 4px; border-radius:4px;")
            c4_l.addWidget(row_lbl)
            self._alert_rows.append(row_lbl)
        self._lbl_alerts_empty = QtWidgets.QLabel("Không có cảnh báo")
        self._lbl_alerts_empty.setStyleSheet("font-size:12px; color:#64748b;")
        c4_l.addWidget(self._lbl_alerts_empty)

        # Card 4: Panel Học khuôn mặt
        self.panel_hoc = QtWidgets.QFrame()
        self.panel_hoc.setObjectName("card")
        self.panel_hoc.setVisible(False)
        pl = QtWidgets.QVBoxLayout(self.panel_hoc)
        pl.setContentsMargins(10, 8, 10, 8)
        pl.setSpacing(6)

        lbl_hoc_title = QtWidgets.QLabel("🎓 ĐĂNG KÝ MẪU KHUÔN MẶT")
        lbl_hoc_title.setStyleSheet("font-size:11px; font-weight:800; color:#059669;")

        self.ed_ma = QtWidgets.QLineEdit()
        self.ed_ten = QtWidgets.QLineEdit()
        self.ed_lop = QtWidgets.QLineEdit()
        self.ed_ma.setPlaceholderText("Mã HS / GV (VD: HS001)")
        self.ed_ten.setPlaceholderText("Họ và tên")
        self.ed_lop.setPlaceholderText("Lớp / Bộ môn (VD: 10A1)")

        self.cbo_role = QtWidgets.QComboBox()
        self.cbo_role.addItems(["Học sinh", "Giáo viên"])

        self.btn_bat_dau_hoc = QtWidgets.QPushButton("📸 Chụp từ Cam & Lưu")
        self.btn_bat_dau_hoc.setObjectName("btn_primary")
        self.btn_bat_dau_hoc.clicked.connect(self._capture_and_train)

        self.btn_hoc_tu_anh = QtWidgets.QPushButton("📂 Chọn ảnh (.png/.jpg) & Lưu")
        self.btn_hoc_tu_anh.setObjectName("btn_secondary")
        self.btn_hoc_tu_anh.clicked.connect(self._enroll_from_files_ui)

        self.lbl_hoc_progress = QtWidgets.QLabel("")
        self.lbl_hoc_progress.setWordWrap(True)
        self.lbl_hoc_progress.setStyleSheet("font-size:11.5px; color:#475569;")

        pl.addWidget(lbl_hoc_title)
        pl.addWidget(self.ed_ma)
        pl.addWidget(self.ed_ten)
        pl.addWidget(self.ed_lop)
        pl.addWidget(self.cbo_role)
        pl.addWidget(self.btn_bat_dau_hoc)
        pl.addWidget(self.btn_hoc_tu_anh)
        pl.addWidget(self.lbl_hoc_progress)

        sb_layout.addWidget(card_status)
        sb_layout.addWidget(card_student)
        sb_layout.addWidget(card_ai)
        sb_layout.addWidget(self.card_alerts)
        sb_layout.addWidget(self.panel_hoc)
        sb_layout.addStretch(1)

        body_split.addWidget(left_col, 1)
        body_split.addWidget(self.sidebar)

        root.addWidget(header)
        root.addLayout(body_split, 1)

    def _on_source_changed(self, idx):
        txt = self.cbo_source.currentText()
        if "Video" in txt:
            self.btn_chon_video.setVisible(True)
            self.lbl_video.setVisible(True)
            self.ed_stream_url.setVisible(False)
        elif "RTSP" in txt or "IP" in txt:
            self.btn_chon_video.setVisible(False)
            self.lbl_video.setVisible(False)
            self.ed_stream_url.setVisible(True)
        else:
            self.btn_chon_video.setVisible(False)
            self.lbl_video.setVisible(False)
            self.ed_stream_url.setVisible(False)

    def _apply_style(self):
        self.setStyleSheet("""
            QMainWindow { background: #f8fafc; }
            QFrame#header, QFrame#source_bar, QFrame#sidebar, QFrame#card {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 10px;
            }
            QLabel { color: #0f172a; }
            QLineEdit {
                background: #ffffff;
                color: #0f172a;
                border: 1px solid #cbd5e1;
                padding: 6px 10px;
                border-radius: 8px;
                font-size: 13px;
            }
            QLineEdit:focus {
                border-color: #2563eb;
            }
            QPushButton#btn_run_ai {
                background: #2563eb;
                color: #ffffff;
                font-size: 12px;
                font-weight: 700;
                border: none;
                border-radius: 8px;
                padding: 6px 11px;
            }
            QPushButton#btn_run_ai:hover { background: #1d4ed8; }
            QPushButton#btn_run_ai:disabled { background: #cbd5e1; color: #94a3b8; }

            QPushButton#btn_run_face {
                background: #f1f5f9;
                color: #1e293b;
                font-size: 12px;
                font-weight: 700;
                border: 1px solid #cbd5e1;
                border-radius: 8px;
                padding: 6px 10px;
            }
            QPushButton#btn_run_face:hover { background: #e2e8f0; }
            QPushButton#btn_run_face:disabled { background: #f8fafc; color: #94a3b8; }

            QPushButton#btn_stop {
                background: #ef4444;
                color: #ffffff;
                font-size: 12px;
                font-weight: 700;
                border: none;
                border-radius: 8px;
                padding: 6px 11px;
            }
            QPushButton#btn_stop:hover { background: #dc2626; }
            QPushButton#btn_stop:disabled { background: #cbd5e1; color: #94a3b8; }

            QPushButton#btn_toggle {
                background: #f1f5f9;
                color: #475569;
                font-size: 12px;
                font-weight: 600;
                border: 1px solid #cbd5e1;
                border-radius: 8px;
                padding: 6px 10px;
            }
            QPushButton#btn_toggle:hover { background: #e2e8f0; }

            QPushButton#btn_secondary {
                background: #ffffff;
                color: #2563eb;
                font-size: 12.5px;
                font-weight: 700;
                border: 1px solid #bfdbfe;
                border-radius: 8px;
                padding: 5px 12px;
            }
            QPushButton#btn_secondary:hover { background: #eff6ff; }

            QPushButton#btn_primary {
                background: #059669;
                color: #ffffff;
                font-size: 12.5px;
                font-weight: 700;
                border: none;
                border-radius: 8px;
                padding: 7px 12px;
            }
            QPushButton#btn_primary:hover { background: #047857; }

            QComboBox {
                background-color: #ffffff;
                color: #0f172a;
                border: 1px solid #cbd5e1;
                padding: 5px 10px;
                border-radius: 8px;
                min-width: 170px;
                font-weight: 600;
                font-size: 13px;
            }
            QComboBox:hover { border-color: #2563eb; }
            QComboBox QAbstractItemView {
                background-color: #ffffff;
                color: #0f172a;
                selection-background-color: #2563eb;
                selection-color: #ffffff;
                border: 1px solid #cbd5e1;
                border-radius: 6px;
                padding: 4px;
            }
        """)

    def _chon_video(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Chon video", "", "Video (*.mp4 *.avi *.mkv *.mov);;All files (*.*)"
        )
        if path:
            self.video_path = path
            self.lbl_video.setText(os.path.basename(path))
            for i in range(self.cbo_source.count()):
                if "Video" in self.cbo_source.itemText(i):
                    self.cbo_source.setCurrentIndex(i)
                    break
            dbg("CHON_VIDEO", path)

    def _toggle_gemini(self):
        CONFIG["GEMINI_ENABLED"] = not CONFIG["GEMINI_ENABLED"]
        self.btn_gemini_toggle.setText("🤖 Gemini: BẬT" if CONFIG["GEMINI_ENABLED"] else "🤖 Gemini: TẮT")
        dbg("GEMINI_ENABLED", CONFIG["GEMINI_ENABLED"])

    def _toggle_hoc_panel(self):
        self.hoc_panel_visible = not self.hoc_panel_visible
        self.panel_hoc.setVisible(self.hoc_panel_visible)

    def _toggle_audio(self):
        self.audio_running = not self.audio_running
        if self.th_audio is not None:
            try:
                self.th_audio.set_enable(self.audio_running)
            except Exception:
                pass
        self.btn_audio_toggle.setText("🎙️ Micro: BẬT" if self.audio_running else "🎙️ Micro: TẮT")
        dbg("AUDIO_STATE", "ON" if self.audio_running else "OFF")

    def _start_audio_thread(self):
        self.q_audio = queue.Queue(maxsize=2)
        self.th_audio = NguonAmThanh(self.q_audio, self.stop_evt, AUDIO_RECORD_SEC, AUDIO_SR)
        self.th_audio.set_enable(False)
        self.th_audio.start()

    def _start_face_only(self):
        self._start_monitor(enable_behavior=False)

    def _start_with_ai(self):
        self._start_monitor(enable_behavior=True)

    def _start_monitor(self, enable_behavior=False):
        if cv2 is None:
            QtWidgets.QMessageBox.warning(self, "Lỗi", "Thiếu thư viện opencv-python")
            return

        txt = self.cbo_source.currentText()
        src_type = "camera"
        cam_id = 0
        v_path = ""

        if "Video" in txt:
            src_type = "video"
            if not self.video_path or not os.path.isfile(self.video_path):
                QtWidgets.QMessageBox.information(self, "Thông báo", "Vui lòng chọn file video trước khi chạy.")
                return
            v_path = self.video_path
        elif "RTSP" in txt or "IP" in txt:
            src_type = "stream"
            v_path = self.ed_stream_url.text().strip()
            if not v_path:
                QtWidgets.QMessageBox.information(self, "Thông báo", "Vui lòng nhập link luồng RTSP / HTTP camera.")
                return
        elif "Webcam 1" in txt:
            src_type = "camera"
            cam_id = 1
        else:
            src_type = "camera"
            cam_id = 0

        self.stop_evt.clear()

        self.frame_slot.clear()
        self.error_slot.clear()
        self.infer_slot.clear()
        self.face_req_slot.clear()
        self.face_stat_slot.clear()
        self.gemini_slot.clear()
        self._last_frame_seq = 0
        self._last_infer_seq = 0
        self._last_err_seq = 0

        self.th_src = CaptureThread(
            self.frame_slot, self.error_slot, self.stop_evt,
            source_type=src_type,
            cam_id=cam_id,
            video_path=v_path,
            fps=30
        )
        self.th_face = FaceThread(
            self.face_req_slot, self.face_stat_slot,
            self.stop_evt, self.face_engine, self.tracker
        )
        self.th_ai = InferThread(
            frame_slot=self.frame_slot,
            infer_slot=self.infer_slot,
            face_req_slot=self.face_req_slot,
            face_stat_slot=self.face_stat_slot,
            gemini_slot=self.gemini_slot,
            audio_q=self.q_audio,
            stop_evt=self.stop_evt,
            tracker=self.tracker,
            pose_sm=self.pose_sm,
            face_engine=self.face_engine,
            beh_engine=self.beh_engine,
            audio_engine=self.audio_engine,
            web_up=self.web_up,
            executor=self.executor,
            device_id=self.device_id,
            enable_behavior=enable_behavior
        )
        self.th_src.start()
        self.th_face.start()
        self.th_ai.start()

        self.btn_run_face.setEnabled(False)
        self.btn_run_ai.setEnabled(False)
        self.btn_stop.setEnabled(True)

        self.lbl_info_vi_pham.setText("Đang theo dõi...")
        self.lbl_info_vi_pham.setStyleSheet("font-size:14px; font-weight:800; color:#2563eb;")
        dbg("BAT_GIAM_SAT", txt, "MODE", "AI" if enable_behavior else "FACE_ONLY")

    def _stop_monitor(self):
        try:
            self.stop_evt.set()
        except Exception:
            pass

        for th in (self.th_src, self.th_ai, self.th_face):
            if th is not None and th.is_alive():
                try:
                    th.join(timeout=1.0)
                except Exception:
                    pass

        self.th_src = None
        self.th_ai = None
        self.th_face = None

        self.btn_run_face.setEnabled(True)
        self.btn_run_ai.setEnabled(True)
        self.btn_stop.setEnabled(False)

        dbg("DUNG_GIAM_SAT")

    _sig_enroll_progress = QtCore.pyqtSignal(int, int, str)
    _sig_enroll_done = QtCore.pyqtSignal(int, list)

    def _selected_role(self) -> str:
        return "teacher" if "Giáo viên" in self.cbo_role.currentText() else "student"

    def _capture_and_train(self):
        ma = self.ed_ma.text().strip()
        ten = self.ed_ten.text().strip()
        lop = self.ed_lop.text().strip()
        role = self._selected_role()

        if ma == "" or ten == "" or lop == "":
            QtWidgets.QMessageBox.information(self, "Thông báo", "Vui lòng nhập Mã HS/GV, Họ tên, Lớp.")
            return

        frame = self.frame_last
        if frame is None:
            QtWidgets.QMessageBox.warning(self, "Lỗi", "Chưa có khung hình để học.")
            return

        if face_recognition is None or cv2 is None:
            QtWidgets.QMessageBox.warning(self, "Lỗi", "Thiếu thư viện face_recognition hoặc opencv-python.")
            return

        try:
            ok, msg = self.face_engine.enroll_from_frame(ma, ten, lop, frame, role=role)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Lỗi", str(e))
            return

        dbg("HOC_KHUON_MAT", ma, ten, lop, role, "OK" if ok else "FAIL", msg)

        if ok:
            self.tracker.clear_identities()
            QtWidgets.QMessageBox.information(self, "Thành công", msg)
        else:
            QtWidgets.QMessageBox.warning(self, "Không thành công", msg)

    def _enroll_from_files_ui(self):
        ma = self.ed_ma.text().strip()
        ten = self.ed_ten.text().strip()
        lop = self.ed_lop.text().strip()
        role = self._selected_role()

        if ma == "" or ten == "" or lop == "":
            QtWidgets.QMessageBox.information(self, "Thông báo", "Vui lòng nhập Mã HS/GV, Họ tên, Lớp trước khi chọn ảnh.")
            return

        if face_recognition is None or cv2 is None:
            QtWidgets.QMessageBox.warning(self, "Lỗi", "Thiếu thư viện face_recognition hoặc opencv-python.")
            return

        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Chọn ảnh khuôn mặt", "", "Ảnh (*.png *.jpg *.jpeg *.bmp *.webp)"
        )
        if not paths:
            return

        self.btn_hoc_tu_anh.setEnabled(False)
        self.btn_bat_dau_hoc.setEnabled(False)
        self.lbl_hoc_progress.setText(f"Đang xử lý 0/{len(paths)} ảnh…")

        def _worker():
            ok_cnt, warns = self.face_engine.enroll_from_files(
                ma, ten, lop, paths, role=role,
                progress_cb=lambda cur, tot, fn: self._sig_enroll_progress.emit(cur, tot, fn)
            )
            self._sig_enroll_done.emit(ok_cnt, warns)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_enroll_progress(self, cur: int, tot: int, fn: str):
        self.lbl_hoc_progress.setText(f"Đang xử lý {cur}/{tot}: {fn}")

    def _on_enroll_done(self, ok_cnt: int, warns: list):
        self.btn_hoc_tu_anh.setEnabled(True)
        self.btn_bat_dau_hoc.setEnabled(True)
        if ok_cnt > 0:
            self.tracker.clear_identities()
        self.lbl_hoc_progress.setText(f"Hoàn tất: đã lưu {ok_cnt} mẫu.")
        msg = f"Đã lưu {ok_cnt} mẫu khuôn mặt vào hệ thống."
        if warns:
            msg += "\n\nCảnh báo:\n- " + "\n- ".join(warns[:8])
        if ok_cnt > 0:
            QtWidgets.QMessageBox.information(self, "Kết quả học ảnh", msg)
        else:
            QtWidgets.QMessageBox.warning(self, "Không lưu được mẫu", msg)

    def _update_key_status(self):
        self.lbl_key_status.setText("🟢 AI: Gemini 2.5 Sẵn sàng | Camera: OK | Server: Kết nối")
        self.lbl_key_status.setStyleSheet("font-size:11.5px; font-weight:700; color:#16a34a; background:#f0fdf4; border:1px solid #bbf7d0; border-radius:6px; padding:4px 10px;")

    def _update_sidebar_throttled(self, tracks: List[TrackState], status_txt: str, status_color: str,
                                  sync_txt: str, sync_color: str, face_txt: str, time_txt: str,
                                  beh_txt: str, focus_txt: str, audio_txt: str):
        now = time.monotonic()
        min_interval = 1.0 / max(1, CONFIG["SIDEBAR_UPDATE_HZ"])
        if now - self._last_sidebar_ts < min_interval:
            return

        alerts = []
        for tr in tracks:
            if tr.status in ("WARNING", "ALERT") and tr.role != "teacher":
                act = tr.action_text or ("Cảnh báo" if tr.status == "WARNING" else "Vi phạm")
                alerts.append((tr.status, f"[{tr.status}] {tr.display_name()} — {act}"))

        sig_str = f"{status_txt}|{sync_txt}|{face_txt}|{time_txt}|{beh_txt}|{focus_txt}|{audio_txt}|{alerts}"
        h_val = hashlib.md5(sig_str.encode("utf-8")).hexdigest()
        if h_val == self._last_sidebar_hash:
            return

        self._last_sidebar_ts = now
        self._last_sidebar_hash = h_val

        self.sidebar.setUpdatesEnabled(False)
        try:
            self.lbl_info_vi_pham.setText(status_txt)
            self.lbl_info_vi_pham.setStyleSheet(f"font-size:13.5px; font-weight:800; color:{status_color};")
            self.lbl_info_state.setText(sync_txt)
            self.lbl_info_state.setStyleSheet(f"font-size:12px; font-weight:700; color:{sync_color};")
            self.lbl_info_face.setText(face_txt)
            self.lbl_info_time.setText(time_txt)
            self.lbl_info_beh.setText(beh_txt)
            self.lbl_info_focus.setText(focus_txt)
            self.lbl_info_audio.setText(audio_txt)

            if alerts:
                self._lbl_alerts_empty.setVisible(False)
                for idx, row_lbl in enumerate(self._alert_rows):
                    if idx < len(alerts):
                        st, msg = alerts[idx]
                        bg = "#fef2f2" if st == "ALERT" else "#fffbeb"
                        fg = "#dc2626" if st == "ALERT" else "#d97706"
                        row_lbl.setText(msg)
                        row_lbl.setStyleSheet(f"font-size:12px; font-weight:700; color:{fg}; background:{bg}; padding:3px 6px; border-radius:4px;")
                        row_lbl.setVisible(True)
                    else:
                        row_lbl.setVisible(False)
            else:
                for row_lbl in self._alert_rows:
                    row_lbl.setVisible(False)
                self._lbl_alerts_empty.setVisible(True)
        finally:
            self.sidebar.setUpdatesEnabled(True)

    def _on_timer(self):
        now = time.monotonic()
        dt = now - self._last_ui_ts
        self._last_ui_ts = now
        if dt > 0.001:
            inst_fps = 1.0 / dt
            self._ui_fps = inst_fps if self._ui_fps == 0.0 else (0.85 * self._ui_fps + 0.15 * inst_fps)

        # Kiểm tra lỗi từ CaptureThread
        err_seq, err_msg = self.error_slot.get_if_new(self._last_err_seq)
        if err_msg:
            self._last_err_seq = err_seq
            self._stop_monitor()
            self._update_sidebar_throttled(
                [], f"❌ {err_msg}", "#ef4444", "Đồng bộ: Lỗi nguồn", "#ef4444",
                "Khuôn mặt: -", "Thời điểm: -", "Hành vi: -", "Tập trung: -", "Âm thanh: -"
            )
            QtWidgets.QMessageBox.warning(self, "Lỗi Nguồn Camera", str(err_msg))
            return

        # Trạng thái nạp model YOLO
        if self.tracker.loading:
            self.view.set_status_banner("Đang tải model…")
        elif self.tracker.load_error:
            self.view.set_status_banner(self.tracker.load_error)
        elif self.tracker.ready:
            self.view.set_status_banner("")

        # Lấy frame mới nhất
        f_seq, f_pack = self.frame_slot.get_if_new(self._last_frame_seq)
        frame = None
        if f_pack is not None:
            self._last_frame_seq = f_seq
            frame = f_pack[0]
            self.frame_last = frame

        # Lấy kết quả AI mới nhất (nếu có)
        i_seq, i_pack = self.infer_slot.get_if_new(self._last_infer_seq)
        tracks = None
        hud_stats = None
        debug_info = {
            "ui_fps": self._ui_fps,
            "infer_fps": get_profile()["INFER_FPS"],
            "infer_ms": 0.0,
            "face_ms": 0.0,
            "pending": self.executor.pending_count(),
            "device": "cpu",
        }
        if isinstance(i_pack, dict):
            self._last_infer_seq = i_seq
            tracks = i_pack.get("tracks")
            hud_stats = i_pack.get("hud_stats")
            debug_info.update(i_pack.get("debug_info", {}))
            debug_info["ui_fps"] = self._ui_fps
            debug_info["pending"] = self.executor.pending_count()

            self._update_sidebar_throttled(
                tracks or [],
                i_pack.get("status_txt", "✅ Bình thường (Đang giám sát)"),
                i_pack.get("status_color", "#10b981"),
                i_pack.get("sync_txt", "Đồng bộ máy chủ: Sẵn sàng"),
                i_pack.get("sync_color", "#64748b"),
                i_pack.get("face_txt", "Khuôn mặt: -"),
                i_pack.get("time_txt", f"Thời điểm: {phan_loai_thoi_diem()}"),
                i_pack.get("beh_txt", "Hành vi: Bình thường"),
                i_pack.get("focus_txt", "Tập trung: -"),
                i_pack.get("audio_txt", "Âm thanh: Bình thường"),
            )

        if frame is not None or tracks is not None:
            self.view.update_frame(frame, tracks=tracks, hud_stats=hud_stats, debug_info=debug_info)

        # Ghi log tóm tắt mỗi 10 giây
        if now - self._last_dbg_log_ts >= 10.0:
            self._last_dbg_log_ts = now
            dbg(
                "PERF_SUMMARY",
                f"ui_fps={self._ui_fps:.1f}",
                f"infer_fps={debug_info.get('infer_fps')}",
                f"infer_ms={debug_info.get('infer_ms', 0.0):.1f}",
                f"face_ms={debug_info.get('face_ms', 0.0):.1f}",
                f"pending={debug_info.get('pending', 0)}"
            )

    def closeEvent(self, event):
        try:
            self.stop_evt.set()
        except Exception:
            pass
        try:
            self.timer.stop()
        except Exception:
            pass
        try:
            self.executor.shutdown(wait=False)
        except Exception:
            pass
        for th in (self.th_src, self.th_ai, self.th_face, self.th_audio):
            if th is not None and th.is_alive():
                try:
                    th.join(timeout=1.0)
                except Exception:
                    pass
        event.accept()


def main():
    dam_bao_thu_muc()

    dbg("Khoi dong", APP_NAME)
    dbg("API_URL", API_URL)
    dbg("FILE_KEY", FILE_KEY)
    dbg("NGUONG_BAO", NGUONG_CONF_BAO_NGAY)

    app = QtWidgets.QApplication(sys.argv)
    font = QtGui.QFont("Arial", 10)
    app.setFont(font)

    w = MainUI()
    w.show()
    w.raise_()
    w.activateWindow()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
