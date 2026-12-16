#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HEIC 资料图自动处理工具
========================

一张/一批手机拍的资料图片（HEIC/HEIF/JPG/PNG），自动完成：

  1. 解码 HEIC（需要 pillow-heif）
  2. 按 EXIF 纠正方向（手机横拍/竖拍都自动摆正）
  3. 透视校正：找出纸张四个角，拉正成矩形（斜着拍也能拍正）
  4. 自动旋转：按版式判断文字是横排还是竖排，必要时转 90°
  5. 自动翻转：按文本左对齐规律判断是否左右镜像
  6. 自动切边：切掉多余的白边/黑边/桌面背景
  7. 自动居中：可放进统一画布（A4 / 正方形）居中，四周留白
  8. 输出 JPG，并压缩到指定体积以内（默认 ≤ 1MB）

用法：
    双击「一键运行.bat」，或命令行：
        python heic_doc_auto.py                # 进入交互模式，按提示填路径
        python heic_doc_auto.py 输入目录        # 处理整个目录
        python heic_doc_auto.py 输入目录 -o 输出目录 --max-size 1.0
        python heic_doc_auto.py 输入目录 --canvas a4 --margin 0.03

参数说明见 README.md，或 python heic_doc_auto.py -h
"""

from __future__ import annotations

import argparse
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_OK = True
except Exception:  # pragma: no cover
    HEIF_OK = False

try:
    import cv2
    CV2_OK = True
except Exception:  # pragma: no cover
    CV2_OK = False


HEIC_EXT = {".heic", ".heif", ".hif"}
IMG_EXT = HEIC_EXT | {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


# ---------------------------------------------------------------- 基础工具


def log(msg: str) -> None:
    print(msg, flush=True)


def pil_to_cv(img: Image.Image) -> np.ndarray:
    """PIL(RGB) -> OpenCV(BGR)"""
    return cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def cv_to_pil(arr: np.ndarray) -> Image.Image:
    """OpenCV(BGR) -> PIL(RGB)"""
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def load_image(path: Path) -> Image.Image:
    """读取图片：HEIC 解码 + 按 EXIF 摆正 + 转 RGB"""
    img = Image.open(path)
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


# ---------------------------------------------------------------- 透视校正


def order_points(pts: np.ndarray) -> np.ndarray:
    """把四个角点排成：左上、右上、右下、左下"""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    out = np.zeros((4, 2), dtype=np.float32)
    out[0] = pts[np.argmin(s)]   # 左上
    out[2] = pts[np.argmax(s)]   # 右下
    out[1] = pts[np.argmin(d)]   # 右上
    out[3] = pts[np.argmax(d)]   # 左下
    return out


def _valid_quad(q: np.ndarray, w: int, h: int) -> bool:
    """四点是否构成一个合理的纸张四边形：凸、不过分狭长、四角接近 90°"""
    area = cv2.contourArea(q.astype(np.int32))
    if area < 0.2 * w * h:          # 太小，多半不是纸张
        return False
    if area > 1.02 * w * h:
        return False
    if not cv2.isContourConvex(q.astype(np.int32)):
        return False
    # 四边长度不能悬殊过大
    q = order_points(q)
    sides = [
        np.linalg.norm(q[1] - q[0]),
        np.linalg.norm(q[2] - q[1]),
        np.linalg.norm(q[3] - q[2]),
        np.linalg.norm(q[0] - q[3]),
    ]
    if min(sides) < 0.12 * max(w, h):
        return False
    # 角点角度接近直角（透视允许放宽）
    for i in range(4):
        a = q[(i - 1) % 4] - q[i]
        b = q[(i + 1) % 4] - q[i]
        cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
        ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        if not (55 < ang < 125):
            return False
    return True


def _touches_whole_frame(q: np.ndarray, w: int, h: int, ratio: float = 0.985) -> bool:
    """四边形几乎等于整幅图 → 说明抓到的是图像外框，不是纸张"""
    q = order_points(q)
    bw = q[:, 0].max() - q[:, 0].min()
    bh = q[:, 1].max() - q[:, 1].min()
    return bw > ratio * w and bh > ratio * h


def _quad_from_mask(mask: np.ndarray, min_area_ratio: float = 0.10) -> Optional[np.ndarray]:
    """从二值 mask 里取出最大的近似四边形"""
    k = np.ones((11, 11), np.uint8)
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    mh, mw = m.shape[:2]
    if cv2.contourArea(c) < min_area_ratio * mw * mh:
        return None
    peri = cv2.arcLength(c, True)
    for eps in (0.02, 0.03, 0.05):
        approx = cv2.approxPolyDP(c, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
    # 退一步：最小外接旋转矩形
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
    if min(rw, rh) < 20:
        return None
    return cv2.boxPoints(((cx, cy), (rw, rh), ang)).astype(np.float32)


def detect_document_quad(bgr: np.ndarray, scale_to: float = 1000.0) -> Optional[np.ndarray]:
    """
    检测纸张四角，返回原图坐标系下的 4 个点；识别不到返回 None。
    多路候选：背景色差 → 亮度分割 → Canny 边缘，取最可信的一个。
    """
    h, w = bgr.shape[:2]
    f = scale_to / max(h, w) if max(h, w) > scale_to else 1.0
    small = cv2.resize(bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else bgr
    sh, sw = small.shape[:2]

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray_s = cv2.GaussianBlur(gray, (9, 9), 0)

    candidates: list[np.ndarray] = []

    # 主路径：与四周背景色差异
    border = np.concatenate(
        [small[0, :, :], small[-1, :, :], small[:, 0, :], small[:, -1, :]], axis=0
    )
    bg = np.median(border, axis=0)
    diff = np.abs(small.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    for tol in (25, 18, 35):
        q = _quad_from_mask(((diff > tol) * 255).astype(np.uint8))
        if q is not None:
            candidates.append(q)
            break

    # 备选：纸张比背景亮
    thr = int(np.median(gray_s) * 1.15)
    if 10 < thr < 245:
        q = _quad_from_mask(((gray_s > thr) * 255).astype(np.uint8))
        if q is not None:
            candidates.append(q)

    # 备选：Canny 边缘
    for lo, hi in ((50, 150), (30, 90)):
        e = cv2.Canny(gray_s, lo, hi)
        e = cv2.dilate(e, np.ones((5, 5), np.uint8), 1)
        e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        q = _quad_from_mask(e, min_area_ratio=0.15)
        if q is not None:
            candidates.append(q)
        if candidates:
            break

    good = [
        q for q in candidates
        if _valid_quad(q, sw, sh) and not _touches_whole_frame(q, sw, sh)
    ]
    if not good:
        return None

    best = max(good, key=lambda q: cv2.contourArea(q.astype(np.int32)))
    return best / f


def warp_document(bgr: np.ndarray, quad: np.ndarray, shrink: float = 0.006) -> np.ndarray:
    """
    按四角做透视变换，把纸张拉成正面矩形。
    shrink: 四角向中心收缩的比例，避开纸张外侧的桌面像素
    """
    r = order_points(quad)
    center = r.mean(axis=0, keepdims=True)
    r = (r + (center - r) * shrink).astype(np.float32)
    tl, tr, br, bl = r
    wA = np.linalg.norm(br - bl)
    wB = np.linalg.norm(tr - tl)
    hA = np.linalg.norm(tr - br)
    hB = np.linalg.norm(tl - bl)
    max_w = max(int(round(wA)), int(round(wB)))
    max_h = max(int(round(hA)), int(round(hB)))
    if max_w < 50 or max_h < 50:
        return bgr
    dst = np.array(
        [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
        dtype=np.float32,
    )
    m = cv2.getPerspectiveTransform(r, dst)
    return cv2.warpPerspective(bgr, m, (max_w, max_h), flags=cv2.INTER_CUBIC)


def deskew_small_angle(bgr: np.ndarray, max_angle: float = 12.0) -> np.ndarray:
    """小幅倾斜（±12°以内）用最小外接矩形拉正，避免残留几度歪斜"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    coords = cv2.findNonZero(bw)
    if coords is None:
        return bgr
    (cx, cy), (w, h), ang = cv2.minAreaRect(coords)
    if w < 10 or h < 10:
        return bgr
    # minAreaRect 角度归一化到 ±45°
    if ang > 45:
        ang -= 90
    if abs(ang) > max_angle or abs(ang) < 0.3:
        return bgr
    m = cv2.getRotationMatrix2D((bgr.shape[1] / 2, bgr.shape[0] / 2), ang, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw = int(bgr.shape[0] * sin + bgr.shape[1] * cos)
    nh = int(bgr.shape[0] * cos + bgr.shape[1] * sin)
    m[0, 2] += nw / 2 - bgr.shape[1] / 2
    m[1, 2] += nh / 2 - bgr.shape[0] / 2
    return cv2.warpAffine(
        bgr, m, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


# ---------------------------------------------------------------- 方向判断


def _tesseract() -> Optional[str]:
    return shutil.which("tesseract")


def _as_temp_png(bgr: np.ndarray, long_side: float = 1600.0) -> Path:
    h, w = bgr.shape[:2]
    scale = long_side / max(h, w)
    img = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else bgr
    tmp = Path(tempfile.gettempdir()) / "heic_doc_osd_tmp.png"
    cv2.imwrite(str(tmp), img)
    return tmp


def ocr_osd_rotate(bgr: np.ndarray) -> Optional[int]:
    """
    用 tesseract 的 OSD 判断"要转多少度才是正的文字方向"。
    返回 0/90/180/270；没有 tesseract、图中文字太少、置信度不足时返回 None。
    """
    exe = _tesseract()
    if not exe or min(bgr.shape[:2]) < 120:
        return None
    tmp = _as_temp_png(bgr)
    try:
        out = subprocess.run(
            [exe, str(tmp), "-", "--psm", "0"],
            capture_output=True, timeout=90,
        )
        text = (out.stdout or b"").decode("utf-8", "ignore")
        m = re.search(r"Rotate:\s*(\d+)", text)
        if not m:
            return None
        deg = int(m.group(1)) % 360
        mc = re.search(r"Orientation confidence:\s*([\d.]+)", text)
        if mc and float(mc.group(1)) < 1.0:
            return None          # 置信度太低，宁可不动
        return deg if deg in (0, 90, 180, 270) else None
    except Exception:
        return None
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def ocr_confidence(bgr: np.ndarray) -> float:
    """OCR 平均置信度，用来判断图是否被镜像（镜像后字符识别率骤降）"""
    exe = _tesseract()
    if not exe or min(bgr.shape[:2]) < 120:
        return 0.0
    tmp = _as_temp_png(bgr)
    try:
        out = subprocess.run(
            [exe, str(tmp), "-", "--psm", "6", "tsv"],
            capture_output=True, timeout=120,
        )
        rows = (out.stdout or b"").decode("utf-8", "ignore").splitlines()
        confs = []
        for line in rows[1:]:
            cols = line.split("\t")
            if len(cols) >= 11:
                try:
                    c = float(cols[10])
                except ValueError:
                    continue
                if c > 0:
                    confs.append(c)
        if len(confs) < 8:       # 有效词太少，不可信
            return 0.0
        return float(np.mean(confs))
    except Exception:
        return 0.0
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def _line_structure_score(bgr: np.ndarray) -> float:
    """
    横排文字的灰度行投影会呈现"有字行/空白行"的强起伏，
    竖排文字在原方向上看行投影起伏很弱。用变异系数衡量。
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=600 / max(gray.shape), fy=600 / max(gray.shape),
                      interpolation=cv2.INTER_AREA) if max(gray.shape) > 600 else gray
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    proj = bw.sum(axis=1).astype(np.float32)
    if proj.mean() <= 1e-6:
        return 0.0
    return float(proj.std() / (proj.mean() + 1e-6))


def _text_row_heights(bgr: np.ndarray) -> list[tuple[int, int]]:
    """返回每个文本行的 (起始y, 行高)，用于判断版面上下方向"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    scale = 800.0 / max(gray.shape)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    proj = (bw > 0).mean(axis=1)
    thr = 0.004
    rows: list[tuple[int, int]] = []
    start = None
    for y, v in enumerate(proj):
        if v > thr and start is None:
            start = y
        elif v <= thr and start is not None:
            if y - start >= 3:
                rows.append((start, y - start))
            start = None
    if start is not None and len(proj) - start >= 3:
        rows.append((start, len(proj) - start))
    return rows


def _looks_upside_down(bgr: np.ndarray, ratio: float = 1.3) -> bool:
    """
    文档通常"标题在上、字号最大"。若末行明显比首行高，说明整页倒立了。
    """
    rows = _text_row_heights(bgr)
    if len(rows) < 3:
        return False
    first_h = rows[0][1]
    last_h = rows[-1][1]
    return last_h > first_h * ratio


def auto_rotate_text(bgr: np.ndarray, force: int = -1) -> tuple[np.ndarray, str]:
    """
    把文字转到正常的横排视角。
    force: -1 自动；0/90/180/270 强制
    返回 (图, 说明)
    """
    if force in (0, 90, 180, 270):
        return _rotate(bgr, force), (f"旋转{force}°" if force else "不旋转")

    # 主路径：tesseract OSD（对真实文字非常可靠）
    deg = ocr_osd_rotate(bgr)
    if deg is not None:
        if deg == 0:
            return bgr, "不旋转"
        return _rotate(bgr, deg), f"旋转{deg}°(OCR)"

    # 退回启发式：只判断横排/竖排，不判断 180°
    base = _line_structure_score(bgr)
    best_deg, best_score = 0, base
    for d in (90, 270):
        s = _line_structure_score(_rotate(bgr, d))
        if s > best_score:
            best_deg, best_score = d, s
    if best_deg != 0 and best_score > base * 1.18:
        out = _rotate(bgr, best_deg)
        # 90 与 270 靠行投影分不出来，用"标题在上"再校正一次
        if _looks_upside_down(out):
            return _rotate(out, 180), f"旋转{best_deg}°+180°(版式)"
        return out, f"旋转{best_deg}°(版式)"

    # 没转方向时也兜底检查整页是否倒立
    if _looks_upside_down(bgr, ratio=1.4):
        return _rotate(bgr, 180), "旋转180°(版式)"
    return bgr, "不旋转"


def _rotate(bgr: np.ndarray, deg: int) -> np.ndarray:
    if deg == 0:
        return bgr
    if deg == 90:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return bgr


def _left_align_score(bgr: np.ndarray) -> float:
    """
    文档多为左对齐：每行文字的起始 x 位置集中 → 变异系数小。
    镜像后变成右对齐，起始位置会散乱。返回越小越像正常（非镜像）。
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=500 / max(gray.shape), fy=500 / max(gray.shape),
                      interpolation=cv2.INTER_AREA) if max(gray.shape) > 500 else gray
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    h, w = bw.shape
    starts = []
    for y in range(h):
        xs = np.where(bw[y] > 0)[0]
        if len(xs) > 0:
            starts.append(xs[0])
    if len(starts) < 20:
        return 1.0
    starts = np.asarray(starts, dtype=np.float32)
    return float(starts.std() / (w + 1e-6))


def auto_flip(bgr: np.ndarray, force: str = "auto") -> tuple[np.ndarray, str]:
    """
    自动/手动镜像。返回 (图, 说明)
    说明：EXIF 里的镜像标记已由 exif_transpose 处理；这里只兜底"图像本身被镜像"的情况。
    """
    if force in ("h", "horizontal"):
        return cv2.flip(bgr, 1), "左右镜像"
    if force in ("v", "vertical"):
        return cv2.flip(bgr, 0), "上下翻转"
    if force in ("none", "0"):
        return bgr, "不翻转"

    origin = _left_align_score(bgr)
    mirrored = _left_align_score(cv2.flip(bgr, 1))

    # 只有"镜像后行首明显更整齐"才进入确认流程
    if mirrored >= origin * 0.85:
        return bgr, "不翻转"

    # 用 OCR 置信度做二次确认，避免把正常图翻错
    c0 = ocr_confidence(bgr)
    if c0 <= 0:
        return bgr, "不翻转"          # 识别不出文字，不做判断
    c1 = ocr_confidence(cv2.flip(bgr, 1))
    if c1 > 25 and c1 > c0 * 1.4:
        return cv2.flip(bgr, 1), "左右镜像"
    return bgr, "不翻转"


# ---------------------------------------------------------------- 切边与居中


def _background_color(bgr: np.ndarray) -> np.ndarray:
    border = np.concatenate(
        [bgr[0, :, :], bgr[-1, :, :], bgr[:, 0, :], bgr[:, -1, :]], axis=0
    )
    return np.median(border, axis=0)


def remove_edge_bands(bgr: np.ndarray, gap: int = 35, max_ratio: float = 0.08) -> np.ndarray:
    """
    切掉紧贴四边的异色窄带：透视变换后残余的桌面、黑边、扫描阴影。
    只切"从最外沿连续异色"的部分，正文边框线不会被误伤。
    """
    h, w = bgr.shape[:2]
    ref = np.median(bgr[h // 4: 3 * h // 4, w // 4: 3 * w // 4].reshape(-1, 3), axis=0)

    def depth(strip: np.ndarray) -> int:
        d = np.abs(strip.astype(np.int16) - ref.astype(np.int16)).max(axis=tuple(range(1, strip.ndim)))
        n = 0
        for v in d:
            if v > gap:
                n += 1
            else:
                break
        return n

    lim_v = int(h * max_ratio)
    lim_h = int(w * max_ratio)
    top = min(depth(bgr), lim_v)
    bottom = min(depth(bgr[::-1]), lim_v)
    left = min(depth(np.transpose(bgr, (1, 0, 2))), lim_h)
    right = min(depth(np.transpose(bgr, (1, 0, 2))[::-1]), lim_h)

    if top + bottom >= h * 0.8 or left + right >= w * 0.8:
        return bgr
    return bgr[top: h - bottom, left: w - right]


def trim_borders(
    bgr: np.ndarray,
    tol: int = 22,
    pad_ratio: float = 0.004,
    max_ratio: float = 0.25,
) -> np.ndarray:
    """
    切掉与四周背景色一致的多余边框（白边/黑边）。
    每边最多切掉 max_ratio（默认 25%），避免把纸张版心的留白也切没。
    """
    h, w = bgr.shape[:2]
    bg = _background_color(bgr)
    diff = np.abs(bgr.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    mask = diff > tol
    if not mask.any():
        return bgr

    row_ratio = mask.mean(axis=1)
    col_ratio = mask.mean(axis=0)
    # 一行里有 0.5% 以上像素偏离背景，就算"有内容"
    thr_r = max(row_ratio.max() * 0.03, 0.003)
    thr_c = max(col_ratio.max() * 0.03, 0.003)

    rows = np.where(row_ratio > thr_r)[0]
    cols = np.where(col_ratio > thr_c)[0]
    if len(rows) == 0 or len(cols) == 0:
        return bgr

    top, bottom = int(rows[0]), int(rows[-1])
    left, right = int(cols[0]), int(cols[-1])

    # 每边裁切量上限
    lim_v, lim_h = int(h * max_ratio), int(w * max_ratio)
    top = max(top, 0)
    left = max(left, 0)
    bottom = min(bottom, h - 1)
    right = min(right, w - 1)

    top_cut = min(top, lim_v)
    bottom_cut = min(h - 1 - bottom, lim_v)
    left_cut = min(left, lim_h)
    right_cut = min(w - 1 - right, lim_h)

    pad = int(round(min(h, w) * pad_ratio))
    top_cut = max(0, top_cut - pad)
    left_cut = max(0, left_cut - pad)
    bottom_cut = max(0, bottom_cut - pad)
    right_cut = max(0, right_cut - pad)

    out = bgr[top_cut: h - bottom_cut, left_cut: w - right_cut]
    if out.shape[0] < h * 0.3 or out.shape[1] < w * 0.3:
        return bgr
    return out


def fit_canvas(img: Image.Image, canvas: str, margin: float, bg=(255, 255, 255)) -> Image.Image:
    """把内容放进统一画布并居中，四周按比例留白"""
    if canvas in ("none", "", None):
        if margin <= 0:
            return img
        w, h = img.size
        pw, ph = int(w * margin), int(h * margin)
        out = Image.new("RGB", (w + pw * 2, h + ph * 2), bg)
        out.paste(img, (pw, ph))
        return out

    ratios = {"a4": 210 / 297, "a4-l": 297 / 210, "square": 1.0, "16:9": 16 / 9}
    ratio = ratios.get(canvas, 210 / 297)

    w, h = img.size
    inner_ratio = 1 - 2 * margin
    if w / h > ratio:                        # 内容偏宽 → 以宽定画布
        cw = int(w / inner_ratio)
        ch = int(cw / ratio)
    else:
        ch = int(h / inner_ratio)
        cw = int(ch * ratio)

    out = Image.new("RGB", (cw, ch), bg)
    out.paste(img, ((cw - w) // 2, (ch - h) // 2))
    return out


# ---------------------------------------------------------------- 导出压缩


def save_under_limit(
    img: Image.Image, out_path: Path, limit_bytes: int
) -> tuple[int, int, int]:
    """
    反复调整质量/尺寸，直到 JPG 体积 <= limit_bytes。
    返回 (最终字节数, 质量, 缩放百分比)
    """
    cur = img
    for _resize_round in range(8):
        lo, hi = 30, 95
        best: Optional[bytes] = None
        best_q = 30
        while lo <= hi:
            q = (lo + hi) // 2
            buf = io.BytesIO()
            cur.save(buf, "JPEG", quality=q, optimize=True, progressive=True,
                     subsampling=1 if q >= 70 else 2)
            size = buf.tell()
            if size <= limit_bytes:
                best = buf.getvalue()
                best_q = q
                lo = q + 1
            else:
                hi = q - 1
        if best is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(best)
            scale = int(round(cur.size[0] / img.size[0] * 100))
            return len(best), best_q, scale

        # 最低质量仍超标 → 缩小尺寸再试
        w, h = cur.size
        if min(w, h) < 400:
            break
        cur = cur.resize((max(1, int(w * 0.85)), max(1, int(h * 0.85))), Image.LANCZOS)

    # 兜底：无论如何写出去（极端情况）
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cur.save(out_path, "JPEG", quality=30, optimize=True, progressive=True)
    return out_path.stat().st_size, 30, int(round(cur.size[0] / img.size[0] * 100))


# ---------------------------------------------------------------- 单张处理


def process_one(
    src: Path,
    dst_dir: Path,
    args,
) -> dict:
    result = {"file": src.name, "ok": False, "note": "", "size": 0, "out": ""}
    steps: list[str] = []

    img = load_image(src)
    w0, h0 = img.size
    if HEIF_OK and src.suffix.lower() in HEIC_EXT:
        steps.append("HEIC解码")
    steps.append("按EXIF摆正")

    if CV2_OK:
        bgr = pil_to_cv(img)

        if not args.no_perspective:
            quad = detect_document_quad(bgr)
            if quad is not None:
                bgr2 = warp_document(bgr, quad)
                if bgr2.shape[:2] != bgr.shape[:2]:
                    steps.append("透视校正")
                bgr = bgr2
                bgr = deskew_small_angle(bgr)
            else:
                bgr = deskew_small_angle(bgr)

        if not args.no_rotate:
            bgr, rot_note = auto_rotate_text(bgr, force=args.rotate)
            if rot_note != "不旋转":
                steps.append(rot_note)

        if not args.no_flip:
            bgr, flip_note = auto_flip(bgr, force=args.flip)
            if flip_note != "不翻转":
                steps.append(flip_note)

        if not args.no_trim and args.trim_mode != "off":
            before = bgr.shape[:2]
            bgr = remove_edge_bands(bgr)
            if args.trim_mode == "white":       # 连纸张本身的白边一起切
                bgr = trim_borders(bgr, tol=args.trim_tol)
            if bgr.shape[:2] != before:
                steps.append("切边")

        img = cv_to_pil(bgr)
    else:
        result["note"] = "未安装 opencv，仅做了转格式与压缩"
        log("  ! 未安装 opencv-python，跳过校正类处理")

    img = fit_canvas(img, args.canvas, args.margin)
    if args.canvas not in ("none", "", None):
        steps.append(f"居中({args.canvas})")

    out_path = dst_dir / (src.stem + ".jpg")
    n = 1
    while out_path.exists():
        out_path = dst_dir / f"{src.stem}_{n}.jpg"
        n += 1

    size, q, scale = save_under_limit(img, out_path, args.max_bytes)
    if scale != 100:
        steps.append(f"缩放到{scale}%")
    steps.append(f"JPG q={q}")

    result.update(
        ok=True,
        note=" → ".join(steps),
        size=size,
        out=str(out_path),
    )
    log(
        f"  ✓ {src.name}  [{w0}×{h0} → {img.size[0]}×{img.size[1]}]"
        f"  {size / 1024:.0f} KB"
    )
    log(f"      {result['note']}")
    return result


# ---------------------------------------------------------------- 批处理


def collect_files(inputs: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for p in inputs:
        if p.is_file() and p.suffix.lower() in IMG_EXT:
            files.append(p)
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix.lower() in IMG_EXT:
                    files.append(f)
    # 去重、保序
    seen = set()
    out = []
    for f in files:
        key = str(f.resolve())
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="HEIC 资料图自动处理：透视校正 + 摆正 + 切边 + 居中 + 转JPG + 压到指定体积",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("inputs", nargs="*", help="输入文件或目录（可写多个）")
    p.add_argument("-o", "--out", default=None, help="输出目录（默认：输入目录/output_jpg）")
    p.add_argument("--max-size", type=float, default=1.0, help="单个文件体积上限，单位 MB，默认 1.0")
    p.add_argument("--canvas", default="none",
                   choices=["none", "a4", "a4-l", "square", "16:9"],
                   help="居中画布：none 只裁边（默认）/ a4 / a4-l / square / 16:9")
    p.add_argument("--margin", type=float, default=0.0, help="画布留白比例，如 0.03 表示 3%%")
    p.add_argument("--rotate", type=int, default=-1, choices=[-1, 0, 90, 180, 270],
                   help="旋转角度，-1 自动判断（默认）")
    p.add_argument("--flip", default="auto", choices=["auto", "h", "v", "none"],
                   help="翻转：auto 自动判断（默认）/ h 左右 / v 上下 / none 不翻")
    p.add_argument("--trim-tol", type=int, default=22, help="白边灵敏度 0-80，越大切得越多，默认 22")
    p.add_argument("--trim-mode", default="edge", choices=["edge", "white", "off"],
                   help="切边方式：edge 只切外侧异色边（默认，安全）/ white 连白边一起切 / off 不切")
    p.add_argument("--no-trim", action="store_true", help="不切边（等同 --trim-mode off）")
    p.add_argument("--no-rotate", action="store_true", help="不自动旋转")
    p.add_argument("--no-flip", action="store_true", help="不自动翻转")
    p.add_argument("--no-perspective", action="store_true", help="不做透视校正")
    p.add_argument("--quiet", action="store_true", help="少打印")
    return p


def interactive_inputs() -> list[Path]:
    log("=" * 62)
    log("  HEIC 资料图自动处理   透视校正 / 摆正 / 切边 / 居中 / 压到 1MB")
    log("=" * 62)
    log("请把资料图片所在的文件夹（或单个文件）路径粘贴到这里，然后回车：")
    log("  （在资源管理器里选中文件夹，按 Ctrl+Shift+C 可复制完整路径）")
    raw = input("路径：").strip().strip('"').strip("'")
    if not raw:
        log("没有输入路径，退出。")
        sys.exit(1)
    return [Path(raw)]


def main(argv: Optional[list[str]] = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

    parser = build_parser()
    args = parser.parse_args(argv)

    if not CV2_OK:
        log("提示：未安装 opencv-python，透视/切边/旋转功能不可用。")
        log("      安装：pip install opencv-python-headless")
    if not HEIF_OK:
        log("提示：未安装 pillow-heif，HEIC 文件无法解码。")
        log("      安装：pip install pillow-heif")

    inputs = [Path(x) for x in args.inputs] if args.inputs else interactive_inputs()

    missing = [p for p in inputs if not p.exists()]
    for p in missing:
        log(f"  ! 路径不存在：{p}")
    inputs = [p for p in inputs if p.exists()]
    if not inputs:
        return 1

    files = collect_files(inputs)
    if not files:
        log("没有找到可处理的图片（支持 heic/heif/jpg/png/webp/tif）。")
        return 1

    if args.out:
        out_dir = Path(args.out)
    else:
        first_dir = inputs[0] if inputs[0].is_dir() else inputs[0].parent
        out_dir = first_dir / "output_jpg"
    out_dir.mkdir(parents=True, exist_ok=True)

    args.max_bytes = int(args.max_size * 1000 * 1000)

    if not args.quiet:
        log(f"\n共找到 {len(files)} 个文件，输出目录：{out_dir}\n")

    ok = 0
    fail = 0
    total_bytes = 0
    for i, f in enumerate(files, 1):
        if not args.quiet:
            log(f"[{i}/{len(files)}] {f.name}")
        try:
            r = process_one(f, out_dir, args)
            if r["ok"]:
                ok += 1
                total_bytes += r["size"]
            else:
                fail += 1
        except Exception as e:
            fail += 1
            log(f"  ✗ 处理失败：{f.name} —— {type(e).__name__}: {e}")

    log("\n" + "-" * 62)
    log(f"完成：成功 {ok} 张，失败 {fail} 张")
    if ok:
        log(f"输出平均体积：{total_bytes / ok / 1024:.0f} KB（上限 {args.max_size} MB）")
    log(f"输出文件夹：{out_dir}")
    return 0 if fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
