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