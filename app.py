import io
import math
import zipfile
import numpy as np
import cv2
import streamlit as st
from PIL import Image, ImageDraw

st.set_page_config(page_title="그림파일 → 외곽선 DXF 변환", layout="wide")

st.title("그림파일 → 종이 외곽선 DXF 변환 웹앱")
st.caption("업로드한 그림파일에서 밝은 종이 형상만 분리하여 외곽선 PNG와 DXF를 생성합니다.")

def make_dxf(points, layer="OUTLINE", closed=True, mm_per_px=1.0):
    """R12 DXF closed POLYLINE 생성"""
    pts = np.asarray(points, dtype=float)
    minx, miny = pts[:, 0].min(), pts[:, 1].min()
    maxy = pts[:, 1].max()

    cad = np.column_stack([
        (pts[:, 0] - minx) * mm_per_px,
        (maxy - pts[:, 1]) * mm_per_px,
    ])

    s = []
    s += ["0","SECTION","2","HEADER","9","$ACADVER","1","AC1009","0","ENDSEC"]
    s += ["0","SECTION","2","TABLES","0","TABLE","2","LAYER","70","1"]
    s += ["0","LAYER","2",layer,"70","0","62","7","6","CONTINUOUS"]
    s += ["0","ENDTAB","0","ENDSEC"]
    s += ["0","SECTION","2","ENTITIES"]
    s += ["0","POLYLINE","8",layer,"66","1","70","1" if closed else "0"]
    for x, y in cad:
        s += ["0","VERTEX","8",layer,"10",f"{x:.3f}","20",f"{y:.3f}","30","0.0"]
    s += ["0","SEQEND","0","ENDSEC","0","EOF"]
    return "\n".join(s).encode("ascii")

def smooth_closed(points, window=1):
    pts = np.asarray(points, dtype=float)
    if window <= 1:
        return pts
    window = int(window)
    if window % 2 == 0:
        window += 1
    pad = window // 2
    ext = np.vstack([pts[-pad:], pts, pts[:pad]])
    kernel = np.ones(window) / window
    sx = np.convolve(ext[:, 0], kernel, mode="valid")
    sy = np.convolve(ext[:, 1], kernel, mode="valid")
    return np.column_stack([sx, sy])

def resample_by_step(points, step_px=4.0):
    pts = np.asarray(points, dtype=float)
    diff = np.diff(np.vstack([pts, pts[0]]), axis=0)
    seg_len = np.sqrt((diff ** 2).sum(axis=1))
    cum = np.concatenate([[0], np.cumsum(seg_len)])
    total = cum[-1]
    if total <= 0:
        return pts
    targets = np.arange(0, total, max(step_px, 0.5))
    out = []
    for t in targets:
        i = np.searchsorted(cum, t, side="right") - 1
        i = min(i, len(pts) - 1)
        r = (t - cum[i]) / max(seg_len[i], 1e-9)
        p = pts[i] + r * (pts[(i + 1) % len(pts)] - pts[i])
        out.append(p)
    return np.asarray(out)

def extract_outline(pil_img, threshold, close_size, open_size, simplify_eps, smooth_window, sample_step):
    img = np.array(pil_img.convert("RGB"))
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0]

    mask = (L >= threshold).astype(np.uint8) * 255

    if open_size > 0:
        k = np.ones((open_size, open_size), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    if close_size > 0:
        k = np.ones((close_size, close_size), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if num <= 1:
        raise ValueError("종이 영역을 찾지 못했습니다. 임계값을 낮춰보세요.")

    largest = max(range(1, num), key=lambda i: stats[i, cv2.CC_STAT_AREA])
    paper = (labels == largest).astype(np.uint8) * 255

    contours, _ = cv2.findContours(paper, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("외곽선을 찾지 못했습니다.")

    cnt = max(contours, key=cv2.contourArea)

    if simplify_eps > 0:
        cnt = cv2.approxPolyDP(cnt, simplify_eps, True)

    pts = cnt[:, 0, :].astype(float)
    pts = smooth_closed(pts, smooth_window)
    pts = resample_by_step(pts, sample_step)
    return pts, paper

def preview_image(points, width, height, transparent=False):
    mode = "RGBA" if transparent else "RGB"
    bg = (255, 255, 255, 0) if transparent else "white"
    img = Image.new(mode, (width, height), bg)
    draw = ImageDraw.Draw(img)
    pts = [tuple(map(float, p)) for p in points]
    color = (0, 0, 0, 255) if transparent else "black"
    draw.line(pts + [pts[0]], fill=color, width=3)
    return img

def overlay_image(pil_img, points):
    img = pil_img.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    pts = [tuple(map(float, p)) for p in points]
    draw.line(pts + [pts[0]], fill=(255, 0, 0), width=4)
    return img

with st.sidebar:
    st.header("변환 설정")
    threshold = st.slider("종이 밝기 임계값", 80, 255, 196)
    open_size = st.slider("작은 잡음 제거 Open 커널", 0, 21, 16, step=2)
    close_size = st.slider("종이 내부 구멍/격자 제거 Close 커널", 0, 51, 38, step=2)
    simplify_eps = st.slider("외곽 단순화 정도(px)", 0.0, 10.0, 4.9, 0.1)
    smooth_window = st.slider("곡선 부드럽게 처리", 1, 31, 1, step=2)
    sample_step = st.slider("DXF 점 간격(px)", 1.0, 20.0, 1.0, 0.5)

    st.divider()
    st.subheader("스케일")
    grid_mm = st.number_input("격자 1칸 실제 크기(mm)", value=10.0, min_value=0.1)
    grid_px = st.number_input("격자 1칸 픽셀 수(px)", value=24.3, min_value=0.1)
    mm_per_px = grid_mm / grid_px

uploaded = st.file_uploader("변환 대상 그림파일을 업로드하세요", type=["png", "jpg", "jpeg", "bmp", "webp"])

if uploaded:
    pil_img = Image.open(uploaded)
    st.write(f"입력 이미지 크기: {pil_img.width} × {pil_img.height}px")

    try:
        pts, mask = extract_outline(
            pil_img, threshold, close_size, open_size, simplify_eps, smooth_window, sample_step
        )

        overlay = overlay_image(pil_img, pts)
        outline = preview_image(pts, pil_img.width, pil_img.height, transparent=False)
        outline_trans = preview_image(pts, pil_img.width, pil_img.height, transparent=True)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("원본 위 외곽 확인")
            st.image(overlay, use_container_width=True)
        with col2:
            st.subheader("추출 외곽선")
            st.image(outline, use_container_width=True)

        st.success(f"외곽선 점 개수: {len(pts)}개 / 적용 스케일: {mm_per_px:.6f} mm/px")

        dxf_bytes = make_dxf(pts, mm_per_px=mm_per_px)

        png_buf = io.BytesIO()
        outline.save(png_buf, format="PNG")

        trans_buf = io.BytesIO()
        outline_trans.save(trans_buf, format="PNG")

        overlay_buf = io.BytesIO()
        overlay.save(overlay_buf, format="PNG")

        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("outline.dxf", dxf_bytes)
            z.writestr("outline.png", png_buf.getvalue())
            z.writestr("outline_transparent.png", trans_buf.getvalue())
            z.writestr("overlay.png", overlay_buf.getvalue())

        st.download_button("DXF 다운로드", dxf_bytes, file_name="outline.dxf", mime="application/dxf")
        st.download_button("PNG 다운로드", png_buf.getvalue(), file_name="outline.png", mime="image/png")
        st.download_button("결과 ZIP 다운로드", zip_buf.getvalue(), file_name="outline_result.zip", mime="application/zip")

    except Exception as e:
        st.error(str(e))
else:
    st.info("왼쪽 설정을 확인한 뒤, 변환할 그림파일을 업로드하세요.")
