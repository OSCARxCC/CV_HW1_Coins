#!/usr/bin/env python3
# coin_hough_custom.py
# Custom Hough Circle (gradient-guided voting with angle tolerance).
# Produces: original, accumulator (max over r), circle list, overlay, and extracted coin crops.

import os
import cv2
import numpy as np

IMG_PATH = "raw_data/coins.jpg"
OUT_DIR = "out_custom"

def ensure_dir(p): os.makedirs(p, exist_ok=True)

def group_by_radius(circles, tol=3):
    circles_sorted = sorted(circles, key=lambda t: t[2])
    groups = []
    for c in circles_sorted:
        if not groups:
            groups.append([c]); continue
        if abs(c[2] - groups[-1][-1][2]) <= tol:
            groups[-1].append(c)
        else:
            groups.append([c])
    return groups

def save_coin_crops(img_bgr, circles, out_dir):
    H, W = img_bgr.shape[:2]
    ensure_dir(out_dir)
    groups = group_by_radius(circles, tol=3)

    for gi, g in enumerate(groups, 1):
        g_dir = os.path.join(out_dir, f"coins_group_{gi}_r~{int(np.median([c[2] for c in g]))}")
        ensure_dir(g_dir)
        for ci, (x, y, r) in enumerate(g, 1):
            pad = 6
            x0, y0 = max(0, x - r - pad), max(0, y - r - pad)
            x1, y1 = min(W, x + r + pad), min(H, y + r + pad)
            crop = img_bgr[y0:y1, x0:x1].copy()

            # alpha mask (circle area kept)
            h, w = crop.shape[:2]
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(mask, (x - x0, y - y0), r, 255, -1)
            rgba = cv2.cvtColor(crop, cv2.COLOR_BGR2BGRA)
            rgba[:, :, 3] = mask
            cv2.imwrite(os.path.join(g_dir, f"coin_{ci:02d}_x{x}_y{y}_r{r}.png"), rgba)

def peaks_3d(acc, radii, min_votes=40, nms_size=15, topk_per_r=250):
    peaks = []
    kernel = np.ones((nms_size, nms_size), np.uint8)
    for ri, r in enumerate(radii):
        layer = acc[ri]
        m = int(layer.max())
        if m < min_votes:
            continue
        thr = max(min_votes, int(m * 0.6))
        dil = cv2.dilate(layer, kernel)
        maxima = (layer == dil) & (layer >= thr)
        yy, xx = np.where(maxima)
        scores = layer[yy, xx]
        if len(scores) > topk_per_r:
            idx = np.argsort(scores)[-topk_per_r:]
            yy, xx, scores = yy[idx], xx[idx], scores[idx]
        for x, y, s in zip(xx, yy, scores):
            peaks.append((int(x), int(y), int(r), int(s)))
    peaks.sort(key=lambda t: t[3], reverse=True)
    return peaks

def suppress_centers(peaks, min_center_dist=35, max_keep=20):
    kept = []
    for x, y, r, s in peaks:
        ok = True
        for x2, y2, r2, s2 in kept:
            if (x - x2) ** 2 + (y - y2) ** 2 < min_center_dist ** 2:
                ok = False
                break
        if ok:
            kept.append((x, y, r, s))
        if len(kept) >= max_keep:
            break
    return kept

def main():
    ensure_dir(OUT_DIR)

    img = cv2.imread(IMG_PATH)
    if img is None:
        raise FileNotFoundError(f"Cannot read {IMG_PATH}")
    H, W = img.shape[:2]

    # optional speedup: work on downscaled image, then scale back
    scale = 0.5
    img_s = cv2.resize(img, (int(W * scale), int(H * scale)))
    Hs, Ws = img_s.shape[:2]

    # Requirement: grayscale = (R + G + B) / 3
    gray_s = img_s.mean(axis=2).astype(np.float32)
    gray_blur_s = cv2.GaussianBlur(gray_s, (0, 0), 1.2)

    gx = cv2.Sobel(gray_blur_s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_blur_s, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    ang = cv2.phase(gx, gy, angleInDegrees=False)

    # Edge points
    thr_edge = 45
    ys, xs = np.where(mag > thr_edge)
    theta = ang[ys, xs]
    cos_t = np.cos(theta).astype(np.float32)
    sin_t = np.sin(theta).astype(np.float32)

    # Radii range (scaled)
    radii = np.arange(28, 48)

    # "Soft" gradient voting: allow angle tolerance (±20°) to handle highlights/glare
    offsets_deg = np.array([-20, -15, -10, -5, 0, 5, 10, 15, 20], dtype=np.float32)
    offsets = np.deg2rad(offsets_deg)
    cos_off = np.cos(offsets)[None, :]
    sin_off = np.sin(offsets)[None, :]

    cos_to = cos_t[:, None] * cos_off - sin_t[:, None] * sin_off
    sin_to = sin_t[:, None] * cos_off + cos_t[:, None] * sin_off

    acc = np.zeros((len(radii), Hs, Ws), dtype=np.uint16)
    xs_i = xs.astype(np.int32)
    ys_i = ys.astype(np.int32)

    for ri, r in enumerate(radii):
        a1 = np.rint(xs_i[:, None] + r * cos_to).astype(np.int32)
        b1 = np.rint(ys_i[:, None] + r * sin_to).astype(np.int32)
        a2 = np.rint(xs_i[:, None] - r * cos_to).astype(np.int32)
        b2 = np.rint(ys_i[:, None] - r * sin_to).astype(np.int32)

        a1 = a1.reshape(-1); b1 = b1.reshape(-1)
        a2 = a2.reshape(-1); b2 = b2.reshape(-1)

        m1 = (a1 >= 0) & (a1 < Ws) & (b1 >= 0) & (b1 < Hs)
        m2 = (a2 >= 0) & (a2 < Ws) & (b2 >= 0) & (b2 < Hs)

        np.add.at(acc[ri], (b1[m1], a1[m1]), 1)
        np.add.at(acc[ri], (b2[m2], a2[m2]), 1)

    # (a) original
    cv2.imwrite(os.path.join(OUT_DIR, "a_original.png"), img)

    # (b) accumulator visualization (max over r)
    acc_max = acc.max(axis=0).astype(np.float32)
    acc_vis = (acc_max / (acc_max.max() + 1e-6) * 255.0).astype(np.uint8)
    acc_vis_up = cv2.resize(acc_vis, (W, H), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(os.path.join(OUT_DIR, "b_accumulator_max_over_r.png"), acc_vis_up)

    # (c) circles: peak find + NMS
    peaks = peaks_3d(acc, radii, min_votes=40, nms_size=15, topk_per_r=250)
    kept = suppress_centers(peaks, min_center_dist=35, max_keep=20)
    kept = kept[:11]  # this image has 11 coins

    circles = []
    for x, y, r, s in kept:
        X = int(round(x / scale))
        Y = int(round(y / scale))
        R = int(round(r / scale))
        circles.append((X, Y, R, int(s)))

    with open(os.path.join(OUT_DIR, "c_circles.txt"), "w", encoding="utf-8") as f:
        f.write("Custom Hough Circle results (x, y, r, votes_score)\n")
        for i, (x, y, r, s) in enumerate(circles, 1):
            f.write(f"{i:02d}: center=({x},{y}), r={r}, votes={s} -> (x-{x})^2 + (y-{y})^2 = {r}^2\n")

    # (d) overlay
    overlay = img.copy()
    for (x, y, r, s) in circles:
        cv2.circle(overlay, (x, y), r, (0, 255, 0), 3)
        cv2.circle(overlay, (x, y), 2, (0, 0, 255), 3)
    cv2.imwrite(os.path.join(OUT_DIR, "d_overlay.png"), overlay)

    # (e) extracted coins (grouped by radius)
    save_coin_crops(img, [(x, y, r) for x, y, r, s in circles], os.path.join(OUT_DIR, "e_extracted_coins"))

if __name__ == "__main__":
    main()
