import cv2
import numpy as np

# -----------------------------
# Helpers
# -----------------------------
def preprocess(gray: np.ndarray) -> np.ndarray:
    """Enhance contrast + smooth to make intensity valleys cleaner."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g1 = clahe.apply(gray)
    g2 = cv2.bilateralFilter(g1, d=7, sigmaColor=40, sigmaSpace=40)
    g3 = cv2.GaussianBlur(g2, (0, 0), 1.2)
    return g3


def find_gap_curve(gray: np.ndarray, y_init: int, n_strips: int = 20, search_radius: int = 45):
    """
    Strip-wise gap valley detection:
    - split image into vertical strips
    - per strip: mean intensity per row (y projection)
    - find valley near running estimate y_init
    """
    h, w = gray.shape
    strip_w = w // n_strips

    xs, ys = [], []
    for s in range(n_strips):
        x0 = s * strip_w
        x1 = w if s == n_strips - 1 else (s + 1) * strip_w
        strip = gray[:, x0:x1]

        prof = strip.mean(axis=1)
        prof_s = cv2.GaussianBlur(prof.reshape(-1, 1), (1, 0), 7).ravel()

        lo = max(0, y_init - search_radius)
        hi = min(h - 1, y_init + search_radius)
        y_local = lo + int(np.argmin(prof_s[lo:hi + 1]))

        xs.append((x0 + x1 - 1) / 2.0)
        ys.append(y_local)
        y_init = y_local  # propagate

    return np.array(xs), np.array(ys)


def local_minima(signal: np.ndarray, distance: int = 55, threshold_rel: float = 0.13):
    """
    Local minima with:
    - spacing constraint (distance)
    - depth constraint (threshold_rel)
    """
    s = np.asarray(signal)
    s_norm = (s - s.min()) / (s.max() - s.min() + 1e-9)

    mins = []
    for i in range(1, len(s) - 1):
        if s[i] < s[i - 1] and s[i] <= s[i + 1]:
            mins.append(i)

    kept = []
    for i in mins:
        l = max(0, i - distance)
        r = min(len(s) - 1, i + distance)
        neigh = np.concatenate([s_norm[l:i], s_norm[i + 1:r + 1]])
        if neigh.size == 0:
            continue
        if (neigh.mean() - s_norm[i]) > threshold_rel:
            kept.append(i)

    # keep deepest first, enforce spacing
    kept_sorted = sorted(kept, key=lambda i: s[i])
    final = []
    for i in kept_sorted:
        if all(abs(i - j) >= distance for j in final):
            final.append(i)

    return sorted(final)


def fit_vertical_gap_line(gray: np.ndarray, y_curve_int: np.ndarray, x0: int,
                          region: str = "upper", win: int = 8, step: int = 3,
                          slope_clip: float = 0.12,
                          band_above: int = 80, band_below: int = 110,
                          max_mean_dev: float = 4.0, max_std_dev: float = 3.0):
    """
    Robust vertical gap line fit:
    - Only sample rows in a crown band near the jaw-gap curve (prevents roots/canals from dominating)
    - For each sampled y, pick darkest x in [x0-win, x0+win]
    - Reject if picks wander too far from x0 (mean/std constraints)
    - Fit x = a*y + b and clamp slope to keep near vertical
    """
    h, w = gray.shape
    x0 = int(x0)

    yb = int(y_curve_int[x0])

    if region == "upper":
        y_start = max(5, yb - band_above)
        y_end   = max(y_start + 5, yb - 10)
    else:
        y_start = min(h - 10, yb + 10)
        y_end   = min(h - 5,  yb + band_below)

    if y_end <= y_start + 5:
        return None

    ys = list(range(y_start, y_end, step))

    xs = []
    pts = []
    for y in ys:
        l = max(0, x0 - win)
        r = min(w - 1, x0 + win)
        row = gray[y, l:r + 1]
        x_min = l + int(np.argmin(row))
        xs.append(x_min)
        pts.append((x_min, y))

    xs = np.array(xs, dtype=float)

    # Reject if the "darkest pixel" drifts too far (usually means it locked onto roots/canals)
    if abs(xs.mean() - x0) > max_mean_dev:
        return None
    if xs.std() > max_std_dev:
        return None

    pts = np.array(pts, float)
    if len(pts) < 2:
        return None

    a, b = np.polyfit(pts[:, 1], pts[:, 0], 1)   # x = a*y + b
    a = float(np.clip(a, -slope_clip, slope_clip))

    y1, y2 = float(pts[:, 1].min()), float(pts[:, 1].max())
    x1, x2 = a * y1 + b, a * y2 + b

    return (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2)))

def refine_gap_x(gray: np.ndarray, y_curve_int: np.ndarray, x0: int,
                 region: str, win: int = 12,
                 up_band: int = 80, lo_band: int = 110) -> int:
    """
    Refine a gap x-position by picking the x (near x0) whose column has the
    lowest mean intensity inside a crown band near the red curve.
    This avoids drifting into roots because it never looks deep into the root area.
    """
    h, w = gray.shape
    x0 = int(x0)
    yb = int(y_curve_int[x0])

    if region == "upper":
        y0 = max(0, yb - up_band)
        y1 = max(0, yb - 10)
    else:
        y0 = min(h, yb + 10)
        y1 = min(h, yb + lo_band)

    if y1 <= y0 + 5:
        return x0

    best_x = x0
    best_val = 1e18
    for x in range(max(0, x0 - win), min(w, x0 + win + 1)):
        col = gray[y0:y1, x]
        val = float(col.mean()) if col.size else 1e18
        if val < best_val:
            best_val = val
            best_x = x

    return best_x


def gap_line_segment(y_curve_int: np.ndarray, x: int, h: int, region: str):
    """
    Draw a vertical segment starting at the red curve (y_curve_int[x]) and extending
    to the image border of the corresponding half.
      - upper: from y_curve -> top border (0)
      - lower: from y_curve -> bottom border (h-1)
    """
    yb = int(y_curve_int[x])

    if region == "upper":
        # from curve up to top
        return (int(x), 0), (int(x), yb)
    else:
        # from curve down to bottom
        return (int(x), yb), (int(x), h - 1)

# -----------------------------
# Main
# -----------------------------
def main():
    img_path = "teeth_sample.png"
    out_path = "teeth_gaps_overlay.png"

    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Could not read {img_path}")

    h, w = gray.shape
    g = preprocess(gray)

    # 1) Global y-gap estimate via full-image y projection (ignore top/bottom 5%)
    y_prof = g.mean(axis=1)
    y_smooth = cv2.GaussianBlur(y_prof.reshape(-1, 1), (1, 0), 7).ravel()
    margin = int(0.05 * h)
    tmp = y_smooth.copy()
    tmp[:margin] = tmp.max()
    tmp[h - margin:] = tmp.max()
    y0 = int(np.argmin(tmp))

    # 2) Strip-wise gap curve + quadratic fit
    xs, ys = find_gap_curve(g, y_init=y0, n_strips=20, search_radius=45)
    quad = np.polyfit(xs, ys, 2)  # y = ax^2 + bx + c

    x_grid = np.linspace(0, w - 1, w)
    y_curve = np.polyval(quad, x_grid)
    y_curve_int = np.clip(np.round(y_curve).astype(int), 0, h - 1)

    # 3) Band-limited column projections near crowns (IMPORTANT FIX)
    upper_prof = np.zeros(w, float)
    lower_prof = np.zeros(w, float)

    UP_BAND = 70
    LO_BAND = 100
    WIN_REFINE = 12


    for x in range(w):
        yb = y_curve_int[x]

        # Upper crowns band: just above gap
        u0 = max(0, yb - UP_BAND)
        u1 = max(0, yb - 10)
        up = g[u0:u1, x]

        # Lower crowns band: just below gap
        l0 = min(h, yb + 10)
        l1 = min(h, yb + LO_BAND)
        lo = g[l0:l1, x]

        upper_prof[x] = up.mean() if up.size else 255.0
        lower_prof[x] = lo.mean() if lo.size else 255.0

    upper_prof_s = cv2.GaussianBlur(upper_prof.reshape(1, -1), (0, 1), 7).ravel()
    lower_prof_s = cv2.GaussianBlur(lower_prof.reshape(1, -1), (0, 1), 7).ravel()

    # 4) Suppress border artifacts (IMPORTANT FIX)
    edge = int(0.02 * w)  # 6% of width
    upper_prof_s[:edge] = upper_prof_s.max()
    upper_prof_s[w - edge:] = upper_prof_s.max()
    lower_prof_s[:edge] = lower_prof_s.max()
    lower_prof_s[w - edge:] = lower_prof_s.max()

    # 5) Local minima for inter-tooth gaps (stricter)
    upper_gaps = local_minima(upper_prof_s, distance=55, threshold_rel=0.13)
    lower_gaps = local_minima(lower_prof_s, distance=55, threshold_rel=0.13)

    # 6) Fit vertical lines (refine x, then draw to border from red curve)
    upper_lines = []
    for x0 in upper_gaps:
        xr = refine_gap_x(g, y_curve_int, x0, region="upper", win=WIN_REFINE,
                        up_band=UP_BAND, lo_band=LO_BAND)
        seg = gap_line_segment(y_curve_int, xr, h, region="upper")
        if seg:
            upper_lines.append(seg)

    lower_lines = []
    for x0 in lower_gaps:
        xr = refine_gap_x(g, y_curve_int, x0, region="lower", win=WIN_REFINE,
                        up_band=UP_BAND, lo_band=LO_BAND)
        seg = gap_line_segment(y_curve_int, xr, h, region="lower")
        if seg:
            lower_lines.append(seg)

    # 7) Draw results  (IMPORTANT: outside loops)
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # Quadratic curve: upper/lower gap
    curve_pts = np.array([[int(x), int(round(y))] for x, y in zip(x_grid, y_curve)], np.int32)
    cv2.polylines(vis, [curve_pts], isClosed=False, color=(0, 0, 255), thickness=2)

    # Inter-tooth lines (extend from red curve to border)
    for (p1, p2) in upper_lines + lower_lines:
        cv2.line(vis, p1, p2, color=(0, 255, 0), thickness=2)

    cv2.imwrite(out_path, vis)
    print(f"Saved overlay: {out_path}")
    print(f"Upper gaps detected: {len(upper_lines)} | Lower gaps detected: {len(lower_lines)}")


if __name__ == "__main__":
    main()