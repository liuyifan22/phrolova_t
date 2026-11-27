"""Image geometry shared by every module: character crops, CutNet line strips, the JPEG channel, alignments.

A text line is described by its em box (x0, y0, x1, y1): y1 - y0 is the em (the height of a full-width character
cell) and the box spans the line horizontally. All coordinates are in pixels of the image the line is read from.
"""
import cv2
import numpy as np

CTX = 1.6        # a character crop covers 1.6 em around the piece centre ...
VIEW = 1.3       # ... of which CodebookNet sees the central 1.3 em
CROP = 32        # crop side in pixels
PX_EM = 15.0     # CutNet strip resolution: 15 px per em
STRIP_H = 24     # CutNet strip height (1.6 em)


def crop_piece(img, cx, cy, em):
    """32 x 32 crop of `img` covering CTX em, centred on (cx, cy); sub-pixel accurate, bilinear."""
    s = CTX * em
    k = s / CROP
    M = np.float32([[k, 0, cx - s / 2 + 0.5 * k - 0.5], [0, k, cy - s / 2 + 0.5 * k - 0.5]])
    return cv2.warpAffine(img, M, (CROP, CROP), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def line_strip(img, y0, y1, xa, xb):
    """CutNet input: the line resampled to 15 px per em, 1.6 em tall, from 1 em before the line to 1 em after it.
    Returns (strip, x of the strip's left edge in image px, image px per strip px)."""
    em = y1 - y0
    cy = (y0 + y1) / 2
    x_left = xa - 1.0 * em
    k = em / PX_EM
    W = int(np.ceil((xb - xa + 2 * em) / k))
    M = np.float32([[k, 0, x_left + 0.5 * k - 0.5], [0, k, cy - 0.8 * em + 0.5 * k - 0.5]])
    s = cv2.warpAffine(img, M, (max(W, 16), STRIP_H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                       borderMode=cv2.BORDER_REPLICATE)
    return s, x_left, k


def jpeg(img, q=75):
    """JPEG round trip of an RGB uint8 image (the compression step of the TinyHanzi channel)."""
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(img[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1].copy()


def shrink(img, scale, q=75):
    """The TinyHanzi degradation: area downsampling by `scale`, then JPEG (quality q; None = no JPEG)."""
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return jpeg(small, q) if q else small


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev, d[j] = d[j], cur
    return d[-1]


def align(gt, pred):
    """Levenshtein alignment; [(i_gt, j_pred)] for equal or substituted pairs."""
    n, m = len(gt), len(pred)
    D = np.zeros((n + 1, m + 1), int)
    D[:, 0] = range(n + 1)
    D[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (gt[i - 1] != pred[j - 1]))
    i, j, out = n, m, []
    while i > 0 and j > 0:
        if D[i, j] == D[i - 1, j - 1] + (gt[i - 1] != pred[j - 1]):
            out.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif D[i, j] == D[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return out[::-1]
