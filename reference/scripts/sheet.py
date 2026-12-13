import sys, cv2, numpy as np
d, out, cols, tw = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); idx = [int(v) for v in sys.argv[5].split(",")]
pre = sys.argv[6] if len(sys.argv) > 6 else ""
th = tw * 9 // 16; tiles = []
for i in idx:
    im = cv2.imread(f"{d}/{pre}{i:04d}.png")
    if im is None: im = np.zeros((th, tw, 3), np.uint8)
    t = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
    if t.ndim == 2: t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
    cv2.putText(t, str(i), (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2); tiles.append(t)
while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out, np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(len(tiles) // cols)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
