"""Dessin des résultats : vert = accepté, orange = incertain/rejeté, rouge = abstention."""
import cv2

from helpers.ocr_utils import _draw_plate_text

COLORS = {"accepté": (0, 200, 0), "incertain": (0, 165, 255),
          "rejeté": (0, 165, 255), "abstention": (0, 0, 220)}


def draw(frame, results, zones=None):
    if zones and len(zones) > 1:
        for z in zones:
            cv2.rectangle(frame, (z[0], z[1]), (z[2] - 1, z[3] - 1), (200, 200, 200), 1)
    for r in results:
        x1, y1, x2, y2 = (int(v) for v in r["box"])
        color = COLORS.get(r["status"], (0, 165, 255))
        label = r["output"] if r["output"] else f"? {r['best_text'] or ''}".strip()
        top = max(y1 - 60, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.rectangle(frame, (x1, top), (max(x2, x1 + 160), y1), color, -1)
        _draw_plate_text(frame, label, (x1, top, max(x2, x1 + 160), y1), (255, 255, 255))
        info = f"{r['status']} p={r['best_p']:.2f} corr={r['n_corrections']}"
        cv2.putText(frame, info, (x1, min(y2 + 18, frame.shape[0] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return frame
