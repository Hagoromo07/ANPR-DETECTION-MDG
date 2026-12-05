"""
Panneau latéral « Plaques détectées » pour la vidéo.

Au lieu de dessiner des cadres sur l'image, chaque véhicule lu apparaît
dans une colonne à droite : petite capture du véhicule, plaque en grand
(vert = format malgache valide, orange = hors format) et moment de la
vidéo. Les lectures les plus récentes sont en haut.
"""
import os
from datetime import datetime

import cv2
import numpy as np

from helpers.ocr_utils import _draw_label

PANEL_W = 400
ROW_H = 118
THUMB_W, THUMB_H = 170, 104
BG = (32, 32, 32)
GREEN, ORANGE = (0, 170, 0), (0, 140, 255)


def vehicle_crop(frame, box):
    """Image du véhicule autour de la plaque : la plaque est en bas de la
    face avant/arrière, on élargit donc surtout vers le haut et les côtés."""
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    cx1, cx2 = max(0, int(x1 - 1.2 * w)), min(W, int(x2 + 1.2 * w))
    cy1, cy2 = max(0, int(y1 - 4.0 * h)), min(H, int(y2 + 1.5 * h))
    return frame[cy1:cy2, cx1:cx2].copy()


def format_date(d):
    """J/M/AA HH:MM, ex. 3/12/26 21:36."""
    return f"{d.day}/{d.month}/{d:%y} {d:%H:%M}"


def vehicle_thumb(frame, box=None):
    """Vignette du panneau : à partir d'une image de véhicule déjà découpée
    (box=None) ou d'une image complète et de la boîte de la plaque."""
    crop = frame if box is None else vehicle_crop(frame, box)
    if crop is None or crop.size == 0:
        return np.full((THUMB_H, THUMB_W, 3), 60, np.uint8)
    # redimensionnement sans déformation, centré sur fond sombre
    s = min(THUMB_W / crop.shape[1], THUMB_H / crop.shape[0])
    small = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))),
                       interpolation=cv2.INTER_AREA)
    thumb = np.full((THUMB_H, THUMB_W, 3), 45, np.uint8)
    oy, ox = (THUMB_H - small.shape[0]) // 2, (THUMB_W - small.shape[1]) // 2
    thumb[oy:oy + small.shape[0], ox:ox + small.shape[1]] = small
    return thumb


class PlatePanel:
    def __init__(self, height, show="lues", registry=None, save_dir=None):
        self.height = height
        self.show = show
        self.save_dir = save_dir   # captures enregistrées : <date>_<plaque>.jpg
        self.registry = registry   # PlateRegistry : un véhicule déjà enregistré n'est pas ajouté
        self.entries = {}          # track_id → {plate, valid, thumb, t}

    def update(self, track_results, frame, t_video):
        for tid, info in track_results.items():
            plate = info.get("plate")
            if not plate or (self.show == "valides" and not info.get("valid")):
                continue
            # image du véhicule au moment exact où la plaque retenue a été lue
            snap = info.get("snapshot")
            if snap is None:
                snap = vehicle_crop(frame, info["box"])
            when = info.get("ident_time") or datetime.now()
            e = self.entries.get(tid)
            if e is None:
                # nouveau véhicule : ignoré s'il a déjà été enregistré il y a moins de 5 min
                if self.registry is not None and not self.registry.register(plate, t_video):
                    continue
                self.entries[tid] = {"plate": plate, "valid": bool(info.get("valid")),
                                     "thumb": vehicle_thumb(snap), "t": t_video, "when": when}
                self._save(self.entries[tid], snap)
            elif e["plate"] != plate:
                # même véhicule, lecture améliorée par le vote : on met la ligne à jour
                if self.registry is not None:
                    self.registry.replace(e["plate"], plate, t_video)
                self._remove_saved(e)
                e.update(plate=plate, valid=bool(info.get("valid")), thumb=vehicle_thumb(snap), when=when)
                self._save(e, snap)

    def _save(self, e, snap):
        if not self.save_dir or snap is None or snap.size == 0:
            return
        os.makedirs(self.save_dir, exist_ok=True)
        path = os.path.join(self.save_dir, f"{e['when']:%Y%m%d_%H%M%S}_{e['plate']}.jpg")
        cv2.imwrite(path, snap)
        e["file"] = path

    @staticmethod
    def _remove_saved(e):
        try:
            if e.get("file"):
                os.remove(e["file"])
        except OSError:
            pass

    def render(self):
        panel = np.full((self.height, PANEL_W, 3), BG, np.uint8)
        cv2.putText(panel, "Plaques detectees", (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(panel, f"{len(self.entries)} vehicule(s)", (14, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (170, 170, 170), 1)
        y = 70
        for e in sorted(self.entries.values(), key=lambda e: -e["t"]):
            if y + ROW_H > self.height:
                break
            panel[y:y + THUMB_H, 10:10 + THUMB_W] = e["thumb"]
            color = GREEN if e["valid"] else ORANGE
            _draw_label(panel, e["plate"], 10 + THUMB_W + 12, y + 46, color, font_size=26)
            cv2.putText(panel, format_date(e["when"]), (10 + THUMB_W + 12, y + 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
            if not e["valid"]:
                cv2.putText(panel, "hors format", (10 + THUMB_W + 12, y + 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, ORANGE, 1)
            cv2.line(panel, (10, y + ROW_H - 6), (PANEL_W - 10, y + ROW_H - 6), (70, 70, 70), 1)
            y += ROW_H
        return panel
