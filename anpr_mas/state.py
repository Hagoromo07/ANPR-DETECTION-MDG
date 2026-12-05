"""
État d'une hypothèse de plaque (section III.3.3).

s_t = (c_t, v_t, q_t, s_D,t, n_t, τ_t)

  c_t   confiance globale de la lecture courante (min des confiances, éq. III.02)
  v_t   validité syntaxique 1[ŷ_t ∈ L]
  q_t   qualité d'image du recadrage : netteté, contraste, inclinaison, rapport h/l
  s_D,t score de détection de la boîte courante
  n_t   nombre d'applications de chaque action
  τ_t   temps consommé depuis le début du traitement de la plaque (ms)

L'état est volontairement de petite dimension : son évaluation est
négligeable devant le temps d'une lecture OCR.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np


def image_quality(crop):
    """Vecteur q_t : netteté, contraste, inclinaison estimée (degrés), rapport h/l, hauteur."""
    if crop is None or crop.size == 0:
        return {"sharpness": 0.0, "contrast": 0.0, "tilt": 0.0, "aspect": 0.0, "height": 0.0}
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    h, w = gray.shape[:2]
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(gray.std())
    return {
        "sharpness": sharpness,
        "contrast": contrast,
        "tilt": estimate_tilt(gray),
        "aspect": h / max(w, 1),
        "height": float(h),
    }


def estimate_tilt(gray):
    """Inclinaison dominante des contours (degrés, dans [-45, 45])."""
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=30,
                            minLineLength=max(10, gray.shape[1] // 4), maxLineGap=5)
    if lines is None:
        return 0.0
    angles = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if -45 <= a <= 45:
            angles.append(a)
    return float(np.median(angles)) if angles else 0.0


@dataclass
class PlateState:
    text: str = ""
    conf: float = 0.0
    valid: bool = False
    quality: dict = field(default_factory=dict)
    det_score: float = 0.0
    step: int = 0
    counts: dict = field(default_factory=dict)   # n_t
    elapsed_ms: float = 0.0                       # τ_t
    box: tuple = None                             # boîte courante (x1, y1, x2, y2), coordonnées globales
    crop: object = None                           # recadrage courant (non utilisé dans ψ)
    ref_area: float = 0.0                         # surface de la plaque à l'échelle du recadrage

    def features(self, actions, budget_ms):
        """ψ(s_t) : vecteur de caractéristiques normalisées (biais inclus)."""
        q = self.quality or {}
        return np.array([
            1.0,
            self.conf,
            float(self.valid),
            np.log1p(q.get("sharpness", 0.0)) / 10.0,
            q.get("contrast", 0.0) / 128.0,
            abs(q.get("tilt", 0.0)) / 45.0,
            q.get("aspect", 0.0),
            min(q.get("height", 0.0), 200.0) / 200.0,
            self.det_score,
            min(len(self.text), 8) / 7.0,
            self.elapsed_ms / max(budget_ms, 1.0),
            *[float(self.counts.get(a, 0)) for a in actions],
        ], dtype=float)
