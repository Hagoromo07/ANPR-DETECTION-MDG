"""
Agent de Détection A_D — « Agent Perception » (Tableau III.2, Annexe 3).

Adapté de helpers/yolo_model.py du dépôt de référence : la fonction
detecting() devient la méthode detect(). L'agent répond aussi aux
requêtes REQ_DET de l'Agent de Correction (canal de retour, III.3.2) :
  • recrop()          action a4 : nouveau recadrage avec une marge δ
  • redetect_local()  action a5 : re-détection locale avec τ_D abaissé
"""
import cv2
import numpy as np

from anpr_mas.config import make_models, model_input_size, resolve


def clip_box(box, shape):
    h, w = shape[:2]
    x1, y1, x2, y2 = box
    return (max(0.0, float(x1)), max(0.0, float(y1)), min(float(w), float(x2)), min(float(h), float(y2)))


def crop(image, box):
    x1, y1, x2, y2 = (int(round(v)) for v in clip_box(box, image.shape))
    return image[y1:y2, x1:x2]


def expand_box(box, margin, shape):
    """Élargit la boîte de `margin` (fraction) dans toutes les directions."""
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
    return clip_box((x1 - dx, y1 - dy, x2 + dx, y2 + dy), shape)


class PerceptionAgent:
    name = "A_D"

    def __init__(self, cfg, model=None):
        self.cfg = cfg
        if model is None:
            model = make_models(cfg)[0]
        if model is None:
            from ultralytics import YOLO
            model = YOLO(resolve(cfg["weights"]), task="detect")
        self.model = model
        native, fixed = model_input_size(cfg.get("weights"), model)
        native = native or 800
        if fixed:                      # modèle exporté à taille figée : une seule taille possible
            self.imgsz = self.redetect_imgsz = native
        else:
            self.imgsz = cfg.get("imgsz") or native
            self.redetect_imgsz = min(cfg.get("redetect_imgsz") or self.imgsz, self.imgsz)

    # ── Seuils adaptatifs (Annexe 3), désactivés par défaut ────────────────
    def adaptive_tau(self, image, tilt_deg=0.0):
        tau = self.cfg["tau_D"]
        if not self.cfg.get("adaptive_thresholds"):
            return tau
        v = float(cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 2].mean())
        if v < 40:
            tau -= 0.05           # faible luminosité
        elif v > 200:
            tau += 0.05           # forte réflexion
        if abs(tilt_deg) > 30:
            tau -= 0.03           # angle défavorable
        return tau

    # ── D_θD(I) = {(b_k, s_k)} (éq. III.01) ────────────────────────────────
    def detect(self, image, tau=None, nms_iou=None, imgsz=None):
        """Renvoie la liste [(boîte (x1, y1, x2, y2), score)] triée par score décroissant."""
        if image is None or image.size == 0:
            return []
        tau = self.adaptive_tau(image) if tau is None else tau
        nms_iou = self.cfg["nms_iou"] if nms_iou is None else nms_iou
        res = self.model.predict(image, imgsz=imgsz or self.imgsz, conf=tau, iou=nms_iou,
                                 device=self.cfg.get("device"), verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.zeros((0, 4))
        scores = res.boxes.conf.cpu().numpy() if len(res.boxes) else np.zeros(0)
        dets = [(tuple(map(float, b)), float(s)) for b, s in zip(boxes, scores) if s >= tau]
        return sorted(dets, key=lambda d: -d[1])

    def detect_best(self, image):
        """b̂ = argmax s_k si max s_k ≥ τ_D (éq. III.01)."""
        dets = self.detect(image)
        return dets[0] if dets else None

    # ── Requêtes REQ_DET ────────────────────────────────────────────────────
    def recrop(self, image, box, margin=None):
        """Action a4 : recadrage avec une marge δ autour de la boîte courante."""
        return expand_box(box, self.cfg["recrop_margin"] if margin is None else margin, image.shape)

    def redetect_local(self, image, box):
        """Action a5 : re-détection dans une région élargie autour de la boîte,
        avec τ_D abaissé et NMS assouplie. Renvoie (boîte, score) ou None."""
        region = expand_box(box, self.cfg["redetect_context"], image.shape)
        x1, y1 = int(region[0]), int(region[1])
        sub = crop(image, region)
        tau = max(0.05, self.cfg["tau_D"] - self.cfg["redetect_tau_drop"])
        dets = self.detect(sub, tau=tau, nms_iou=self.cfg["redetect_nms_iou"], imgsz=self.redetect_imgsz)
        if not dets:
            return None
        # On garde la détection qui recouvre le mieux la boîte d'origine
        cand = [((b[0] + x1, b[1] + y1, b[2] + x1, b[3] + y1), s) for b, s in dets]
        return max(cand, key=lambda d: (iou(d[0], box), d[1]))


def iou(a, b):
    xA, yA, xB, yB = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)
