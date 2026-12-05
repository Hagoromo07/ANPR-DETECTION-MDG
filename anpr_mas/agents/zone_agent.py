"""
Agent de Zone A_Z^j (Tableau III.2, section III.4).

Chaque Agent de Zone possède ses propres agents fonctionnels (détection,
lecture, correction, validation) : il détecte les plaques de sa zone Z_j,
renvoie les boîtes en coordonnées globales (translation φ_j), puis exécute
la boucle de correction pour les plaques qui lui sont attribuées.

Pour m > 1, chaque Agent de Zone vit dans un processus séparé
(multiprocessing), ce qui contourne le GIL de Python ; les fonctions
_worker_* ci-dessous sont les points d'entrée de ces processus.
"""
import time

from anpr_mas.agents.correction_agent import CorrectionAgent
from anpr_mas.agents.ocr_agent import OCRAgent
from anpr_mas.agents.perception_agent import PerceptionAgent
from anpr_mas.agents.validation_agent import ValidationAgent
from anpr_mas.config import resolve
from anpr_mas.decision import PolicyModels


class ZoneAgent:
    def __init__(self, cfg, zone_id=0, detector=None, reader=None, models=None):
        self.cfg, self.zone_id = cfg, zone_id
        self.name = f"A_Z{zone_id}"
        self.AD = PerceptionAgent(cfg, detector)
        self.AL = OCRAgent(cfg, reader)
        self.AV = ValidationAgent(cfg)
        self.models = models or PolicyModels.load(resolve(cfg["policy_file"]))
        self.AC = CorrectionAgent(cfg, self.models, self.AD, self.AL, self.AV, seed=cfg["seed"] + zone_id)

    def detect(self, zone_img, offset):
        """Détection dans la zone, boîtes renvoyées en coordonnées globales (φ_j)."""
        t0 = time.perf_counter()
        ox, oy = offset
        dets = [((b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy), s) for b, s in self.AD.detect(zone_img)]
        return dets, (time.perf_counter() - t0) * 1000

    def read(self, zone_img, offset, box, score, strategy, det_ms=0.0):
        """Boucle de correction pour une plaque ; zone_img est la sous-image de la zone."""
        ox, oy = offset
        local = (box[0] - ox, box[1] - oy, box[2] - ox, box[3] - oy)
        res = self.AC.run(zone_img, local, score, strategy=strategy, det_ms=det_ms)
        bx = res["box"]
        res["box"] = (bx[0] + ox, bx[1] + oy, bx[2] + ox, bx[3] + oy)
        res["zone"] = self.zone_id
        return res


# ── Points d'entrée des processus (m > 1) ──────────────────────────────────
_AGENT = None


def _worker_init(cfg):
    """Chaque processus charge son propre YOLO et son propre EasyOCR (non partageables)."""
    global _AGENT
    import os
    _AGENT = ZoneAgent(cfg, zone_id=os.getpid() % 1000)


def _worker_detect(args):
    zone_img, offset = args
    return _AGENT.detect(zone_img, offset)


def _worker_read(args):
    zone_img, offset, box, score, strategy, det_ms = args
    return _AGENT.read(zone_img, offset, box, score, strategy, det_ms)
