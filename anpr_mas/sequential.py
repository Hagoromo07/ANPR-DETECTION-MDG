"""
Pipeline séquentiel de référence f_seq = V ∘ O ∘ R ∘ D (section III.2).

Quatre fonctions enchaînées sans aucun retour d'information. Il partage
exactement les mêmes agents (donc les mêmes poids, seuils et réglages
d'EasyOCR) que l'architecture multi-agent : seule l'organisation change
(hypothèse M2). Latence : T_seq = t_D(Ω) + Σ_k t_O^(k) (éq. III.06).
"""
import time

from anpr_mas.agents.ocr_agent import OCRAgent
from anpr_mas.agents.perception_agent import PerceptionAgent, crop
from anpr_mas.agents.validation_agent import ValidationAgent


class SequentialPipeline:
    def __init__(self, cfg, detector=None, reader=None):
        self.cfg = cfg
        self.D = PerceptionAgent(cfg, detector)
        self.O = OCRAgent(cfg, reader)
        self.V = ValidationAgent(cfg)

    def process(self, image, source=None):
        t0 = time.perf_counter()
        dets = self.D.detect(image)                              # D
        t_det = (time.perf_counter() - t0) * 1000
        results = []
        for box, score in dets:
            t1 = time.perf_counter()
            r = self.O.read(crop(image, box))                    # R puis O
            chk = self.V.check(r["raw"])                         # V
            results.append({
                "strategy": "sequentiel",
                "output": chk["text"],
                "status": self.V.verdict_seq(chk["text"], chk["valid"], r["conf"]),
                "best_text": chk["text"], "best_conf": r["conf"], "best_p": r["conf"],
                "box": box, "det_score": score, "n_corrections": 0, "actions": [],
                "latency_ms": (time.perf_counter() - t1) * 1000,
                "abstention": False,
            })
        return {"results": results, "latency_ms": (time.perf_counter() - t0) * 1000,
                "t_det_ms": t_det, "source": source}
