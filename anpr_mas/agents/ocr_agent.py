"""
Agent de Lecture A_L — « Agent OCR » (Tableau III.2, Annexe 3).

Adapté de helpers/ocr_utils.py du dépôt de référence : la fonction
easyocr_reading() devient la méthode read(). Le traitement de base est
celui du dépôt (Tableau IV.3) : EasyOCR en anglais, caractères non
alphanumériques remplacés par une espace, filtrage des zones de texte par
surface relative (region_threshold = 0,40).

O_θO(x) = (ŷ, c) avec c = min_i c_i (éq. III.02) : la confiance globale est
la plus faible des confiances des segments retenus.
"""
import re

import numpy as np

from anpr_mas.config import make_models


def select_segments(segments, area, threshold, same_line=0.6):
    """Filtre de surface relative (Tableau IV.3, region_threshold = 0,40).

    segments : [(bbox, texte, confiance)]. Le dépôt de référence comparait
    chaque zone de texte seule à la surface de la plaque ; or EasyOCR coupe
    souvent une plaque en morceaux (« 157 » + « TBN »), et chaque morceau
    passait sous le seuil. On garde les zones dont la hauteur des caractères
    est proche de la plus haute (même ligne de plaque) et on compare leur
    surface cumulée au seuil : le petit texte parasite reste écarté."""
    if not segments or area <= 0:
        return []
    def dims(bb):
        return (float(np.sum(np.subtract(bb[1], bb[0]))), float(np.sum(np.subtract(bb[2], bb[1]))))
    sized = [(seg, *dims(seg[0])) for seg in segments]
    h_max = max(h for _, _, h in sized)
    main = [(seg, l, h) for seg, l, h in sized if h >= same_line * h_max]
    if sum(l * h for _, l, h in main) / area <= threshold:
        return []
    main.sort(key=lambda t: float(np.mean([p[0] for p in t[0][0]])))     # gauche → droite
    return [seg for seg, _, _ in main]


class OCRAgent:
    name = "A_L"

    def __init__(self, cfg, reader=None):
        self.cfg = cfg
        self.engine = cfg.get("ocr_engine", "easyocr")
        if self.engine == "fast_plate_ocr" and reader is None:
            from fast_plate_ocr import LicensePlateRecognizer
            self.fpo = LicensePlateRecognizer(cfg.get("fpo_model", "cct-s-v2-global-model"))
            self.reader = None
            return
        if reader is None:
            reader = make_models(cfg)[1]
        if reader is None:
            import easyocr
            reader = easyocr.Reader(list(cfg["ocr_langs"]), gpu=cfg.get("ocr_gpu", False))
        self.reader = reader

    def read(self, crop, ref_area=None):
        """Renvoie {"raw": texte brut, "conf": c, "segments": [...]}.

        ref_area : surface de la plaque elle-même, à l'échelle du recadrage.
        Le filtre region_threshold compare chaque zone de texte à cette
        surface ; sans elle, un recadrage élargi (action a4) ferait passer le
        texte sous le seuil et la lecture serait vide."""
        if crop is None or crop.size == 0:
            return {"raw": "", "conf": 0.0, "segments": []}
        if self.engine == "fast_plate_ocr" and self.reader is None:
            return self._read_fpo(crop)
        results = self.reader.readtext(crop)
        area = min(ref_area, crop.shape[0] * crop.shape[1]) if ref_area else crop.shape[0] * crop.shape[1]
        cleaned = []
        for bbox, text, conf in results:
            text = re.sub(r"\s+", " ", re.sub(r"[^A-Za-z0-9]", " ", text)).strip()
            if text:
                cleaned.append((bbox, text, float(conf)))
        kept = [(t, c) for _, t, c in select_segments(cleaned, area, self.cfg["region_threshold"])]
        raw = " ".join(t for t, _ in kept)
        conf = min((c for _, c in kept), default=0.0)
        return {"raw": raw, "conf": conf, "segments": kept}

    def _read_fpo(self, crop):
        """fast-plate-ocr : le modèle lit directement la plaque recadrée (pas
        d'étape de détection de texte, donc pas de filtre de surface). La
        confiance globale reste c = min_i c_i (éq. III.02), sur les caractères lus."""
        pred = self.fpo.run(crop, return_confidence=True)[0]
        text = re.sub(r"[^A-Z0-9]", "", (pred.plate or "").upper())
        probs = [float(p) for p in (pred.char_probs if pred.char_probs is not None else [])][:len(text)]
        conf = min(probs) if probs and text else 0.0
        return {"raw": text, "conf": conf, "segments": [(text, conf)] if text else []}
