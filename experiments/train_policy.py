"""
Apprentissage hors ligne de la politique adaptative (sections III.6.3 et III.8.5).

Deux sous-ensembles disjoints, au niveau de l'image, distincts du jeu de test :
  • apprentissage : chaque action a est appliquée à chaque état rencontré et
    le gain observé δ_a = V0(s') − V0(s), calculé avec la vérité terrain y*,
    est enregistré (éq. III.31) ; on mesure aussi les coûts c_a et ĉ_a.
    → régression ridge w_a = (ΨᵀΨ + μI)⁻¹ Ψᵀ δ_a (éq. III.33)
  • calibration : on ajuste g_φ (régression logistique, éq. III.12) et on
    vérifie l'ECE (éq. III.42).

Usage :
  python experiments/train_policy.py --apprentissage eval/app/manifest.csv \
      --calibration eval/cal/manifest.csv --sortie models/politique.json --device cpu
Les manifestes ont le format produit par degrade.py (colonnes image, verite).
"""
import os
import time

import cv2
import numpy as np

from _common import base_parser, cfg_from_args, read_csv
from anpr_mas.actions import apply_action, ref_area_after
from anpr_mas.agents.ocr_agent import OCRAgent
from anpr_mas.agents.perception_agent import PerceptionAgent, crop
from anpr_mas.agents.validation_agent import ValidationAgent
from anpr_mas.config import p_star, resolve
from anpr_mas.decision import Calibrator, CostModel, GainModel, PolicyModels, ece, v0_true
from anpr_mas.state import PlateState, image_quality


class Explorer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.AD, self.AL, self.AV = PerceptionAgent(cfg), OCRAgent(cfg), ValidationAgent(cfg)
        self.actions = list(cfg["actions"])
        self.costs = CostModel()
        self.raw_costs = {a: [] for a in self.actions}

    def read_state(self, image, box, crop_img, score, counts, elapsed, ref_area=None):
        ref_area = ref_area or float(crop_img.shape[0] * crop_img.shape[1])
        r = self.AL.read(crop_img, ref_area=ref_area)
        chk = self.AV.check(r["raw"])
        return PlateState(text=chk["text"], conf=r["conf"], valid=chk["valid"],
                          quality=image_quality(crop_img), det_score=score, counts=dict(counts),
                          box=box, crop=crop_img, elapsed_ms=elapsed, ref_area=ref_area)

    def initial(self, image):
        t0 = time.perf_counter()
        det = self.AD.detect_best(image)
        if det is None:
            return None
        box, score = det
        return self.read_state(image, box, crop(image, box), score, {}, (time.perf_counter() - t0) * 1000)

    def step(self, image, s, a):
        t0 = time.perf_counter()
        box, c, score = apply_action(a, image, s, self.AD)
        counts = dict(s.counts)
        counts[a] = counts.get(a, 0) + 1
        s2 = self.read_state(image, box, c, score, counts, 0.0, ref_area=ref_area_after(a, s, box, c))
        ms = (time.perf_counter() - t0) * 1000
        s2.elapsed_ms = s.elapsed_ms + ms
        self.raw_costs[a].append(ms)
        return s2


def explore(ex, rows, base_dir, depth, gamma, budget):
    """Renvoie (données de gain par action, couples (ψ, exact) pour la calibration)."""
    gains = {a: ([], []) for a in ex.actions}
    calib = []
    for i, row in enumerate(rows):
        image = cv2.imread(os.path.join(base_dir, row["image"]))
        truth = row["verite"]
        s0 = ex.initial(image) if image is not None else None
        if s0 is None:
            continue
        frontier = [s0]
        calib.append((s0.features(ex.actions, budget), s0.text == truth))
        for _ in range(depth):
            nxt = []
            for s in frontier:
                v_s = v0_true(s.text == truth, gamma)
                for a in ex.actions:
                    if s.counts.get(a, 0) >= ex.cfg["n_max"]:
                        continue
                    s2 = ex.step(image, s, a)
                    gains[a][0].append(s.features(ex.actions, budget))
                    gains[a][1].append(v0_true(s2.text == truth, gamma) - v_s)
                    calib.append((s2.features(ex.actions, budget), s2.text == truth))
                    nxt.append(s2)
            frontier = nxt
        print(f"  [{i + 1}/{len(rows)}] {row['image']} : {s0.text!r} (vérité {truth!r})")
    return gains, calib


def main():
    p = base_parser("Apprentissage de la politique adaptative")
    p.add_argument("--apprentissage", required=True, help="manifeste du sous-ensemble d'apprentissage")
    p.add_argument("--calibration", required=True, help="manifeste du sous-ensemble de calibration")
    p.add_argument("--sortie", default="models/politique.json")
    p.add_argument("--profondeur", type=int, default=1,
                   help="nombre d'étapes explorées depuis l'état initial (1 ou 2)")
    p.add_argument("--mu", type=float, default=1.0, help="coefficient de régularisation ridge μ")
    args = p.parse_args()
    cfg = cfg_from_args(args)
    ex = Explorer(cfg)
    budget = cfg["budget_ms"]

    rows_app = read_csv(args.apprentissage)
    rows_cal = read_csv(args.calibration)
    if {r["image"] for r in rows_app} & {r["image"] for r in rows_cal}:
        print("[!] Attention : des images sont communes aux deux sous-ensembles (fuite de données).")

    print("Apprentissage des gains Δ̂_a …")
    gains, _ = explore(ex, rows_app, os.path.dirname(args.apprentissage), args.profondeur,
                       cfg["gamma"], budget)
    gm = GainModel().fit({a: (np.array(X), np.array(y)) for a, (X, y) in gains.items() if X}, mu=args.mu)

    print("Calibration de g_φ …")
    _, calib = explore(ex, rows_cal, os.path.dirname(args.calibration), args.profondeur,
                       cfg["gamma"], budget)
    X = np.array([c[0] for c in calib])
    y = np.array([float(c[1]) for c in calib])
    cal = Calibrator().fit(X, y)
    probs = [cal.predict(x) for x in X]

    for a, v in ex.raw_costs.items():
        for ms in v:
            ex.costs.observe(a, ms)

    meta = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "n_apprentissage": len(rows_app), "n_calibration": len(rows_cal),
        "n_exemples_gain": {a: len(X_) for a, (X_, _) in gains.items()},
        "gain_moyen_observe": {a: float(np.mean(y_)) if y_ else None for a, (_, y_) in gains.items()},
        "ece_calibration": ece(probs, y),
        "p_star": p_star(cfg), "kappa": cfg["kappa"], "gamma": cfg["gamma"],
        "actions": ex.actions, "profondeur": args.profondeur, "mu": args.mu,
    }
    models = PolicyModels(cal, gm, ex.costs, meta)
    out = resolve(args.sortie)
    models.save(out)
    print(f"\nPolitique enregistrée → {out}")
    print(f"ECE sur la calibration : {meta['ece_calibration']:.3f}")
    for a in ex.actions:
        print(f"  {a}: c = {ex.costs.mean(a):.0f} ms, ĉ95 = {ex.costs.p95(a):.0f} ms, "
              f"gain moyen observé = {meta['gain_moyen_observe'][a]}")


if __name__ == "__main__":
    main()
