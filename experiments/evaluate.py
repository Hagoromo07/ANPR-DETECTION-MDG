"""
Évaluation appariée des stratégies sur le jeu de test (sections IV.2.5 et III.8.3).

Toutes les configurations traitent exactement les mêmes images, dans le
même ordre, avec les mêmes poids et les mêmes réglages d'EasyOCR.

  sequentiel   pipeline f_seq (III.2), point de départ
  adaptatif    π_ad, politique adaptative (III.6)
  fixe         π_fix, séquence fixe
  aleatoire    π_rand, sélection aléatoire sous le même budget
  tout         π_tout, toutes les corrections (borne haute)

Usage :
  python experiments/evaluate.py --manifest eval/conditions/manifest.csv \
      --sortie eval/resultats.csv --device cpu
Sortie : une ligne par image et par condition (identifiant, condition,
vérité, lecture, statut, confiance, p, itérations, actions, latence), au
format attendu par experiments/stats.py.
"""
import os

import cv2

from _common import base_parser, cfg_from_args, main_result, read_csv, write_csv
from anpr_mas.agents.orchestrator_agent import OrchestratorAgent
from anpr_mas.sequential import SequentialPipeline

STRATS = ["sequentiel", "adaptatif", "fixe", "aleatoire", "tout"]


def main():
    p = base_parser("Évaluation appariée des stratégies")
    p.add_argument("--manifest", required=True)
    p.add_argument("--sortie", default="eval/resultats.csv")
    p.add_argument("--strategies", default=",".join(STRATS))
    args = p.parse_args()
    cfg = cfg_from_args(args, zones=1)
    strategies = args.strategies.split(",")
    rows = read_csv(args.manifest)
    base = os.path.dirname(os.path.abspath(args.manifest))

    seq = SequentialPipeline(cfg)
    orch = OrchestratorAgent(cfg, detector=seq.D.model, reader=seq.O.reader)   # mêmes modèles
    print(f"Politique apprise : {'oui' if orch.local.models.trained else 'NON (valeurs a priori)'}")

    out = []
    for i, row in enumerate(rows):
        image = cv2.imread(os.path.join(base, row["image"]))
        rec = {"id": row["id"], "condition": row["condition"], "verite": row["verite"]}
        for st in strategies:
            if image is None:
                res, lat = None, 0.0
            elif st == "sequentiel":
                o = seq.process(image)
                res, lat = main_result(o["results"]), o["latency_ms"]
            else:
                o = orch.process(image, strategy=st, source=row["image"], store_ambiguous=(st == "adaptatif"))
                res, lat = main_result(o["results"]), o["latency_ms"]
            lecture = (res["output"] or "") if res else ""
            rec.update({
                f"{st}_lecture": lecture,
                f"{st}_statut": res["status"] if res else "non détectée",
                f"{st}_exact": int(bool(lecture) and lecture == row["verite"]),
                f"{st}_conf": round(res["best_conf"], 4) if res else "",
                f"{st}_p": round(res["best_p"], 4) if res else "",
                f"{st}_meilleure": res["best_text"] if res else "",
                f"{st}_iterations": res["n_corrections"] if res else 0,
                f"{st}_actions": "+".join(res["actions"]) if res else "",
                f"{st}_latence_ms": round(lat, 1),
            })
        out.append(rec)
        summary = " | ".join(f"{s}={rec[f'{s}_lecture'] or '⊥'}" for s in strategies)
        print(f"[{i + 1}/{len(rows)}] {row['id']} {row['condition']:<18} vérité={row['verite']} | {summary}")

    orch.close()
    write_csv(args.sortie, out)
    print(f"\n{len(out)} lectures → {args.sortie}")
    for st in strategies:
        acc = sum(r[f"{st}_exact"] for r in out) / max(len(out), 1)
        print(f"  {st:<11} exactitude = {acc:.1%}")


if __name__ == "__main__":
    main()
