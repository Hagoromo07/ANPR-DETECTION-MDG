"""
Latence et parallélisme spatial (H2) — sections III.4.3, III.8.2 et IV.5.3.

Pour m ∈ {1, 2, 4} Agents de Zone, on compare sur les mêmes scènes :
  • T_seq  : pipeline séquentiel sur l'image entière (éq. III.06)
  • T_zone : architecture multi-agent à m zones (éq. III.16)
et on rapporte moyenne, médiane, P95 et écart-type (ms), l'accélération
S = T̄_seq / T̄_zone, le rappel de détection à IoU ≥ 0,5 et le détail
t_part / détection / fusion / lecture (Proposition 2).

Scènes : pour m > 1, on assemble m images du jeu de test en mosaïque
(2 côte à côte, ou 2 × 2) afin que les plaques tombent dans des zones
différentes (scènes multizones). Avec --une-plaque, on garde une seule
image par scène (H2 ne prédit alors aucun gain).

Usage :
  python experiments/latency.py --manifest eval/conditions/manifest.csv \
      --condition normale --runs 48 --device cpu --sortie eval/latence
"""
import json
import os
import time

import cv2
import numpy as np

from _common import base_parser, cfg_from_args, read_csv, write_csv
from anpr_mas.agents.orchestrator_agent import OrchestratorAgent
from anpr_mas.agents.perception_agent import iou
from anpr_mas.sequential import SequentialPipeline
from stats import wilcoxon

TILE = 640


def load(base, row):
    img = cv2.imread(os.path.join(base, row["image"]))
    box = [float(v) for v in row["boite"].split(";")] if row.get("boite") else None
    h, w = img.shape[:2]
    sx, sy = TILE / w, TILE / h
    img = cv2.resize(img, (TILE, TILE))
    if box:
        box = (box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy)
    return img, box


def mosaic(items, m):
    """Assemble m images (2 côte à côte ou 2 × 2) et décale les boîtes de vérité."""
    if m == 1:
        return items[0][0], [items[0][1]]
    cols, rows_ = (2, 1) if m == 2 else (2, 2)
    canvas = np.zeros((rows_ * TILE, cols * TILE, 3), np.uint8)
    boxes = []
    for k, (img, box) in enumerate(items[:m]):
        r, c = divmod(k, cols)
        canvas[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE] = img
        if box:
            boxes.append((box[0] + c * TILE, box[1] + r * TILE, box[2] + c * TILE, box[3] + r * TILE))
    return canvas, boxes


def recall(pred, truth):
    if not truth:
        return float("nan")
    used, hit = set(), 0
    for t in truth:
        best = max(((iou(p, t), j) for j, p in enumerate(pred) if j not in used), default=(0, None))
        if best[0] >= 0.5:
            used.add(best[1])
            hit += 1
    return hit / len(truth)


def describe(v):
    v = np.asarray(v, float)
    return {"moyenne": float(v.mean()), "mediane": float(np.median(v)),
            "p95": float(np.quantile(v, 0.95)), "ecart_type": float(v.std(ddof=1)) if len(v) > 1 else 0.0}


def main():
    p = base_parser("Latence : pipeline séquentiel vs Agents de Zone")
    p.add_argument("--manifest", required=True)
    p.add_argument("--condition", default="normale")
    p.add_argument("--zones", default="1,2,4")
    p.add_argument("--runs", type=int, default=48, help="exécutions mesurées par configuration")
    p.add_argument("--strategie", default="adaptatif")
    p.add_argument("--une-plaque", action="store_true", help="scènes à une seule plaque")
    p.add_argument("--sortie", default="eval/latence")
    args = p.parse_args()
    base = os.path.dirname(os.path.abspath(args.manifest))
    rows = [r for r in read_csv(args.manifest) if r["condition"] == args.condition]
    items = [load(base, r) for r in rows]
    if not items:
        raise SystemExit("Aucune image pour cette condition.")

    report, detail = {}, []
    for m in (int(x) for x in args.zones.split(",")):
        k = 1 if args.une_plaque else m
        cfg = cfg_from_args(args, zones=m)
        seq = SequentialPipeline(cfg)
        orch = OrchestratorAgent(cfg, detector=seq.D.model, reader=seq.O.reader) if m == 1 \
            else OrchestratorAgent(cfg)
        scenes = [mosaic([items[(i * k + j) % len(items)] for j in range(k)], k if k > 1 else 1)
                  for i in range(args.runs)]
        orch.process(scenes[0][0], strategy=args.strategie, store_ambiguous=False)   # préchauffage
        seq.process(scenes[0][0])
        t_seq, t_mas, r_seq, r_mas, parts = [], [], [], [], []
        for i, (img, truth) in enumerate(scenes):
            t0 = time.perf_counter()
            o_seq = seq.process(img)
            t_seq.append((time.perf_counter() - t0) * 1000)
            t0 = time.perf_counter()
            o_mas = orch.process(img, strategy=args.strategie, store_ambiguous=False)
            t_mas.append((time.perf_counter() - t0) * 1000)
            r_seq.append(recall([r["box"] for r in o_seq["results"]], truth))
            r_mas.append(recall([b for b, _ in o_mas["detections"]], truth))
            parts.append(o_mas["timings_ms"])
            detail.append({"zones": m, "run": i, "seq_ms": round(t_seq[-1], 1), "mas_ms": round(t_mas[-1], 1),
                           "rappel_seq": r_seq[-1], "rappel_mas": r_mas[-1], **{f"mas_{a}_ms": round(b, 1)
                                                                                 for a, b in o_mas["timings_ms"].items()}})
            print(f"  m={m} run {i + 1}/{args.runs} : seq {t_seq[-1]:.0f} ms | multi-agent {t_mas[-1]:.0f} ms")
        orch.close()
        report[m] = {
            "plaques_par_scene": k,
            "sequentiel": describe(t_seq), "multi_agent": describe(t_mas),
            "acceleration_S": float(np.mean(t_seq) / np.mean(t_mas)),
            "ecart_pct": float(100 * (np.mean(t_mas) - np.mean(t_seq)) / np.mean(t_seq)),
            "wilcoxon": wilcoxon(t_mas, t_seq),
            "rappel_seq": float(np.nanmean(r_seq)), "rappel_mas": float(np.nanmean(r_mas)),
            "detail_moyen_ms": {a: float(np.mean([pt[a] for pt in parts])) for a in parts[0]},
        }

    os.makedirs(args.sortie, exist_ok=True)
    write_csv(os.path.join(args.sortie, "latence_detail.csv"), detail)
    with open(os.path.join(args.sortie, "latence.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    lines = ["# Latence (Tableau IV.10)\n", "| Mode | Séquentiel (moy. / méd. / P95) | Multi-agent (moy. / méd. / P95) "
             "| Écart | S | Wilcoxon p | Rappel séq. / MA |", "|---|---|---|---|---|---|---|"]
    for m, r in report.items():
        a, b = r["sequentiel"], r["multi_agent"]
        lines.append(f"| {m} zone(s), {r['plaques_par_scene']} plaque(s) | {a['moyenne']:.0f} / {a['mediane']:.0f} / {a['p95']:.0f} ms "
                     f"| {b['moyenne']:.0f} / {b['mediane']:.0f} / {b['p95']:.0f} ms | {r['ecart_pct']:+.1f} % | "
                     f"{r['acceleration_S']:.2f} | {r['wilcoxon']['p']:.4f} | {r['rappel_seq']:.2f} / {r['rappel_mas']:.2f} |")
    with open(os.path.join(args.sortie, "latence.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
