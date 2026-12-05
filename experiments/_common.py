"""Outils partagés par les scripts d'expérimentation du chapitre IV."""
import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from anpr_mas.config import load_config  # noqa: E402

CONDITIONS = ["normale", "occlusion_20", "occlusion_40", "occlusion_60",
              "faible_luminosite", "angle_defavorable"]


def base_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--weights", help="poids YOLO (défaut : config, models/bestA_openvino_model)")
    p.add_argument("--device", help="cpu, mps, 0… (le ch. IV mesure sur processeur seul : cpu)")
    p.add_argument("--policy", dest="policy_file", help="fichier de la politique apprise (JSON)")
    p.add_argument("--budget", dest="budget_ms", type=float, help="budget de latence Λ (ms)")
    p.add_argument("--seed", type=int)
    return p


def cfg_from_args(args, **extra):
    keys = ("weights", "device", "policy_file", "budget_ms", "seed")
    over = {k: getattr(args, k, None) for k in keys}
    over.update(extra)
    return load_config(over)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main_result(results):
    """Résultat de la plaque principale : boîte de score de détection maximal (éq. III.01)."""
    return max(results, key=lambda r: r["det_score"]) if results else None
