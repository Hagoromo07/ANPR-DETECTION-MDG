"""
Agent Mémoire (Tableau A3.1) : journalise les cas ambigus — abstentions et
lectures « incertaines » (paire W/H) — en JSON, en vue d'une revue humaine.
"""
import json
import os
import time

import cv2

from anpr_mas.agents.validation_agent import ABSTENTION, INCERTAIN
from anpr_mas.config import resolve


class MemoryAgent:
    name = "A_M"

    def __init__(self, cfg):
        self.dir = resolve(cfg["memory_dir"])
        self.path = os.path.join(self.dir, "ambigus.jsonl")

    def should_store(self, result):
        return result["status"] in (ABSTENTION, INCERTAIN)

    def store(self, result, source=None, image=None):
        os.makedirs(self.dir, exist_ok=True)
        entry = {
            "horodatage": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "source": source,
            "statut": result["status"],
            "meilleure_lecture": result["best_text"],
            "p": round(result["best_p"], 4),
            "boite": [round(v, 1) for v in result["box"]],
            "actions": result["actions"],
            "historique": result["history"],
        }
        if image is not None:
            x1, y1, x2, y2 = (int(v) for v in result["box"])
            name = f"cas_{int(time.time() * 1000)}.jpg"
            cv2.imwrite(os.path.join(self.dir, name), image[y1:y2, x1:x2])
            entry["recadrage"] = name
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
