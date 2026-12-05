"""
Agent Orchestrateur (Tableau A3.1) : partitionne l'image, répartit le
travail entre les Agents de Zone, fusionne les détections, centralise les
résultats, élimine les doublons et transmet les cas ambigus à l'Agent Mémoire.

Latence de l'architecture à zones (éq. III.16) :
    T_zone = t_part + max_j θ_j + t_fus
Le détail (t_part, détection, fusion, lecture) est renvoyé avec chaque
résultat pour vérifier la condition de gain de la Proposition 2.
"""
import multiprocessing as mp
import time

from anpr_mas import zones as Z
from anpr_mas.agents.memory_agent import MemoryAgent
from anpr_mas.agents.zone_agent import ZoneAgent, _worker_detect, _worker_init, _worker_read
from anpr_mas.metrics import levenshtein


class OrchestratorAgent:
    name = "A_O"

    def __init__(self, cfg, detector=None, reader=None, models=None):
        self.cfg = cfg
        self.m = int(cfg["zones"])
        Z.grid_for(self.m)
        self.memory = MemoryAgent(cfg)
        self.recent = []                    # (texte, instant) pour le dédoublonnage
        self.stats = {"images": 0, "plaques": 0, "acceptees": 0, "abstentions": 0,
                      "incertaines": 0, "doublons": 0, "corrections": 0}
        self.pool = None
        if self.m == 1:
            self.local = ZoneAgent(cfg, 0, detector, reader, models)
        else:
            ctx = mp.get_context("spawn")
            self.pool = ctx.Pool(processes=self.m, initializer=_worker_init, initargs=(cfg,))

    def _map(self, fn, tasks):
        if self.pool is not None:
            return self.pool.map(fn, tasks)
        out = []
        for t in tasks:
            if fn is _worker_detect:
                out.append(self.local.detect(*t))
            else:
                out.append(self.local.read(*t))
        return out

    def process(self, image, strategy="adaptatif", source=None, store_ambiguous=True):
        t0 = time.perf_counter()
        h, w = image.shape[:2]
        zones = Z.partition(w, h, self.m, self.cfg["overlap"])
        crops = [(image[z[1]:z[3], z[0]:z[2]], (z[0], z[1])) for z in zones]
        t_part = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        det_out = self._map(_worker_detect, crops)               # détection par zone, en parallèle
        t_det = (time.perf_counter() - t1) * 1000
        det_ms = max((ms for _, ms in det_out), default=0.0)

        t2 = time.perf_counter()
        all_dets = [d for dets, _ in det_out for d in dets]
        fused = Z.fuse(all_dets, self.cfg["fusion_iou"]) if self.m > 1 else all_dets
        t_fus = (time.perf_counter() - t2) * 1000

        t3 = time.perf_counter()
        tasks = []
        for box, score in fused:                                 # une seule lecture par boîte fusionnée
            j = Z.owner_zone(zones, box)
            zone_img, offset = crops[j]
            tasks.append((zone_img, offset, box, score, strategy, det_ms))
        results = self._map(_worker_read, tasks) if tasks else []
        t_read = (time.perf_counter() - t3) * 1000

        now = time.time()
        for r in results:
            r["doublon"] = self._is_duplicate(r.get("output"), now)
            self._count(r)
            if store_ambiguous and self.memory.should_store(r):
                self.memory.store(r, source=source, image=image)
        self.stats["images"] += 1

        return {"results": results, "zones": zones, "source": source, "detections": fused,
                "latency_ms": (time.perf_counter() - t0) * 1000,
                "timings_ms": {"partition": t_part, "detection": t_det,
                               "fusion": t_fus, "lecture": t_read}}

    def _is_duplicate(self, text, now):
        """Deux lectures à au plus 1 caractère près dans une fenêtre de 2 s sont fusionnées."""
        if not text:
            return False
        win = self.cfg["dedup_window_s"]
        self.recent = [(t, ts) for t, ts in self.recent if now - ts <= win]
        dup = any(levenshtein(text, t) <= self.cfg["dedup_max_dist"] for t, _ in self.recent)
        self.recent.append((text, now))
        return dup

    def _count(self, r):
        s = self.stats
        s["plaques"] += 1
        s["corrections"] += r["n_corrections"]
        s["doublons"] += int(r["doublon"])
        s["acceptees"] += int(r["status"] == "accepté")
        s["abstentions"] += int(r["status"] == "abstention")
        s["incertaines"] += int(r["status"] == "incertain")

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
