"""
Agent de Correction A_C (Tableau III.2) : boucle de correction locale.

Implémente l'algorithme du Tableau III.4 :

  1. (b̂, s_D) ← A_D.détecter(I)                      DET
  2. (ŷ0, c0) ← A_L.lire(R(I, b̂))                    LECT
  3-4. s0, p0 = g_φ(s0), meilleur ← (ŷ0, p0)
  5-15. tant que t < T_max :
        S1 p_t ≥ p_hi                       → arrêt
        adm = {a : τ_t + ĉ_a ≤ Λ, n_a < n_max}
        S2 adm = ∅                          → arrêt
        a* = argmax r_a = Δ̂_a / c_a
        S3 Δ̂_a*(s_t) ≤ ε                     → arrêt
        appliquer a* (CORR ou REQ_DET), observer (ŷ', c'), mettre à jour s, p
        conserver la meilleure lecture
  16. sortie = meilleur.ŷ si meilleur.p ≥ p*, sinon ⊥ (abstention)

Stratégies (Tableau III.5) :
  "aucune"     pipeline sans boucle (point de départ f_seq)
  "adaptatif"  π_ad : indice gain/coût (III.6)
  "fixe"       π_fix : a1, a2, … dans l'ordre jusqu'à la validité du format
  "aleatoire"  π_rand : action admissible tirée uniformément, mêmes règles d'arrêt
  "tout"       π_tout : toutes les corrections, meilleure lecture conservée
"""
import random
import time

from anpr_mas.actions import CORR_ACTIONS, apply_action, ref_area_after
from anpr_mas.agents.message_protocol import CORR, DET, LECT, REQ_DET, VAL, Conversation
from anpr_mas.agents.perception_agent import crop as crop_box
from anpr_mas.agents.validation_agent import ABSTENTION
from anpr_mas.decision import v0
from anpr_mas.state import PlateState, image_quality

STRATEGIES = ("aucune", "adaptatif", "fixe", "aleatoire", "tout")


class CorrectionAgent:
    name = "A_C"

    def __init__(self, cfg, models, perception, ocr, validation, seed=None):
        self.cfg, self.models = cfg, models
        self.AD, self.AL, self.AV = perception, ocr, validation
        self.actions = list(cfg["actions"])
        self.rng = random.Random(cfg["seed"] if seed is None else seed)

    # ── Lecture + mise à jour de l'état ────────────────────────────────────
    def _read(self, conv, crop, box, det_score, counts, t0, extra_ms, ref_area=None):
        if not ref_area:
            ref_area = float(crop.shape[0] * crop.shape[1]) if crop is not None and crop.size else 0.0
        r = self.AL.read(crop, ref_area=ref_area)
        chk = self.AV.check(r["raw"])
        s = PlateState(text=chk["text"], conf=r["conf"], valid=chk["valid"],
                       quality=image_quality(crop), det_score=det_score,
                       counts=dict(counts), box=box, crop=crop, ref_area=ref_area,
                       elapsed_ms=(time.perf_counter() - t0) * 1000 + extra_ms)
        conv.send(LECT, self.AL.name, self.name, text=s.text, conf=s.conf, valid=s.valid)
        return s, chk

    def _p(self, s):
        psi = s.features(self.actions, self.cfg["budget_ms"])
        return self.models.calibrator.predict(psi, conf=s.conf, valid=s.valid)

    def _admissible(self, s):
        """𝒜_adm(s_t) = {a : τ_t + ĉ_a ≤ Λ ∧ n_a,t < n_max} (éq. III.29)."""
        return [a for a in self.actions
                if s.elapsed_ms + self.models.costs.p95(a) <= self.cfg["budget_ms"]
                and s.counts.get(a, 0) < self.cfg["n_max"]]

    def _gain(self, a, s, p):
        psi = s.features(self.actions, self.cfg["budget_ms"])
        return self.models.gains.predict(a, psi, state=s, p=p, beta=self.cfg["ucb_beta"])

    # ── Choix de l'action selon la stratégie ───────────────────────────────
    def _choose(self, strategy, s, p, adm, t):
        """Renvoie (action, raison d'arrêt). Une action None signifie l'arrêt."""
        if strategy == "adaptatif":
            if p >= self.cfg["p_hi"]:
                return None, "S1"
            if not adm:
                return None, "S2"
            gains = {a: self._gain(a, s, p) for a in adm}
            best = max(adm, key=lambda a: gains[a] / max(self.models.costs.mean(a), 1e-6))
            if gains[best] <= self.cfg["epsilon"]:
                return None, "S3"
            return best, None
        if strategy == "fixe":
            if s.valid:
                return None, "format valide"
            return (adm[0], None) if adm else (None, "S2")
        if strategy == "aleatoire":
            if p >= self.cfg["p_hi"]:
                return None, "S1"
            return (self.rng.choice(adm), None) if adm else (None, "S2")
        if strategy == "tout":
            return (adm[0], None) if adm else (None, "S2")
        return None, "aucune correction"

    # ── Boucle complète pour une plaque ────────────────────────────────────
    def run(self, image, box, det_score, strategy="adaptatif", det_ms=0.0):
        if strategy not in STRATEGIES:
            raise ValueError(f"Stratégie inconnue : {strategy}")
        t0 = time.perf_counter()
        conv = Conversation()
        conv.send(DET, self.AD.name, self.AL.name, box=box, score=det_score)

        counts = {}
        s, chk = self._read(conv, crop_box(image, box), box, det_score, counts, t0, det_ms)
        p = self._p(s)
        best = {"text": s.text, "p": p, "conf": s.conf, "ambiguous": chk["ambiguous"], "box": box}
        initial = {"text": s.text, "conf": s.conf, "valid": s.valid, "p": p}
        history = [{"action": None, "text": s.text, "conf": s.conf, "p": p, "valid": s.valid}]
        applied, stop_reason = [], None
        # π_tout applique toutes les corrections : sa limite est le budget, pas T_max
        t_max = len(self.actions) * self.cfg["n_max"] if strategy == "tout" else self.cfg["T_max"]

        for t in range(t_max):
            adm = self._admissible(s)
            a, stop_reason = self._choose(strategy, s, p, adm, t)
            if a is None:
                break
            if a in CORR_ACTIONS:
                conv.send(CORR, self.name, self.AL.name, action=a)
            else:
                conv.send(REQ_DET, self.name, self.AD.name, action=a)
            ta = time.perf_counter()
            new_box, new_crop, new_score = apply_action(a, image, s, self.AD)
            if a not in CORR_ACTIONS:
                conv.send(DET, self.AD.name, self.AL.name, box=new_box, score=new_score)
            counts[a] = counts.get(a, 0) + 1
            ref = ref_area_after(a, s, new_box, new_crop)
            s, chk = self._read(conv, new_crop, new_box, new_score, counts, t0, det_ms, ref_area=ref)
            self.models.costs.observe(a, (time.perf_counter() - ta) * 1000)
            p = self._p(s)
            applied.append(a)
            history.append({"action": a, "text": s.text, "conf": s.conf, "p": p, "valid": s.valid})
            if p > best["p"]:                                    # meilleure lecture conservée (III.7.2)
                best = {"text": s.text, "p": p, "conf": s.conf, "ambiguous": chk["ambiguous"], "box": new_box}
        else:
            stop_reason = "S4"

        if strategy == "aucune":
            output, status = s.text, self.AV.verdict_seq(s.text, s.valid, s.conf)
        else:
            output, status = self.AV.final(best["text"], best["p"], best["ambiguous"])
        conv.send(VAL, self.AV.name, "orchestrateur", output=output, status=status)

        return {
            "strategy": strategy,
            "output": output,                 # None = abstention (⊥)
            "status": status,
            "best_text": best["text"],
            "best_p": best["p"],
            "best_conf": best["conf"],
            "box": best["box"],
            "det_score": det_score,
            "initial": initial,
            "n_corrections": len(applied),
            "actions": applied,
            "stop": stop_reason,
            "history": history,
            "value_v0": v0(best["p"], self.cfg["kappa"], self.cfg["gamma"]),
            "latency_ms": (time.perf_counter() - t0) * 1000 + det_ms,
            "messages": conv.summary(),
            "abstention": status == ABSTENTION,
        }
