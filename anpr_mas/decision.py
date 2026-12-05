"""
Modèles de décision de la boucle de correction (sections III.5 et III.6).

  • Utilité terminale U et valeur V0 (éq. III.22 à III.24)
  • Probabilité calibrée p_t = g_φ(s_t), régression logistique (éq. III.12)
  • Gain attendu Δ̂_a(s) = w_aᵀ ψ(s), régression ridge (éq. III.32-III.33)
  • Coûts c_a (moyenne) et ĉ_a (quantile 95 %) de chaque action (éq. III.20)
  • Erreur de calibration attendue ECE (éq. III.42)

Les paramètres appris hors ligne (experiments/train_policy.py) sont
enregistrés dans un fichier JSON. Tant qu'il n'existe pas, des valeurs a
priori sont utilisées : elles permettent de faire tourner le système, mais
ne remplacent pas l'apprentissage décrit en III.6.3.
"""
import json
import os
from collections import defaultdict, deque

import numpy as np


# ── Utilité (III.5.4) ──────────────────────────────────────────────────────
def u_stop(p, kappa):
    """U_stop(p) = p − κ(1 − p) = (1 + κ)p − κ (éq. III.23)."""
    return (1.0 + kappa) * p - kappa


def v0(p, kappa, gamma):
    """V0(s) = max{U_stop(p), U_∅ = −γ} (éq. III.24)."""
    return max(u_stop(p, kappa), -gamma)


def v0_true(correct, gamma):
    """V0 évaluée avec la vérité terrain y* (III.6.3) : on accepte une lecture
    juste (+1) et on s'abstient sur une lecture fausse (−γ)."""
    return 1.0 if correct else -gamma


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


# ── Calibration g_φ (III.3.3) ──────────────────────────────────────────────
class Calibrator:
    def __init__(self, phi=None):
        self.phi = None if phi is None else np.asarray(phi, dtype=float)

    @property
    def fitted(self):
        return self.phi is not None

    def fit(self, X, y, l2=1e-2, iters=50):
        """Régression logistique par Newton-Raphson (IRLS) avec pénalité L2."""
        X, y = np.asarray(X, float), np.asarray(y, float)
        phi = np.zeros(X.shape[1])
        for _ in range(iters):
            p = sigmoid(X @ phi)
            grad = X.T @ (p - y) + l2 * phi
            H = X.T @ (X * (p * (1 - p))[:, None]) + l2 * np.eye(X.shape[1])
            step = np.linalg.solve(H, grad)
            phi -= step
            if np.abs(step).max() < 1e-6:
                break
        self.phi = phi
        return self

    def predict(self, psi, conf=None, valid=None):
        if self.fitted and len(psi) == len(self.phi):
            return float(sigmoid(psi @ self.phi))
        # A priori (sans calibration apprise) : EasyOCR donne des confiances
        # basses même pour des lectures justes ; une lecture conforme au
        # format malgache est un indice fort. Format valide : 0,5 + 0,5·c
        # (acceptée dès c ≥ 0,4 avec p* = 0,70) ; sinon : 0,5·c.
        # À remplacer par g_φ appris (experiments/train_policy.py).
        return float(0.5 + 0.5 * conf if valid else 0.5 * conf)


def ece(probs, correct, n_bins=10):
    """ECE = Σ_m |B_m|/N · |acc(B_m) − conf(B_m)| (éq. III.42)."""
    probs, correct = np.asarray(probs, float), np.asarray(correct, float)
    if len(probs) == 0:
        return float("nan")
    bins = np.minimum((probs * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.sum() / len(probs) * abs(correct[m].mean() - probs[m].mean())
    return float(total)


# ── Gain attendu Δ̂_a (III.6.3) ─────────────────────────────────────────────
class GainModel:
    """Une régression ridge par action : w_a = (Ψᵀ Ψ + μI)⁻¹ Ψᵀ δ_a."""

    def __init__(self, weights=None, inv_gram=None):
        self.w = {a: np.asarray(v, float) for a, v in (weights or {}).items()}
        self.inv_gram = {a: np.asarray(v, float) for a, v in (inv_gram or {}).items()}

    def fit(self, data, mu=1.0):
        """data : {action: (Ψ_a, δ_a)}."""
        for a, (Psi, delta) in data.items():
            Psi, delta = np.asarray(Psi, float), np.asarray(delta, float)
            A = Psi.T @ Psi + mu * np.eye(Psi.shape[1])
            inv = np.linalg.inv(A)
            self.w[a] = inv @ Psi.T @ delta
            self.inv_gram[a] = inv
        return self

    def predict(self, a, psi, state=None, p=None, beta=0.0):
        if a in self.w and len(self.w[a]) == len(psi):
            g = float(self.w[a] @ psi)
            if beta > 0 and a in self.inv_gram:          # variante UCB (éq. III.34)
                g += beta * float(np.sqrt(max(psi @ self.inv_gram[a] @ psi, 0.0)))
            return g
        return prior_gain(a, state, p)


def prior_gain(a, s, p):
    """Gain a priori, utilisé seulement sans modèle appris : il croît avec
    l'incertitude (1 − p) et avec le défaut d'image que l'action vise."""
    if s is None or p is None:
        return 0.0
    q, u = s.quality or {}, 0.3 * (1.0 - p)
    factor = {
        "a1": 1.0 if q.get("contrast", 99) < 40 else 0.4,            # contraste faible
        "a2": min(abs(q.get("tilt", 0.0)) / 15.0, 1.0),                # plaque inclinée
        "a3": 1.0 if q.get("height", 99) < 40 else 0.3,              # plaque petite
        "a4": 1.0 if len(s.text) < 6 else 0.5,                       # caractères manquants
        "a5": 1.0 - s.det_score,                                     # détection peu sûre
    }.get(a, 0.0)
    return u * factor


# ── Coûts c_a et ĉ_a (III.5.3) ─────────────────────────────────────────────
DEFAULT_COSTS_MS = {"a1": 250.0, "a2": 280.0, "a3": 400.0, "a4": 300.0, "a5": 700.0}


class CostModel:
    def __init__(self, means=None, q95=None, window=200):
        self.means = dict(DEFAULT_COSTS_MS, **(means or {}))
        self.q95 = dict({a: 1.5 * v for a, v in self.means.items()}, **(q95 or {}))
        self.obs = defaultdict(lambda: deque(maxlen=window))

    def observe(self, a, ms):
        """Mise à jour en ligne à partir des temps mesurés."""
        self.obs[a].append(ms)
        if len(self.obs[a]) >= 5:
            arr = np.array(self.obs[a])
            self.means[a] = float(arr.mean())
            self.q95[a] = float(np.quantile(arr, 0.95))

    def mean(self, a):
        return self.means.get(a, 500.0)

    def p95(self, a):
        return self.q95.get(a, 1.5 * self.mean(a))


# ── Persistance ────────────────────────────────────────────────────────────
class PolicyModels:
    def __init__(self, calibrator=None, gains=None, costs=None, meta=None):
        self.calibrator = calibrator or Calibrator()
        self.gains = gains or GainModel()
        self.costs = costs or CostModel()
        self.meta = meta or {}

    @property
    def trained(self):
        return self.calibrator.fitted and bool(self.gains.w)

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump({
                "phi": None if self.calibrator.phi is None else self.calibrator.phi.tolist(),
                "w": {a: v.tolist() for a, v in self.gains.w.items()},
                "inv_gram": {a: v.tolist() for a, v in self.gains.inv_gram.items()},
                "cost_mean": self.costs.means,
                "cost_q95": self.costs.q95,
                "meta": self.meta,
            }, f, indent=2)

    @classmethod
    def load(cls, path):
        if not path or not os.path.isfile(path):
            return cls()
        with open(path) as f:
            d = json.load(f)
        return cls(Calibrator(d.get("phi")),
                   GainModel(d.get("w"), d.get("inv_gram")),
                   CostModel(d.get("cost_mean"), d.get("cost_q95")),
                   d.get("meta"))
