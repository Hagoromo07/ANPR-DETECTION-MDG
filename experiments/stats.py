"""
Métriques et tests statistiques (sections I.7, III.8.1 et III.8.4).

Lit le CSV produit par evaluate.py et écrit un rapport Markdown + JSON :

  • Acc, Abs, Err, risque sélectif RS, CER (éq. III.38 à III.40)
  • taux de reconnaissance exacte par condition avec IC de Wilson à 95 % (Tableau IV.7)
  • taux de récupération d'erreurs TRÉ et régressions Dég (éq. I.03, III.41)
  • nombre moyen d'itérations N̄_it (éq. I.04) et latences (moyenne, médiane, P95)
  • ECE de la probabilité calibrée (éq. III.42)
  • H1 : IC bootstrap à 95 % de Acc(π_ad) − Acc(π_fix) (rééchantillonnage par plaque)
         et test de Wilcoxon apparié sur le nombre d'itérations
  • H3 : test de McNemar π_ad vs π_rand, Dég borné par Clopper-Pearson
  • McNemar exact (éq. I.05) et avec correction de continuité (éq. III.43),
    correction de Holm-Bonferroni sur la famille de tests
  • répartition des erreurs résiduelles (Tableau IV.8)

Usage : python experiments/stats.py --resultats eval/resultats.csv --sortie eval/rapport
"""
import argparse
import json
import math
import os

import numpy as np

from _common import CONDITIONS, read_csv
from anpr_mas.decision import ece
from anpr_mas.metrics import levenshtein

Z95 = 1.959963984540054


# ── Intervalles et tests ───────────────────────────────────────────────────
def wilson(k, n, z=Z95):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def binom_cdf(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, k + 1))


def clopper_pearson(k, n, alpha=0.05):
    """IC exact de Clopper-Pearson (par dichotomie sur la loi binomiale)."""
    def solve(f, lo=0.0, hi=1.0):
        for _ in range(100):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return (lo + hi) / 2
    low = 0.0 if k == 0 else solve(lambda p: 1 - binom_cdf(k - 1, n, p) < alpha / 2)
    high = 1.0 if k == n else solve(lambda p: binom_cdf(k, n, p) > alpha / 2)
    return (low, high)


def mcnemar_exact(b, c):
    """p = min(1, 2 Σ_{k=0}^{min(b,c)} C(n,k) (1/2)^n), n = b + c (éq. I.05)."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def mcnemar_cc(b, c):
    """χ² = (|b − c| − 1)² / (b + c), χ² ~ χ²_1 sous H0 (éq. III.43)."""
    if b + c == 0:
        return 0.0, 1.0
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return chi2, math.erfc(math.sqrt(chi2 / 2))


def wilcoxon(x, y):
    """Test des rangs signés apparié (bilatéral). scipy si disponible, sinon
    approximation normale avec correction des ex æquo."""
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[d != 0]
    if len(d) == 0:
        return {"n": 0, "W": 0.0, "p": 1.0}
    try:
        from scipy.stats import wilcoxon as sw
        r = sw(d)
        return {"n": int(len(d)), "W": float(r.statistic), "p": float(r.pvalue)}
    except Exception:
        pass
    absd = np.abs(d)
    order = absd.argsort()
    ranks = np.empty(len(d))
    ranks[order] = np.arange(1, len(d) + 1)
    for v in np.unique(absd):                              # rangs moyens pour les ex æquo
        m = absd == v
        ranks[m] = ranks[m].mean()
    w_pos = ranks[d > 0].sum()
    n = len(d)
    mu = n * (n + 1) / 4
    _, counts = np.unique(absd, return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24 - (counts ** 3 - counts).sum() / 48
    z = (w_pos - mu) / math.sqrt(var) if var > 0 else 0.0
    return {"n": n, "W": float(min(w_pos, n * (n + 1) / 2 - w_pos)), "p": math.erfc(abs(z) / math.sqrt(2))}


def bootstrap_diff(rows, a, b, n_boot=10000, seed=42):
    """IC bootstrap à 95 % de Acc(a) − Acc(b), en rééchantillonnant les plaques
    (les lectures d'une même plaque ne sont pas indépendantes)."""
    ids = sorted({r["id"] for r in rows})
    by_id = {i: [r for r in rows if r["id"] == i] for i in ids}
    diffs_per_id = {i: (sum(int(r[f"{a}_exact"]) - int(r[f"{b}_exact"]) for r in g), len(g))
                    for i, g in by_id.items()}
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        pick = rng.choice(ids, size=len(ids), replace=True)
        num = sum(diffs_per_id[i][0] for i in pick)
        den = sum(diffs_per_id[i][1] for i in pick)
        stats.append(num / den)
    obs = sum(v[0] for v in diffs_per_id.values()) / sum(v[1] for v in diffs_per_id.values())
    return obs, float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))


def holm(pvals):
    """Correction de Holm-Bonferroni : renvoie les p-valeurs ajustées."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


# ── Métriques de lecture ───────────────────────────────────────────────────
def reading_metrics(rows, s):
    n = len(rows)
    out = [r[f"{s}_lecture"] for r in rows]
    truth = [r["verite"] for r in rows]
    acc = sum(int(r[f"{s}_exact"]) for r in rows)
    abst = sum(1 for o in out if not o)
    err = n - acc - abst
    delivered = [(o, t) for o, t in zip(out, truth) if o]
    cer = (sum(levenshtein(o, t) for o, t in delivered) / max(sum(len(t) for _, t in delivered), 1)
           if delivered else float("nan"))
    lat = np.array([float(r[f"{s}_latence_ms"]) for r in rows])
    it = np.array([float(r[f"{s}_iterations"]) for r in rows])
    probs = [float(r[f"{s}_p"]) for r in rows if r[f"{s}_p"] != ""]
    corr = [r[f"{s}_meilleure"] == r["verite"] for r in rows if r[f"{s}_p"] != ""]
    return {
        "n": n, "exactes": acc, "Acc": acc / n, "Acc_IC95": wilson(acc, n),
        "Abs": abst / n, "Err": err / n, "RS": (err / n) / (1 - abst / n) if abst < n else float("nan"),
        "CER": cer, "N_it": float(it.mean()),
        "iterations_0_1_2+": [int((it == 0).sum()), int((it == 1).sum()), int((it >= 2).sum())],
        "latence_moy": float(lat.mean()), "latence_med": float(np.median(lat)),
        "latence_p95": float(np.quantile(lat, 0.95)), "latence_ET": float(lat.std(ddof=1)) if n > 1 else 0.0,
        "ECE": ece(probs, corr) if probs else float("nan"),
    }


def recovery(rows, s, ref="sequentiel"):
    wrong = [r for r in rows if not int(r[f"{ref}_exact"])]
    right = [r for r in rows if int(r[f"{ref}_exact"])]
    rec = sum(int(r[f"{s}_exact"]) for r in wrong)
    reg = sum(1 - int(r[f"{s}_exact"]) for r in right)
    return {"erreurs_initiales": len(wrong), "recuperees": rec,
            "TRE_recuperation": rec / len(wrong) if wrong else float("nan"),
            "regressions": reg, "Deg": reg / len(rows), "Deg_CP95": clopper_pearson(reg, len(rows))}


def discordant(rows, a, b):
    """b = justes pour a seulement, c = justes pour b seulement."""
    bb = sum(1 for r in rows if int(r[f"{a}_exact"]) and not int(r[f"{b}_exact"]))
    cc = sum(1 for r in rows if int(r[f"{b}_exact"]) and not int(r[f"{a}_exact"]))
    return bb, cc


def error_category(r, s):
    out, t = r[f"{s}_lecture"], r["verite"]
    if not out:
        return "lecture vide / abstention"
    if r["condition"] in ("occlusion_40", "occlusion_60"):
        return "plaque illisible (occlusion ≥ 40 %)"
    if len(out) == len(t) and 1 <= sum(a != b for a, b in zip(out, t)) <= 2:
        return "confusion de caractères (1 ou 2 substitutions)"
    return "caractères manquants ou ajoutés"


# ── Rapport ────────────────────────────────────────────────────────────────
def pct(x):
    return "—" if x != x else f"{100 * x:.1f} %"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--resultats", required=True)
    ap.add_argument("--sortie", default="eval/rapport")
    ap.add_argument("--delta", type=float, default=0.01, help="marge de non-infériorité δ_Acc (H1)")
    args = ap.parse_args()
    rows = read_csv(args.resultats)
    strategies = [s for s in ("sequentiel", "adaptatif", "fixe", "aleatoire", "tout") if f"{s}_exact" in rows[0]]
    conds = [c for c in CONDITIONS if any(r["condition"] == c for r in rows)]
    degraded = [r for r in rows if r["condition"] != "normale"]
    R = {"n_lectures": len(rows), "n_plaques": len({r["id"] for r in rows})}
    L = [f"# Rapport d'évaluation\n\n{len(rows)} lectures, {R['n_plaques']} plaques, "
         f"{len(conds)} conditions.\n"]

    # Métriques globales
    R["global"] = {s: reading_metrics(rows, s) for s in strategies}
    L.append("## Métriques globales\n\n| Stratégie | Exactes | Acc [IC 95 %] | Abs | Err | RS | CER | N̄_it | "
             "Latence moy. / méd. / P95 (ms) | ECE |\n|---|---|---|---|---|---|---|---|---|---|")
    for s, m in R["global"].items():
        lo, hi = m["Acc_IC95"]
        L.append(f"| {s} | {m['exactes']}/{m['n']} | {pct(m['Acc'])} [{pct(lo)} ; {pct(hi)}] | {pct(m['Abs'])} | "
                 f"{pct(m['Err'])} | {pct(m['RS'])} | {pct(m['CER'])} | {m['N_it']:.2f} | "
                 f"{m['latence_moy']:.0f} / {m['latence_med']:.0f} / {m['latence_p95']:.0f} | "
                 f"{m['ECE']:.3f} |")

    # Par condition (Tableau IV.7)
    R["par_condition"] = {}
    L.append("\n## Taux de reconnaissance exacte par condition (Tableau IV.7)\n\n| Condition | n | "
             + " | ".join(strategies) + " |\n|---|---|" + "---|" * len(strategies))
    for c in conds:
        sub = [r for r in rows if r["condition"] == c]
        cells, R["par_condition"][c] = [], {}
        for s in strategies:
            k = sum(int(r[f"{s}_exact"]) for r in sub)
            lo, hi = wilson(k, len(sub))
            R["par_condition"][c][s] = {"exactes": k, "taux": k / len(sub), "IC95": (lo, hi),
                                        "N_it": float(np.mean([float(r[f"{s}_iterations"]) for r in sub]))}
            cells.append(f"{pct(k / len(sub))} ({k}) [{pct(lo)} ; {pct(hi)}]")
        L.append(f"| {c} | {len(sub)} | " + " | ".join(cells) + " |")

    # Récupération et régressions
    if "sequentiel" in strategies:
        R["recuperation"] = {s: recovery(rows, s) for s in strategies if s != "sequentiel"}
        L.append("\n## Récupération d'erreurs et régressions (réf. : pipeline séquentiel)\n\n"
                 "| Stratégie | Erreurs initiales | Récupérées | TRÉ | Régressions | Dég [IC 95 % Clopper-Pearson] |"
                 "\n|---|---|---|---|---|---|")
        for s, m in R["recuperation"].items():
            lo, hi = m["Deg_CP95"]
            L.append(f"| {s} | {m['erreurs_initiales']} | {m['recuperees']} | {pct(m['TRE_recuperation'])} | "
                     f"{m['regressions']} | {pct(m['Deg'])} [{pct(lo)} ; {pct(hi)}] |")

    # Tests appariés
    tests = {}
    pairs = [("adaptatif", "sequentiel", rows, "tout"), ("adaptatif", "sequentiel", degraded, "dégradées"),
             ("adaptatif", "aleatoire", rows, "tout"), ("adaptatif", "fixe", rows, "tout")]
    L.append("\n## Tests de McNemar (exact et χ² avec correction de continuité)\n\n"
             "| Comparaison | Lectures | b | c | p exact | χ² | p (χ²) | p Holm |\n|---|---|---|---|---|---|---|---|")
    for a, b, sub, label in pairs:
        if a in strategies and b in strategies:
            bb, cc = discordant(sub, a, b)
            chi2, p_chi = mcnemar_cc(bb, cc)
            tests[f"{a} vs {b} ({label})"] = {"n": len(sub), "b": bb, "c": cc, "p_exact": mcnemar_exact(bb, cc),
                                               "chi2": chi2, "p_chi2": p_chi}
    adj = holm({k: v["p_exact"] for k, v in tests.items()})
    for k, v in tests.items():
        v["p_holm"] = adj[k]
        L.append(f"| {k} | {v['n']} | {v['b']} | {v['c']} | {v['p_exact']:.4f} | "
                 f"{v['chi2']:.2f} | {v['p_chi2']:.4f} | {v['p_holm']:.4f} |")
    R["mcnemar"] = tests

    # Hypothèses H1 et H3 (Tableau III.6)
    L.append("\n## Hypothèses\n")
    if {"adaptatif", "fixe"} <= set(strategies):
        obs, lo, hi = bootstrap_diff(rows, "adaptatif", "fixe")
        w = wilcoxon([float(r["adaptatif_iterations"]) for r in rows], [float(r["fixe_iterations"]) for r in rows])
        n_ad, n_fix = R["global"]["adaptatif"]["N_it"], R["global"]["fixe"]["N_it"]
        ok = lo > -args.delta and n_ad < n_fix
        R["H1"] = {"diff_Acc": obs, "IC95": (lo, hi), "delta": args.delta, "N_ad": n_ad, "N_fix": n_fix,
                   "wilcoxon": w, "validee": bool(ok and w["p"] < 0.05), "descriptive": bool(ok)}
        L.append(f"**H1** — Acc(π_ad) − Acc(π_fix) = {100 * obs:+.1f} pts, IC bootstrap 95 % "
                 f"[{100 * lo:+.1f} ; {100 * hi:+.1f}] (non-infériorité si borne basse > −{100 * args.delta:.0f} pt) ; "
                 f"N̄ = {n_ad:.2f} contre {n_fix:.2f} ({100 * (n_ad - n_fix) / max(n_fix, 1e-9):+.0f} %), "
                 f"Wilcoxon apparié p = {w['p']:.4f}. → "
                 f"{'validée' if R['H1']['validee'] else ('validée de manière descriptive' if ok else 'non validée')}\n")
    if {"adaptatif", "aleatoire"} <= set(strategies):
        t = tests.get("adaptatif vs aleatoire (tout)")
        deg = R.get("recuperation", {}).get("adaptatif", {})
        sup = R["global"]["adaptatif"]["Acc"] > R["global"]["aleatoire"]["Acc"]
        ok = sup and t["p_exact"] < 0.05 and deg.get("regressions", 1) == 0
        R["H3"] = {"Acc_ad": R["global"]["adaptatif"]["Acc"], "Acc_rand": R["global"]["aleatoire"]["Acc"],
                   "mcnemar": t, "regressions": deg.get("regressions"), "validee": bool(ok)}
        L.append(f"**H3** — Acc(π_ad) = {pct(R['H3']['Acc_ad'])} contre Acc(π_rand) = {pct(R['H3']['Acc_rand'])}, "
                 f"McNemar exact p = {t['p_exact']:.4f} ; régressions = {deg.get('regressions')} "
                 f"(Dég ≤ {pct(deg.get('Deg_CP95', (0, float('nan')))[1])} à 95 %). → "
                 f"{'validée' if ok else 'non validée'}\n")
    L.append("**H2** — voir le rapport de latence (experiments/latency.py).\n")

    # Erreurs résiduelles (Tableau IV.8)
    if "adaptatif" in strategies:
        cats = {}
        for r in rows:
            if not int(r["adaptatif_exact"]):
                k = error_category(r, "adaptatif")
                cats[k] = cats.get(k, 0) + 1
        tot = sum(cats.values())
        R["erreurs_residuelles"] = cats
        L.append("## Erreurs résiduelles de la politique adaptative (Tableau IV.8)\n\n| Catégorie | Cas | Part |\n|---|---|---|")
        for k, v in sorted(cats.items(), key=lambda kv: -kv[1]):
            L.append(f"| {k} | {v} | {pct(v / tot)} |")
        L.append(f"| Total | {tot} | 100 % |")

    os.makedirs(args.sortie, exist_ok=True)
    with open(os.path.join(args.sortie, "rapport.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(args.sortie, "rapport.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2, ensure_ascii=False, default=float)
    print("\n".join(L))
    print(f"\n→ {args.sortie}/rapport.md et rapport.json")


if __name__ == "__main__":
    main()
