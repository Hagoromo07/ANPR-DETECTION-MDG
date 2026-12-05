"""
Paramètres de l'architecture multi-agent, repris du mémoire.

Chaque valeur renvoie à la section où elle est définie. Les valeurs de la
section « mas » de config.yaml (à la racine du projet) remplacent celles-ci.

Principe de comparaison à paramètres constants (hypothèse M2, II.8.4) :
le détecteur et le lecteur utilisent exactement les mêmes réglages dans
le pipeline séquentiel et dans l'architecture multi-agent ; seule
l'organisation du traitement change.
"""
import copy
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULTS = {
    # ── Détection (Tableau IV.3, II.8.4 « Variables contrôlées ») ──────────
    "weights": "models/bestA_openvino_model",   # poids YOLO11 (export OpenVINO) ; "best.pt" pour le modèle PyTorch
    "imgsz": None,                 # None = résolution d'entraînement du modèle (MGA_02 : 800, MGA_03/bestA : 1280)
    "tau_D": 0.55,                 # seuil de confiance de détection
    "nms_iou": 0.40,               # seuil IoU de la NMS
    "device": None,                # None = choix automatique d'Ultralytics ; "cpu" pour les mesures du ch. IV

    # ── Vidéo (hors protocole du chapitre IV) ──────────────────────────────
    # Sur des vidéos réelles (YouTube, caméra embarquée), best.pt donne des
    # scores de 0,3 à 0,5 aux vraies plaques : le seuil du mémoire (0,55) les
    # élimine toutes. Ce seuil ne s'applique qu'au pipeline vidéo.
    "video_tau_D": 0.35,
    "video_mask_bottom": 0.0,      # fraction basse de l'image ignorée (tableau de bord, texte incrusté)
    "video_imgsz": None,           # None = résolution d'entraînement du modèle
    "video_tiles": False,          # découpage 2 × 2 (recouvrement 20 %) : plus de plaques lointaines, plus lent
    "video_detect_agents": 6,      # vidéo temps réel : agents de détection en parallèle (~350 Mo chacun, limité à la mémoire libre)
    "video_mode": "temps_reel",    # fichier vidéo : "temps_reel" (fluide) ou "complet" (aucune image sautée)
    "video_stride": 3,             # mode complet : détection une image sur N
    "video_ocr_confirm": 3,        # plus d'OCR sur un véhicule après N lectures valides identiques
    "video_ocr_denoise": False,    # débruitage avant OCR : ~40 % plus lent, sans gain mesuré
    "video_dedup_minutes": 5,      # vidéo : un véhicule déjà enregistré n'est pas réenregistré pendant N min
    "video_dedup_dist": 1,         # lectures à ≤ 1 caractère près = même véhicule
    "video_style": "panneau",      # vidéo : "panneau" (liste à droite, sans cadre) ou "cadres" (boîtes sur l'image)
    "video_show": "lues",          # vidéo : "valides" (format malgache seulement), "lues" (tout texte lu), "tout" (+ cadres non lus)

    # ── Lecture (Tableau IV.3) ─────────────────────────────────────────────
    # "easyocr" : moteur du mémoire (chapitre IV) ; "fast_plate_ocr" : OCR
    # spécialisé plaques (modèles ONNX), nettement meilleur sur les plaques
    # malgaches floues ou à caractères blancs sur fond noir. deploy.py utilise
    # fast_plate_ocr par défaut (--ocr), les scripts experiments/ gardent EasyOCR.
    "ocr_engine": "easyocr",
    "fpo_model": "cct-s-v2-global-model",
    "video_ocr_min_conf": 0.45,    # vidéo + fast-plate-ocr : lecture ignorée si un caractère est sous ce seuil
    "ocr_langs": ["en"],           # EasyOCR 1.7.2, anglais
    "region_threshold": 0.40,      # seuil de surface relative des zones de texte
    "ocr_gpu": False,

    # ── Validation (III.2.1, Annexe 3) ─────────────────────────────────────
    "tau_c": 0.60,                 # seuil de confiance OCR (τ_OCR = 0,60)
    "plate_format": "mg",          # "mg" = format malgache (I.8) ; "libre" = tout texte non vide

    # ── Utilité terminale et abstention (III.5.4, Proposition 3) ───────────
    "kappa": 4.0,                  # pénalité d'une lecture fausse acceptée
    "gamma": 0.5,                  # pénalité d'abstention  → p* = (κ−γ)/(1+κ) = 0,70
    "p_hi": 0.90,                  # seuil d'acceptation directe (S1), p_hi ≥ p*

    # ── Boucle de correction (III.5 à III.7, Annexe 3) ─────────────────────
    "budget_ms": 3000.0,           # Λ : budget de latence par image (ms)
    "epsilon": 0.01,               # ε : gain minimal justifiant une correction (S3)
    "T_max": 3,                    # k_max = 3 itérations (S4)
    "n_max": 1,                    # nombre max d'applications d'une même action
    "actions": ["a1", "a2", "a3", "a4", "a5"],
    "recrop_margin": 0.10,         # a4 : élargissement du recadrage de 10 %
    "redetect_tau_drop": 0.15,     # a5 : τ_D abaissé de 0,15 pour la re-détection locale
    "redetect_nms_iou": 0.30,      # a5 : NMS abaissée de 0,40 à 0,30 (Annexe 3)
    "redetect_context": 0.50,      # a5 : région élargie de 50 % autour de la boîte
    "redetect_imgsz": None,        # a5 : None = même résolution que la détection (640 : ~7× plus rapide mais moins bonnes lectures, mesuré)
    "ucb_beta": 0.0,               # III.6.4 : 0 = pas d'exploration (évaluation principale)
    "policy_file": "models/politique.json",   # régressions w_a, g_φ, coûts (appris hors ligne)

    # ── Seuils adaptatifs (Annexe 3) — désactivés par défaut car ils ──────
    # rompent la comparaison à paramètres constants (M2).
    "adaptive_thresholds": False,

    # ── Agents de Zone (III.4) ─────────────────────────────────────────────
    "zones": 1,                    # m ∈ {1, 2, 4}
    "overlap": 0.20,               # ρ en fraction de la dimension de l'image (Proposition 1)
    "fusion_iou": 0.50,            # τ_IoU de la fusion inter-zones
    "dedup_window_s": 2.0,         # Orchestrateur : fenêtre de dédoublonnage
    "dedup_max_dist": 1,           # deux lectures à ≤ 1 caractère sont fusionnées

    # ── Agent Mémoire ──────────────────────────────────────────────────────
    "memory_dir": "output/memoire",

    "seed": 42,
}


def load_config(overrides=None, path=None):
    """Renvoie la configuration : valeurs par défaut, puis config.yaml (section
    « mas »), puis les surcharges passées en argument."""
    cfg = copy.deepcopy(DEFAULTS)
    path = path or os.path.join(ROOT, "config.yaml")
    if os.path.isfile(path):
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        cfg.update((data.get("mas") or {}))
    if overrides:
        cfg.update({k: v for k, v in overrides.items() if v is not None})
    # Réservé aux tests : modèles simulés "module:fonction" → (détecteur, lecteur)
    if os.environ.get("ANPR_MODEL_FACTORY"):
        cfg["model_factory"] = os.environ["ANPR_MODEL_FACTORY"]
    return cfg


def model_input_size(weights, model=None):
    """(taille, figée) pour un modèle :
    - dossier OpenVINO exporté : taille de metadata.yaml, figée si dynamic: false
      (lui envoyer une autre taille le fait planter) ;
    - fichier .pt : taille d'entraînement lue dans le checkpoint, non figée."""
    path = resolve(weights) if isinstance(weights, str) else ""
    meta = os.path.join(path, "metadata.yaml") if path and os.path.isdir(path) else None
    if meta and os.path.isfile(meta):
        with open(meta) as f:
            m = yaml.safe_load(f) or {}
        size = m.get("imgsz")
        size = int(max(size)) if isinstance(size, (list, tuple)) else (int(size) if size else None)
        return size, not (m.get("args") or {}).get("dynamic", False)
    ckpt = getattr(model, "ckpt", None) or {}
    size = (ckpt.get("train_args") or {}).get("imgsz") if isinstance(ckpt, dict) else None
    return (int(size) if size else None), False


def exported_imgsz(weights):
    """Taille imposée par un modèle exporté à taille figée, sinon None."""
    size, fixed = model_input_size(weights)
    return size if fixed else None


def make_models(cfg):
    """(détecteur, lecteur) simulés si cfg["model_factory"] est défini, sinon (None, None)."""
    if not cfg.get("model_factory"):
        return None, None
    import importlib
    mod, fn = cfg["model_factory"].split(":")
    return getattr(importlib.import_module(mod), fn)()


def resolve(path):
    """Chemin relatif → chemin depuis la racine du projet."""
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def p_star(cfg):
    """Seuil d'abstention p* = (κ − γ) / (1 + κ) (Proposition 3, éq. III.25)."""
    return (cfg["kappa"] - cfg["gamma"]) / (1.0 + cfg["kappa"])
