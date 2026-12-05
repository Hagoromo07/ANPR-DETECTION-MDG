"""
Client HTTP générique pour envoyer les plaques détectées vers une API externe.

Configuration (fichier config.yaml à la racine du projet, ou variables
d'environnement — utile pour Docker, où les variables d'environnement sont
prioritaires sur le fichier) :
  ANPR_API_ENABLED   ("true"/"false")
  ANPR_API_URL       (endpoint qui reçoit les POST JSON)
  ANPR_API_KEY       (envoyé en Bearer token, optionnel)
  ANPR_API_TIMEOUT   (secondes)

L'envoi se fait en tâche de fond (thread daemon) : un endpoint lent ou
injoignable ne doit jamais ralentir ou bloquer le pipeline de détection.
"""
import os
import threading
from datetime import datetime, timezone

import requests
import yaml

_CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.yaml")
_config = None


def _env_bool(name, default):
    val = os.environ.get(name)
    if val is None:
        return bool(default)
    return val.strip().lower() in ("1", "true", "yes", "on")


def _load_config():
    global _config
    if _config is not None:
        return _config

    file_cfg = {}
    if os.path.isfile(_CONFIG_PATH):
        with open(_CONFIG_PATH) as f:
            file_cfg = (yaml.safe_load(f) or {}).get("api", {}) or {}

    _config = {
        "enabled": _env_bool("ANPR_API_ENABLED", file_cfg.get("enabled", False)),
        "url": os.environ.get("ANPR_API_URL") or file_cfg.get("url", ""),
        "api_key": os.environ.get("ANPR_API_KEY") or file_cfg.get("api_key", ""),
        "timeout": float(os.environ.get("ANPR_API_TIMEOUT", file_cfg.get("timeout", 5))),
    }
    return _config


def _post(cfg, payload):
    headers = {"Content-Type": "application/json"}
    if cfg["api_key"]:
        headers["Authorization"] = f"Bearer {cfg['api_key']}"
    try:
        requests.post(cfg["url"], json=payload, headers=headers, timeout=cfg["timeout"])
    except requests.RequestException as e:
        print(f"[API] Échec d'envoi pour la plaque '{payload['plate']}' : {e}")


def send_detection(plate, valid, source, track_id=None):
    """
    Envoie une plaque détectée à l'API configurée (no-op si désactivée ou
    URL vide). N'attend pas la réponse : lancée dans un thread séparé.
    """
    cfg = _load_config()
    if not cfg["enabled"] or not cfg["url"] or not plate:
        return

    payload = {
        "plate": plate,
        "valid": valid,
        "source": source,          # "image" ou "video"
        "track_id": track_id,      # None pour une image
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    threading.Thread(target=_post, args=(cfg, payload), daemon=True).start()
