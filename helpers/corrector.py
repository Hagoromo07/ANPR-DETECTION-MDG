import re
from collections import Counter

from anpr_mas.config import load_config
from anpr_mas.plate_format import apply_confusion_rules

# Format de plaque (config.yaml, mas.plate_format) :
#   "mg"    format malgache (4 chiffres + 2 ou 3 lettres) et table de
#           confusion contextuelle (section I.8 du mémoire) — par défaut
#   "libre" aucun format imposé : le texte OCR nettoyé est affiché tel quel
_FORMAT = load_config()["plate_format"]

# Sur de nombreuses plaques, un séparateur visuel entre deux groupes de lettres
# (point, bande EU, vis...) est parfois mal lu comme une lettre isolée
# (ex: "RTEBB" au lieu de "RT BB"). On la remplace par un espace quand elle est
# entourée de 2+ lettres de chaque côté, sans toucher aux groupes de 4+ lettres.
_SEPARATOR_NOISE = re.compile(r'(?<=[A-Z]{2})[A-Z](?=[A-Z]{2})')


def _strip_separator_noise(text: str) -> str:
    return _SEPARATOR_NOISE.sub(' ', text)


def _safe_upper(text: str) -> str:
    """str.upper() convertit 'ß' en 'SS' (règle de casse allemande) : on le
    protège pour garder le caractère détecté tel quel, sans traduction."""
    return text.replace('ß', '\x00').upper().replace('\x00', 'ß')


def correct_plate(raw_text: str) -> dict:
    """
    Nettoie une lecture OCR brute. En format "mg", la lecture est validée
    contre le format malgache après application de la table de confusion ;
    en format "libre", tout texte non vide est accepté tel quel.
    """
    if not raw_text or not raw_text.strip():
        return {'original': raw_text, 'corrected': '', 'valid': False, 'method': 'empty'}

    if _FORMAT == "mg":
        chk = apply_confusion_rules(raw_text, "mg")
        method = 'confusion' if chk['substitutions'] else ('format' if chk['valid'] else 'invalide')
        return {'original': raw_text, 'corrected': chk['text'], 'valid': chk['valid'], 'method': method}

    cleaned = re.sub(r'\s+', ' ', _safe_upper(raw_text)).strip()
    cleaned = _strip_separator_noise(cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    valid = bool(cleaned)

    return {
        'original': raw_text,
        'corrected': cleaned,
        'valid': valid,
        'method': 'raw' if valid else 'empty'
    }


def vote_plates_ranked(plate_list: list) -> list:
    """
    Classe les lectures OCR corrigées par ordre de priorité : d'abord les
    candidats valides (par fréquence décroissante), puis les invalides en
    secours. Utilisé pour l'envoi API : si le meilleur candidat n'est pas
    validé, on retente avec le suivant. Retourne une liste de (texte, valid).
    """
    if not plate_list:
        return []

    corrected = [correct_plate(p) for p in plate_list]
    valid_counts = Counter(r['corrected'] for r in corrected if r['valid'])
    invalid_counts = Counter(
        r['corrected'] for r in corrected if r['corrected'] and not r['valid']
    )

    ranked = [(text, True) for text, _ in valid_counts.most_common()]
    ranked += [
        (text, False) for text, _ in invalid_counts.most_common()
        if text not in valid_counts
    ]
    return ranked


def vote_plates(plate_list: list) -> str:
    """
    Vote majoritaire sur une liste de lectures OCR (pour le tracking vidéo).
    Retourne la lecture la plus fréquente parmi celles jugées exploitables,
    ou la meilleure tentative sinon.
    """
    ranked = vote_plates_ranked(plate_list)
    return ranked[0][0] if ranked else ''
