"""
Format des plaques malgaches et table de confusion visuelle (section I.8).

Langage L des formats valides : 6 ou 7 caractères, quatre chiffres suivis de
deux ou trois lettres majuscules (la première lettre désigne la province,
par exemple « T » pour Antananarivo). Exemples : 0904FG, 6173TBV.

Les lettres O, I, B, S, Z sont interdites dans les positions numériques
(confondues avec 0, 1, 8, 5, 2). La table de confusion n'est appliquée que
si la substitution rend la chaîne conforme au format : « 1234T0A » devient
« 1234TOA », mais « 1234TWA » reste inchangé.

La paire W/H ne peut pas être tranchée par le format (les deux sont des
lettres valides) : une plaque qui contient l'une de ces lettres reçoit le
statut « incertain » et est transmise à l'Agent Mémoire.
"""
import re

MG_PATTERN = re.compile(r"^[0-9]{4}[A-Z]{2,3}$")

# Lettre lue à une position où un chiffre est attendu → chiffre
LETTER_TO_DIGIT = {"O": "0", "I": "1", "B": "8", "S": "5", "Z": "2"}
# Chiffre lu à une position où une lettre est attendue → lettre
DIGIT_TO_LETTER = {v: k for k, v in LETTER_TO_DIGIT.items()}
# Paires que le format ne permet pas de départager
AMBIGUOUS_PAIRS = {"W": "H", "H": "W"}


def normalize(text):
    """Majuscules, uniquement A–Z et 0–9 (alphabet Σ, tableau III.1)."""
    if not text:
        return ""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def is_valid(text, fmt="mg"):
    """v_t = 1[ŷ ∈ L]. Avec fmt="libre", toute chaîne non vide est valide."""
    text = normalize(text)
    if fmt == "libre":
        return bool(text)
    return bool(MG_PATTERN.match(text))


def apply_confusion_rules(text, fmt="mg"):
    """Applique la table de confusion de manière contextuelle.

    Renvoie un dict :
      text          chaîne finale (normalisée, éventuellement corrigée)
      valid         conformité au format
      substitutions liste de (position, avant, après)
      ambiguous     True si une paire W/H rend la lecture incertaine
    """
    raw = normalize(text)
    out = {"text": raw, "valid": is_valid(raw, fmt), "substitutions": [], "ambiguous": False}
    if fmt == "libre" or not raw:
        return out

    if not out["valid"] and len(raw) in (6, 7):
        chars, subs = list(raw), []
        for i, ch in enumerate(chars):
            if i < 4 and ch in LETTER_TO_DIGIT:
                subs.append((i, ch, LETTER_TO_DIGIT[ch]))
                chars[i] = LETTER_TO_DIGIT[ch]
            elif i >= 4 and ch in DIGIT_TO_LETTER:
                subs.append((i, ch, DIGIT_TO_LETTER[ch]))
                chars[i] = DIGIT_TO_LETTER[ch]
        candidate = "".join(chars)
        # Substitution conservée seulement si elle rend la chaîne conforme
        if subs and MG_PATTERN.match(candidate):
            out.update(text=candidate, valid=True, substitutions=subs)

    if out["valid"]:
        out["ambiguous"] = any(ch in AMBIGUOUS_PAIRS for ch in out["text"][4:])
    return out
