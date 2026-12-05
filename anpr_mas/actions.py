"""
Actions de correction 𝒜 = {a1, …, a5} (Tableau III.3).

  a1  amélioration du contraste (CLAHE) puis relecture          → A_L (CORR)
  a2  redressement de l'inclinaison puis relecture               → A_L (CORR)
  a3  agrandissement du recadrage (sur-échantillonnage ×2)        → A_L (CORR)
  a4  nouveau recadrage avec une marge δ autour de la boîte       → A_D (REQ_DET)
  a5  re-détection locale avec un seuil τ_D abaissé               → A_D (REQ_DET)

a4 et a5 empruntent le canal de retour de la lecture vers la détection.
Les actions terminales a_stop et a_∅ sont traitées par l'Agent de Correction.
"""
import cv2

from anpr_mas.agents.perception_agent import crop as crop_box

CORR_ACTIONS = {"a1", "a2", "a3"}          # message CORR vers A_L
REQ_DET_ACTIONS = {"a4", "a5"}             # message REQ_DET vers A_D

LABELS = {
    "a1": "contraste (CLAHE)",
    "a2": "redressement",
    "a3": "agrandissement x2",
    "a4": "recadrage + marge",
    "a5": "re-détection locale",
}


def clahe(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def deskew(img, angle_deg):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def upscale(img):
    try:
        from helpers.super_resolution import upscale as sr_upscale   # EDSR si disponible
        return sr_upscale(img, scale=2)
    except Exception:
        h, w = img.shape[:2]
        return cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)


def apply_action(a, image, state, perception):
    """Applique l'action a. Renvoie (boîte, recadrage, score de détection)."""
    box, det_score, current = state.box, state.det_score, state.crop
    if a == "a1":
        return box, clahe(current), det_score
    if a == "a2":
        return box, deskew(current, state.quality.get("tilt", 0.0)), det_score
    if a == "a3":
        return box, upscale(current), det_score
    if a == "a4":
        new_box = perception.recrop(image, box)
        return new_box, crop_box(image, new_box), det_score
    if a == "a5":
        found = perception.redetect_local(image, box)
        if found is None:
            return box, current, det_score
        new_box, score = found
        return new_box, crop_box(image, new_box), score
    raise ValueError(f"Action inconnue : {a}")


def ref_area_after(a, state, new_box, new_crop):
    """Surface de la plaque à l'échelle du nouveau recadrage.
    a1, a2 : même recadrage ; a3 : agrandi (surface × facteur²) ;
    a4 : la plaque reste l'ancienne boîte, le recadrage l'entoure d'une marge ;
    a5 : nouvelle boîte détectée, qui délimite la plaque."""
    old = state.crop
    if a in ("a1", "a2", "a3"):
        ratio = (new_crop.shape[0] * new_crop.shape[1]) / max(old.shape[0] * old.shape[1], 1)
        return state.ref_area * ratio
    if a == "a4":
        x1, y1, x2, y2 = state.box
        return max((x2 - x1) * (y2 - y1), 1.0)
    return float(new_crop.shape[0] * new_crop.shape[1])
