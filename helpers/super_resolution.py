import cv2
import numpy as np

# Tentative d'import du modèle SRCNN via cv2.dnn (OpenCV DNN)
# Si non disponible, fallback sur interpolation bicubique
_SR_AVAILABLE = False
_sr_model = None

try:
    from cv2 import dnn_superres
    _sr = dnn_superres.DnnSuperResImpl_create()
    # Cherche le modèle EDSR (plus léger que ESPCN) dans le dossier courant
    import os
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'EDSR_x2.pb')
    if os.path.exists(model_path):
        _sr.readModel(model_path)
        _sr.setModel("edsr", 2)
        _sr_model = _sr
        _SR_AVAILABLE = True
        print("[SuperResolution] Modèle EDSR x2 chargé.")
    else:
        print("[SuperResolution] Modèle EDSR introuvable → fallback bicubique.")
except Exception:
    print("[SuperResolution] cv2.dnn_superres indisponible → fallback bicubique.")


def upscale(img: np.ndarray, scale: int = 2) -> np.ndarray:
    """
    Upscale une image ROI (région de plaque) par un facteur scale.
    Utilise EDSR si disponible, sinon interpolation bicubique.
    """
    if img is None or img.size == 0:
        return img

    if _SR_AVAILABLE and _sr_model is not None:
        try:
            return _sr_model.upsample(img)
        except Exception:
            pass

    # Fallback : interpolation bicubique
    h, w = img.shape[:2]
    return cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)


def enhance_plate(roi: np.ndarray, denoise: bool = True) -> np.ndarray:
    """
    Pipeline complet d'amélioration d'une région de plaque :
    1. Super résolution ×2
    2. Débruitage
    3. Amélioration du contraste (CLAHE)
    """
    if roi is None or roi.size == 0:
        return roi

    # 1. Super résolution
    enhanced = upscale(roi, scale=2)

    # 2. Conversion en niveaux de gris pour CLAHE
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY) if len(enhanced.shape) == 3 else enhanced

    # 3. CLAHE (amélioration adaptative du contraste)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    gray = clahe.apply(gray)

    # 4. Débruitage léger (≈ 40 % du temps de lecture ; désactivable pour la vidéo)
    if denoise:
        gray = cv2.fastNlMeansDenoising(gray, h=10)

    # Retour en BGR pour compatibilité EasyOCR
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
