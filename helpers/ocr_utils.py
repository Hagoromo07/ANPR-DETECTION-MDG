import easyocr
import numpy as np
import cv2
import re
from PIL import Image, ImageDraw, ImageFont

from anpr_mas.config import load_config
from helpers.corrector import correct_plate
from helpers.super_resolution import enhance_plate

# Langues EasyOCR : anglais seul, comme dans le mémoire (Tableau IV.3).
# Ajouter "de" dans config.yaml (mas.ocr_langs) pour lire Ä/Ö/Ü/ß.
_LANGS = list(load_config()["ocr_langs"])

_reader = None

# cv2.putText ne sait pas afficher les caractères Unicode (Ä/Ö/Ü/ß) détectés
# par l'OCR : on utilise Pillow avec une police système pour les afficher
# tels quels, sans les remplacer par des '?'.
_FONT_PATHS = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",            # macOS
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",        # Linux / Docker
    "C:/Windows/Fonts/arialbd.ttf",                                 # Windows
]
_font_cache = {}


def _get_font(size):
    if size not in _font_cache:
        for path in _FONT_PATHS:
            try:
                _font_cache[size] = ImageFont.truetype(path, size)
                break
            except OSError:
                continue
        else:
            try:
                _font_cache[size] = ImageFont.load_default(size)
            except TypeError:
                _font_cache[size] = ImageFont.load_default()
    return _font_cache[size]


def _draw_label(frame, text, x, y_bottom, bg_bgr, font_size=24):
    """Étiquette lisible au-dessus d'une boîte : largeur adaptée au texte
    (et non à la plaque, souvent minuscule en vidéo)."""
    font = _get_font(font_size)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    l, t, r, b = probe.textbbox((0, 0), text, font=font)
    tw, th = r - l, b - t
    H, W = frame.shape[:2]
    x1 = int(max(0, min(x, W - tw - 12)))
    y1 = int(max(0, y_bottom - th - 12))
    x2, y2 = min(W, x1 + tw + 12), min(H, y1 + th + 12)
    if x2 <= x1 or y2 <= y1:
        return
    cv2.rectangle(frame, (x1, y1), (x2, y2), bg_bgr, -1)
    patch = Image.fromarray(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(patch).text((6 - l, 6 - t), text, font=font, fill=(255, 255, 255))
    frame[y1:y2, x1:x2] = cv2.cvtColor(np.array(patch), cv2.COLOR_RGB2BGR)


def _draw_plate_text(frame, text, box, color_bgr, max_font_size=55):
    """Dessine `text` dans la bande `box` (x1, y1, x2, y2) de `frame` (BGR),
    en réduisant la police si besoin pour qu'il tienne dans la largeur."""
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    if width <= 0 or height <= 0 or not text:
        return

    draw_probe = ImageDraw.Draw(Image.new('RGB', (1, 1)))
    padding = 8
    font_size = min(max_font_size, height)
    font = _get_font(font_size)
    while font_size > 10:
        box_w = draw_probe.textbbox((0, 0), text, font=font)[2]
        if box_w <= width - padding:
            break
        font_size -= 2
        font = _get_font(font_size)

    roi_rgb = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(roi_rgb)
    draw = ImageDraw.Draw(img_pil)
    color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
    draw.text((4, 0), text, font=font, fill=color_rgb)
    frame[y1:y2, x1:x2] = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def easyocr_load():
    global _reader
    if _reader is None:
        _reader = easyocr.Reader(_LANGS)
    return _reader


def easyocr_new_reader():
    """Instance dédiée (non partagée) pour les agents OCR du pipeline vidéo :
    un easyocr.Reader n'est pas garanti thread-safe, chaque agent a la sienne."""
    return easyocr.Reader(_LANGS)


def easyocr_reading_roi(roi, reader, denoise=True):
    """Lit une plaque déjà découpée (utilisé par les agents OCR du pipeline vidéo,
    qui reçoivent directement la ROI plutôt que la frame entière + coordonnées)."""
    # ── INNOVATION : Super résolution + amélioration contraste ──
    roi_enhanced = enhance_plate(roi, denoise=denoise)

    ocr_results = reader.readtext(roi_enhanced)

    cleaned_results = []
    for bbox, text, conf in ocr_results:
        cleaned_text = re.sub(r'[^A-Za-zÄÖÜäöüß0-9]', ' ', text)
        cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()
        if cleaned_text:
            cleaned_results.append((bbox, cleaned_text, conf))
    return cleaned_results, roi_enhanced


def easyocr_reading(img, coords, reader):
    xmin, ymin, xmax, ymax = coords
    roi = img[int(ymin):int(ymax), int(xmin):int(xmax)]
    return easyocr_reading_roi(roi, reader)


def filtering(region, ocr, region_threshold):
    """Même filtre que l'Agent OCR (select_segments) : les morceaux d'une même
    ligne de plaque sont additionnés avant la comparaison au seuil."""
    from anpr_mas.agents.ocr_agent import select_segments
    kept = select_segments(ocr, region.shape[0] * region.shape[1], region_threshold)
    raw = ' '.join(seg[1] for seg in kept)
    for ch in ['[', ']', "'", '-', '#', '*']:
        raw = raw.replace(ch, '')
    return raw.strip()


def boxing(detections, frame, classes):
    reader = easyocr_load()
    ocr_raw_map = {}

    for idx, (label, coords) in enumerate(detections):
        x1, y1, x2, y2 = map(int, coords)
        print(f"[ANPR] Extracting plate #{idx+1}...")

        ocr, roi = easyocr_reading(img=frame, coords=[x1, y1, x2, y2], reader=reader)
        print(f"[ANPR] OCR brut : {ocr}")

        raw_plate = filtering(roi, ocr, region_threshold=0.40)
        ocr_raw_map[idx] = raw_plate

        # ── INNOVATION : Correction visuelle + validation regex ──
        result = correct_plate(raw_plate)
        plate_display = result['corrected'] if result['corrected'] else raw_plate
        valid = result['valid']
        method = result['method']

        print(f"[ANPR] Plaque brute   : '{raw_plate}'")
        print(f"[ANPR] Plaque corrigée: '{plate_display}' | valide={valid} | méthode={method}")

        # Couleur : vert si validé, orange sinon
        color = (0, 200, 0) if valid else (0, 165, 255)

        label_y1 = max(y1-80, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.rectangle(frame, (x1, label_y1), (x2, y1), color, -1)
        _draw_plate_text(frame, plate_display, (x1, label_y1, x2, y1), (255, 255, 255))

        # Badge méthode (petit texte en bas de la boîte)
        badge = "OK" if valid else "~"
        cv2.putText(frame, badge, (x1 + 4, y2 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return frame, ocr_raw_map


_SHOW = load_config().get("video_show", "lues")


def boxing_tracked(track_results, frame, show=None):
    """Dessine les résultats du tracker : vert = plaque au format valide,
    orange = lecture hors format (ex. « 219WWF »), gris = pas encore lue.
    show : "valides" = vert seulement ; "lues" = vert + orange (défaut) ;
    "tout" = vert + orange + gris."""
    show = show or _SHOW
    for tid, info in track_results.items():
        if show == "valides" and not info['valid']:
            continue
        if show == "lues" and not info['plate']:
            continue
        x1, y1, x2, y2 = map(int, info['box'])
        plate = info['plate']
        color = (0, 200, 0) if info['valid'] else ((0, 165, 255) if plate else (160, 160, 160))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        if plate:
            _draw_label(frame, plate, x1, y1 - 2, color)
        cv2.putText(frame, f"ID:{tid}", (x1, min(y2 + 16, frame.shape[0] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return frame
