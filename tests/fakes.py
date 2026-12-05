"""Modèles simulés (YOLO, EasyOCR) pour tester la logique sans les vrais poids."""
import sys, types
import numpy as np

# easyocr n'est pas nécessaire pour les tests (importé par helpers.ocr_utils)
sys.modules.setdefault("easyocr", types.ModuleType("easyocr"))


class _Arr:
    def __init__(self, a): self.a = np.asarray(a, float)
    def cpu(self): return self
    def numpy(self): return self.a


class _Boxes:
    def __init__(self, xyxy, conf): self.xyxy, self.conf = _Arr(xyxy), _Arr(conf)
    def __len__(self): return len(self.conf.a)


class FakeDetector:
    """Renvoie les boîtes données (coordonnées de l'image complète) visibles dans l'entrée,
    retrouvées par la position de pixels blancs (les « plaques » sont des rectangles blancs)."""
    def predict(self, img, imgsz=800, conf=0.25, iou=0.45, device=None, verbose=False):
        import cv2
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        n, lab, st, _ = cv2.connectedComponentsWithStats((gray > 200).astype(np.uint8))
        xyxy, sc = [], []
        for i in range(1, n):
            x, y, w, h, area = st[i]
            if area > 50:
                xyxy.append([x, y, x + w, y + h]); sc.append(0.8)
        r = types.SimpleNamespace(boxes=_Boxes(np.reshape(xyxy, (-1, 4)), sc))
        return [r]


class FakeReader:
    """Lecture parfaite si le recadrage est assez contrasté, sinon une confusion."""
    def __init__(self, truth="1234TBA", wrong="I234T8A"):
        self.truth, self.wrong = truth, wrong
    def readtext(self, img):
        h, w = img.shape[:2]
        bbox = [[0, 0], [w, 0], [w, h], [0, h]]
        good = img.std() > 60
        return [(bbox, self.truth if good else self.wrong, 0.95 if good else 0.40)]


def factory():
    return FakeDetector(), FakeReader()
