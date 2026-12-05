from ultralytics import YOLO

from anpr_mas.config import load_config, model_input_size, resolve
from anpr_mas.zones import fuse

_CFG = load_config()

_OV_THREADS = {"n": None}


def limit_openvino_threads(n):
    """Limite le nombre de cœurs utilisés par chaque modèle OpenVINO chargé ensuite.

    Par défaut, chaque modèle OpenVINO prend tous les cœurs : avec plusieurs
    agents de détection en parallèle, ils se disputent le processeur et la
    lecture de la vidéo ralentit. Ultralytics ne permet pas de passer ce
    réglage, on complète donc la configuration de compile_model."""
    try:
        import openvino as ov
    except ImportError:
        return
    _OV_THREADS["n"] = int(n) if n else None
    if getattr(ov.Core, "_anpr_patched", False):
        return
    original = ov.Core.compile_model

    def compile_model(self, model, device_name=None, config=None, *args, **kwargs):
        if _OV_THREADS["n"] and device_name == "CPU":
            config = dict(config or {})
            config.setdefault("INFERENCE_NUM_THREADS", _OV_THREADS["n"])
        return original(self, model, device_name, config, *args, **kwargs)

    ov.Core.compile_model = compile_model
    ov.Core._anpr_patched = True


def load_model():
    print(f"Loading model {_CFG['weights']}... ")
    model = YOLO(resolve(_CFG["weights"]), task="detect")   # .pt ou dossier OpenVINO
    native, fixed = model_input_size(_CFG["weights"], model)
    if fixed and _CFG.get("video_imgsz") not in (None, native):
        print(f"[ANPR] Modèle exporté en {native} px : résolution de détection forcée à {native}.")
    if fixed or not _CFG.get("video_imgsz"):
        _CFG["video_imgsz"] = native or 800
    classes = model.names
    return model, classes


def _predict(img, model, tau, ox=0, oy=0):
    r = model(img, imgsz=_CFG["video_imgsz"], conf=tau, iou=_CFG["nms_iou"],
              device=_CFG.get("device"), verbose=False)[0]
    out = []
    for lab, b, c in zip(r.boxes.cls.cpu().numpy(), r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
        out.append((lab, (b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy), float(c)))
    return out


def detecting(frame, model):
    """Détection du pipeline vidéo.

    - seuil video_tau_D (0,35 par défaut), NMS 0,40, résolution video_imgsz ;
    - video_tiles : l'image est découpée en 2 × 2 morceaux qui se recouvrent de
      20 %, chacun passé au détecteur à pleine résolution, puis les boîtes sont
      fusionnées : les petites plaques lointaines sont mieux détectées ;
    - les boîtes dont le centre tombe dans la bande basse masquée
      (video_mask_bottom) sont ignorées : tableau de bord, texte incrusté…"""
    tau = _CFG["video_tau_D"]
    y_limit = frame.shape[0] * (1.0 - _CFG.get("video_mask_bottom", 0.0))
    frame = frame[:max(1, int(y_limit))]          # bande basse retirée avant détection (plus rapide)
    H, W = frame.shape[:2]
    if _CFG.get("video_tiles"):
        dets = []
        for x1, y1, x2, y2 in [(0, 0, int(.6 * W), int(.6 * H)), (int(.4 * W), 0, W, int(.6 * H)),
                               (0, int(.4 * H), int(.6 * W), H), (int(.4 * W), int(.4 * H), W, H)]:
            dets += _predict(frame[y1:y2, x1:x2], model, tau, x1, y1)
        labels = {tuple(b): lab for lab, b, _ in dets}
        dets = [(labels[tuple(b)], b, c) for b, c in fuse([(b, c) for _, b, c in dets], _CFG["nms_iou"])]
    else:
        dets = _predict(frame, model, tau)

    return [(lab, list(b)) for lab, b, c in dets if c >= tau and (b[1] + b[3]) / 2 < y_limit]
