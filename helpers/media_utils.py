import os
import queue
import time
import threading
from collections import deque
import cv2
import numpy as np
from datetime import datetime

from helpers.ocr_utils import boxing, boxing_tracked, easyocr_reading_roi, easyocr_new_reader, filtering
from helpers.side_panel import PANEL_W, PlatePanel, vehicle_crop
from helpers.plate_registry import PlateRegistry
from helpers import yolo_model
from helpers.yolo_model import detecting, load_model
from helpers.tracker import VehicleTracker
from helpers.corrector import correct_plate, vote_plates_ranked
from helpers.api_client import send_detection

# Pipeline multi-agents vidéo : nombre de workers par étape. Chaque agent de
# détection charge son propre modèle YOLO et chaque agent OCR son propre
# lecteur EasyOCR (aucun des deux n'est thread-safe si partagé), pour pouvoir
# vraiment traiter plusieurs frames/plaques en parallèle plutôt que d'en
# perdre la majorité comme avec un seul worker séquentiel.
N_DETECT_WORKERS = 2
N_OCR_WORKERS = 3

# Pas de fenêtre d'affichage en mode headless (obligatoire en Docker, où il
# n'y a pas de serveur graphique) : le résultat va dans output/ + l'API.
HEADLESS = os.environ.get("ANPR_HEADLESS", "0").strip().lower() in ("1", "true", "yes", "on")


def process_image(img_path, model, classes, output_dir):
    img_out_name = os.path.join(output_dir, f"result_{os.path.basename(img_path)}")
    frame = cv2.imread(img_path)

    if frame is None:
        print(f"[ERROR] Impossible de lire : {img_path}")
        return

    print(f"\n[ANPR] Traitement image : {img_path}")
    detections = detecting(frame, model)

    frame, ocr_raw_map = boxing(detections, frame, classes)
    for raw_plate in ocr_raw_map.values():
        result = correct_plate(raw_plate)
        if result['corrected']:
            send_detection(result['corrected'], result['valid'], source='image')

    cv2.imwrite(img_out_name, frame)
    print(f"[ANPR] Résultat sauvegardé : {img_out_name}")


class _LatestQueue:
    """File d'attente bornée multi-producteurs/consommateurs qui délaisse les
    éléments les plus anciens en cas de surcharge : les agents doivent
    toujours travailler sur les données les plus fraîches, jamais rattraper
    un retard sur du contenu périmé."""

    def __init__(self, maxsize):
        self._dq = deque(maxlen=maxsize)
        self._cond = threading.Condition()

    def put(self, item):
        with self._cond:
            self._dq.append(item)
            self._cond.notify()

    def get(self, timeout=0.2):
        with self._cond:
            if not self._dq:
                self._cond.wait(timeout)
            if not self._dq:
                return None
            return self._dq.popleft()

    def empty(self):
        with self._cond:
            return not self._dq

    def done(self):
        pass


AGENT_RAM_MB = 350      # mémoire d'un agent de détection (sa propre copie du modèle YOLO, mesurée)


def _fit_agents(requested):
    """Chaque agent de détection charge son propre modèle (~350 Mo) : on ne
    lance pas plus d'agents que la mémoire libre ne le permet (70 % au plus)."""
    try:
        import psutil
        free_mb = psutil.virtual_memory().available / 1e6
    except Exception:
        return requested
    fit = max(1, int(free_mb * 0.7 // AGENT_RAM_MB))
    if fit < requested:
        print(f"[ANPR] {requested} agents demandés, mais {free_mb / 1000:.1f} Go de mémoire libre : "
              f"{fit} agent(s) de détection lancés (≈ {AGENT_RAM_MB} Mo chacun).")
        return fit
    return requested


class _OrderedQueue:
    """File bornée bloquante pour les fichiers vidéo : rien n'est jeté, le
    lecteur attend les agents. Même interface que _LatestQueue."""

    def __init__(self, maxsize):
        self._q = queue.Queue(maxsize=maxsize)

    def put(self, item):
        self._q.put(item)

    def get(self, timeout=0.2):
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def done(self):
        """À appeler par l'agent une fois l'élément traité (pour join)."""
        self._q.task_done()

    def join(self):
        self._q.join()


def _report(track, registry=None, t=0.0, prefix="  >>", reported=None):
    if reported is not None:                 # un véhicule n'est signalé qu'une fois
        if track['track_id'] in reported:
            return
        reported.add(track['track_id'])
    ranked = vote_plates_ranked(track['ocr_history'])
    if ranked:
        plate, valid = ranked[0]
        if registry is not None and not registry.register(plate, t):
            print(f"{prefix} Véhicule ID={track['track_id']} : {plate} déjà enregistré il y a moins de "
                  f"{registry.window_s / 60:.0f} min, ignoré.")
            return
        print(f"{prefix} Véhicule ID={track['track_id']} : {plate} "
              f"({'format valide' if valid else 'format non valide'}, {len(track['ocr_history'])} lecture(s))")
        send_detection(plate, valid, source='video', track_id=track['track_id'])


def _skip_to(cap, start_s, fps, seek=True):
    """Positionne la lecture à start_s secondes. Fichier local : saut direct.
    Flux en ligne (HLS) : la position rapportée par OpenCV après un saut est
    fausse ; on lit donc les images jusqu'au point de départ (grab, rapide)."""
    if not start_s:
        return
    if seek:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000)
        return
    n = int(start_s * fps)
    print(f"[ANPR] Avance jusqu'à {start_s:.0f} s dans le flux ({n} images, ~{n / 250:.0f} s)…")
    for _ in range(n):
        if not cap.grab():
            break


def process_video(video_path, model, classes, output_dir, start_s=0.0, duration_s=None,
                  live=None, name=None):
    """start_s : position de départ (s) ; duration_s : durée max traitée (s), None = tout.
    live : True = flux en direct (caméra RTSP…), False = vidéo à la demande lue en
    ligne (YouTube) ; par défaut, toute URL est considérée comme en direct.
    name : nom de base du fichier de sortie."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Impossible d'ouvrir : {video_path[:120]}")
        return False

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 25
    if not (0 < fps < 121):
        fps = 25
    is_url = str(video_path).startswith(('http://', 'https://', 'rtsp://', 'rtmp://'))
    _skip_to(cap, start_s, fps, seek=not is_url)
    max_frames = int(duration_s * fps) if duration_s else None

    is_stream = is_url if live is None else bool(live)       # direct : pas de calage sur le FPS
    if name:
        out_name = f"result_{name}.mp4"
    elif is_url:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_name = f"result_stream_{timestamp}.mp4"
    else:
        out_name = f"result_{os.path.basename(video_path)}"

    cfg_ = yolo_model._CFG
    use_panel = cfg_.get("video_style", "panneau") == "panneau"
    window_s = float(cfg_.get("video_dedup_minutes", 5)) * 60
    max_dist = int(cfg_.get("video_dedup_dist", 1))
    # Deux registres : l'un pour l'affichage, l'autre pour l'envoi API (chacun une fois par véhicule)
    panel = PlatePanel(height, show=cfg_.get("video_show", "lues"),
                       registry=PlateRegistry(window_s, max_dist),
                       save_dir=os.path.join(output_dir, "captures")) if use_panel else None
    api_registry = PlateRegistry(window_s, max_dist)
    reported = set()
    clock = {"t": float(start_s or 0.0)}       # temps courant de la vidéo (s), lu par les agents

    out_path = os.path.join(output_dir, out_name)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (width + (PANEL_W if use_panel else 0), height))

    tracker = VehicleTracker(iou_threshold=0.3, max_age=30, ocr_buffer=10)
    cfg = yolo_model._CFG
    stride = max(1, int(cfg.get("video_stride", 1)))
    confirm_n = int(cfg.get("video_ocr_confirm", 0))
    denoise = bool(cfg.get("video_ocr_denoise", True))

    # ── Pipeline multi-agents ────────────────────────────────────
    # capture --> frame_queue --> [agents détection] --> ocr_queue --> [agents OCR] --> tracker
    #
    # Flux en direct : on travaille toujours sur l'image la plus récente et
    # on jette le retard (temps réel). Fichier vidéo : la lecture du fichier
    # va bien plus vite que la détection ; jeter les images ferait rater
    # presque toutes les plaques. On détecte donc une image sur `stride`, dans
    # l'ordre, et le lecteur attend les agents (aucune image sautée au hasard).
    # Fichier vidéo : "temps_reel" (défaut) = défilement fluide à la vitesse de
    # la vidéo, les agents traitent l'image la plus récente (des plaques
    # peuvent être manquées) ; "complet" = aucune image sautée, la lecture
    # attend les agents (moins fluide à l'écran, plus de plaques lues).
    realtime = is_stream or cfg.get("video_mode", "temps_reel") != "complet"
    paced = realtime and not is_stream          # fichier : on cale l'affichage sur le FPS de la vidéo
    if realtime:
        n_detect = _fit_agents(int(cfg.get("video_detect_agents", N_DETECT_WORKERS)))
        frame_queue = _LatestQueue(maxsize=n_detect * 2)
        ocr_queue   = _LatestQueue(maxsize=N_OCR_WORKERS * 8)
    else:
        n_detect = 1                     # ordre des images conservé pour le suivi
        frame_queue = _OrderedQueue(maxsize=2)
        ocr_queue   = _OrderedQueue(maxsize=N_OCR_WORKERS * 16)
    # Les agents de détection se partagent la moitié des cœurs ; l'autre moitié
    # reste à la lecture/affichage de la vidéo et aux agents OCR, pour que la
    # vidéo défile à sa vitesse normale (mesuré : 16 cœurs, 6 agents → 30 FPS).
    yolo_model.limit_openvino_threads(max(1, ((os.cpu_count() or 4) // 2) // n_detect))
    stop_event  = threading.Event()
    stats = {"detections": 0}

    def detection_agent():
        local_model, _ = load_model()
        while not stop_event.is_set():
            frame = frame_queue.get()
            if frame is None:
                continue
            try:
                dets = detecting(frame, local_model)
                stats["detections"] += 1
                assigned, _, finalized = tracker.update_boxes(dets)
                for idx, (_, box) in enumerate(dets):
                    x1, y1, x2, y2 = map(int, box)
                    roi = frame[max(0, y1):y2, max(0, x1):x2]
                    if roi.size == 0 or roi.shape[0] < 10:          # trop petite pour être lue
                        continue
                    if tracker.confirmed(assigned[idx], confirm_n):  # plaque déjà sûre : pas de relecture
                        continue
                    snap = vehicle_crop(frame, box) if use_panel else None   # image au moment de la lecture
                    ocr_queue.put((assigned[idx], roi.copy(), snap))

                # Véhicule sorti du cadre : on envoie une seule fois la meilleure
                # lecture (validée en priorité, repli sur la suivante sinon),
                # plutôt qu'à chaque frame.
                for track in finalized:
                    _report(track, api_registry, clock["t"], reported=reported)
            except Exception as e:
                print(f"[ERREUR] Agent détection : {e}")
            finally:
                frame_queue.done()

    use_fpo = cfg.get("ocr_engine") == "fast_plate_ocr"
    min_conf = float(cfg.get("video_ocr_min_conf", 0.45))

    def ocr_agent():
        if use_fpo:
            from anpr_mas.agents.ocr_agent import OCRAgent
            fpo_agent = OCRAgent(cfg)
        else:
            reader = easyocr_new_reader()
        while not stop_event.is_set():
            job = ocr_queue.get()
            if job is None:
                continue
            try:
                track_id, roi, snap = job
                if use_fpo:
                    r = fpo_agent.read(roi)
                    # fast-plate-ocr lit toujours « quelque chose » : on écarte les
                    # lectures dont un caractère est incertain (plaque floue, lointaine)
                    raw_plate = r["raw"] if r["conf"] >= min_conf else ""
                else:
                    ocr, enhanced_roi = easyocr_reading_roi(roi, reader, denoise=denoise)
                    raw_plate = filtering(enhanced_roi, ocr, region_threshold=0.40)
                if raw_plate:
                    print(f"[ANPR] OCR brut (ID={track_id}) : '{raw_plate}'")
                tracker.update_ocr(track_id, raw_plate, snapshot=snap)
            except Exception as e:
                print(f"[ERREUR] Agent OCR : {e}")
            finally:
                ocr_queue.done()

    agents = [threading.Thread(target=detection_agent, daemon=True) for _ in range(n_detect)]
    agents += [threading.Thread(target=ocr_agent, daemon=True) for _ in range(N_OCR_WORKERS)]
    for agent in agents:
        agent.start()

    print(f"\n[ANPR] Traitement vidéo : {video_path}")
    print(f"[ANPR] Pipeline : {n_detect} agent(s) détection, {N_OCR_WORKERS} agent(s) OCR "
          f"({'fast-plate-ocr' if use_fpo else 'EasyOCR'})"
          + (", temps réel" if realtime else f", mode complet (détection 1 image sur {stride})"))
    print("[ANPR] Appuie sur 'q' ou ESC pour arrêter.\n")

    frame_idx  = 0
    t0         = time.time()
    prev_count = 0

    while True:
        if max_frames is not None and frame_idx >= max_frames:
            break
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        clock["t"] = (start_s or 0.0) + frame_idx / fps if not is_stream else time.time() - t0
        if realtime or (frame_idx - 1) % stride == 0:
            frame_queue.put(frame.copy())

        track_results = tracker.get_results()
        if use_panel:
            # Panneau latéral : pas de cadre sur l'image, une ligne par véhicule lu
            panel.update(track_results, frame, (start_s or 0.0) + frame_idx / fps)
            display_frame = np.hstack([frame.copy(), panel.render()])
        else:
            display_frame = boxing_tracked(track_results, frame.copy())

        display_fps = frame_idx / max(time.time() - t0, 1e-6)
        cv2.putText(display_frame, f"FPS: {display_fps:.1f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        if frame_idx % 30 == 0:
            print(f"[Frame {frame_idx:>5}] FPS={display_fps:.1f} | Tracks={len(track_results)}")

        if len(track_results) != prev_count:
            prev_count = len(track_results)
            for tid, info in track_results.items():
                if info['plate'] and (info['valid'] or cfg.get("video_show", "lues") != "valides"):
                    print(f"  >> ID={tid} | Plaque={info['plate']} | Validée={info['valid']}")

        out.write(display_frame)
        if not HEADLESS:
            cv2.imshow("ANPR — Live (q pour quitter)", display_frame)
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                break

        # Fichier en temps réel : défilement à la vitesse d'origine de la vidéo
        if paced:
            delay = t0 + frame_idx / fps - time.time()
            if delay > 0:
                time.sleep(delay)

    # Fichier en temps réel : on laisse quelques secondes aux lectures en cours.
    if paced:
        deadline = time.time() + 5
        while time.time() < deadline and not (frame_queue.empty() and ocr_queue.empty()):
            time.sleep(0.1)
        time.sleep(0.5)

    # Fichier en mode complet : on attend que les agents aient tout traité.
    if not realtime:
        print("[ANPR] Fin de la vidéo : les agents terminent les lectures en attente…")
        frame_queue.join()
        ocr_queue.join()

    # Véhicules encore dans le cadre à l'arrêt du flux : leur track n'expire
    # jamais tout seul, on les envoie donc explicitement ici.
    for track in tracker.flush_all():
        _report(track, api_registry, clock["t"], reported=reported)

    stop_event.set()
    for agent in agents:
        agent.join(timeout=2)
    cap.release()
    out.release()
    if not HEADLESS:
        cv2.destroyAllWindows()
    print(f"\n[ANPR] Vidéo sauvegardée : {out_path}")
    print(f"[ANPR] Images analysées par les agents : {stats['detections']} sur {frame_idx}")
    return True
