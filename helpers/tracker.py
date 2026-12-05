"""
Tracker léger ByteTrack-like basé sur IoU.
Associe les détections entre frames par IoU + distance centroïde.
Agrège les lectures OCR par ID de véhicule pour un vote majoritaire.

Thread-safe : dans le pipeline multi-agents (voir media_utils.py), les
agents de détection appellent update_boxes() pendant que les agents OCR
appellent update_ocr() en parallèle, sur des threads différents.
"""
import threading
from datetime import datetime
from anpr_mas.config import load_config
from anpr_mas.plate_format import is_valid
from helpers.corrector import correct_plate, vote_plates

_FORMAT = load_config()["plate_format"]


def _iou(boxA, boxB):
    """Calcule l'IoU entre deux boîtes [x1,y1,x2,y2]."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])
    return inter / float(areaA + areaB - inter)


class VehicleTracker:
    """
    Tracker multi-véhicules avec mémoire OCR par ID.
    - Associe les détections par IoU (seuil 0.3)
    - Conserve un historique de N lectures OCR par véhicule
    - Retourne la plaque validée par vote majoritaire
    """

    def __init__(self, iou_threshold=0.3, max_age=30, ocr_buffer=10):
        self.iou_threshold = iou_threshold
        self.max_age        = max_age       # frames avant suppression du track
        self.ocr_buffer     = ocr_buffer    # nb de lectures OCR à conserver
        self._next_id       = 1
        self._tracks        = {}            # id → {box, age, ocr_history, best_plate}
        self._lock          = threading.RLock()

    def _match(self, detections):
        """Associe les détections courantes aux tracks existants par IoU (appelé sous verrou)."""
        track_ids  = list(self._tracks.keys())
        track_boxes = [self._tracks[t]['box'] for t in track_ids]

        assigned_det  = {}   # det_idx → track_id
        assigned_track = set()

        for di, (_, box) in enumerate(detections):
            best_iou, best_tid = 0, None
            for ti, tid in enumerate(track_ids):
                if tid in assigned_track:
                    continue
                iou = _iou(box, track_boxes[ti])
                if iou > best_iou:
                    best_iou, best_tid = iou, tid

            if best_iou >= self.iou_threshold:
                assigned_det[di]   = best_tid
                assigned_track.add(best_tid)

        return assigned_det

    def update_boxes(self, detections):
        """
        Agent de détection : associe/crée les tracks pour la frame courante.
        detections : liste de (label, [x1,y1,x2,y2])
        Retourne (assigned, boxes, finalized) :
          assigned  : dict {det_idx: track_id} — pour router les jobs OCR
          boxes     : dict {track_id: box} des tracks actifs cette frame
          finalized : liste des tracks qui viennent d'expirer (véhicule
                      sorti du cadre) — {'track_id', 'ocr_history'} — à
                      utiliser par l'appelant pour déclencher l'envoi API
                      une seule fois par véhicule, pas à chaque frame.
        """
        with self._lock:
            assigned = self._match(detections)

            finalized = []
            for tid in list(self._tracks.keys()):
                self._tracks[tid]['age'] += 1
                if self._tracks[tid]['age'] > self.max_age:
                    finalized.append({
                        'track_id': tid,
                        'ocr_history': self._tracks[tid]['ocr_history'],
                    })
                    del self._tracks[tid]

            boxes = {}
            for di, (label, box) in enumerate(detections):
                if di in assigned:
                    tid = assigned[di]
                    self._tracks[tid]['box'] = box
                    self._tracks[tid]['age'] = 0
                else:
                    tid = self._next_id
                    self._next_id += 1
                    self._tracks[tid] = {
                        'box': box,
                        'age': 0,
                        'ocr_history': [],
                        'best_plate': '',
                        'label': label,
                    }
                    assigned[di] = tid
                boxes[tid] = box

            return assigned, boxes, finalized

    def update_ocr(self, track_id, raw_text, snapshot=None):
        """Agent OCR : ajoute une lecture brute à l'historique d'un track et revote.
        snapshot : image du véhicule au moment de cette lecture ; elle est
        conservée (avec la date) quand cette lecture est celle retenue."""
        if not raw_text:
            return
        with self._lock:
            track = self._tracks.get(track_id)
            if track is None:   # le track a pu expirer avant la fin de l'OCR
                return
            history = track['ocr_history']
            history.append(raw_text)
            if len(history) > self.ocr_buffer:
                history.pop(0)
            track['best_plate'] = vote_plates(history)
            if snapshot is not None and track.get('snapshot_plate') != track['best_plate'] \
                    and correct_plate(raw_text)['corrected'] == track['best_plate']:
                track['snapshot'] = snapshot
                track['snapshot_plate'] = track['best_plate']
                track['ident_time'] = datetime.now()

    def confirmed(self, track_id, n):
        """Vrai si le véhicule a déjà n lectures valides identiques : inutile de relire sa plaque."""
        if n <= 0:
            return False
        with self._lock:
            track = self._tracks.get(track_id)
            if track is None:
                return False
            from collections import Counter
            from helpers.corrector import correct_plate
            valid = [r['corrected'] for r in map(correct_plate, track['ocr_history']) if r['valid']]
            return bool(valid) and Counter(valid).most_common(1)[0][1] >= n

    def flush_all(self):
        """Historique de tous les tracks encore actifs, utilisé à l'arrêt du
        traitement vidéo pour ne pas perdre les véhicules encore dans le
        cadre au moment où le flux s'arrête (ils n'expirent jamais seuls)."""
        with self._lock:
            return [
                {'track_id': tid, 'ocr_history': track['ocr_history']}
                for tid, track in self._tracks.items()
            ]

    def get_results(self):
        """Photo instantanée de tous les tracks actifs (non expirés), pour
        l'affichage. En pipeline multi-agents, la détection est asynchrone
        par rapport à la boucle d'affichage : filtrer sur age==0 rate
        quasiment toujours la fenêtre (un autre agent a déjà réincrémenté
        l'age avant l'appel), donc on affiche la dernière position connue
        de chaque track tant qu'il n'a pas expiré (déjà purgé par max_age
        dans update_boxes)."""
        with self._lock:
            return {
                tid: {
                    'box':   track['box'],
                    'plate': track['best_plate'],
                    'valid': is_valid(track['best_plate'], _FORMAT),
                    'snapshot': track.get('snapshot'),
                    'ident_time': track.get('ident_time'),
                }
                for tid, track in self._tracks.items()
            }
