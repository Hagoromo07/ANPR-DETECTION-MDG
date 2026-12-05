"""
Registre des plaques déjà enregistrées.

Un véhicule n'est enregistré qu'une fois dans une fenêtre de temps (5 min
par défaut, en temps de la vidéo) : s'il réapparaît (feu rouge, embouteillage,
véhicule perdu puis retrouvé par le suivi), il n'est ni réaffiché dans le
panneau ni renvoyé à l'API. Deux lectures qui ne diffèrent que d'un
caractère (3845TBG / 3845TBC) sont considérées comme la même plaque : ce
sont presque toujours des erreurs d'OCR sur le même véhicule.
"""
import threading

from anpr_mas.metrics import levenshtein


class PlateRegistry:
    def __init__(self, window_s=300.0, max_dist=1):
        self.window_s = float(window_s)
        self.max_dist = int(max_dist)
        self._last = {}                 # plaque → dernier instant d'enregistrement (s)
        self._lock = threading.Lock()

    def _match(self, plate, t):
        for p, t0 in self._last.items():
            if t - t0 < self.window_s and (p == plate or (
                    abs(len(p) - len(plate)) <= self.max_dist and levenshtein(p, plate) <= self.max_dist)):
                return p
        return None

    def seen(self, plate, t):
        """Vrai si une plaque identique ou très proche a été enregistrée il y a moins de window_s."""
        with self._lock:
            return self._match(plate, t) is not None

    def register(self, plate, t):
        """Enregistre la plaque. Renvoie False (et n'enregistre rien) si c'est un doublon."""
        if not plate:
            return False
        with self._lock:
            if self._match(plate, t) is not None:
                return False
            self._last[plate] = t
            return True

    def replace(self, old, new, t):
        """Lecture corrigée d'un même véhicule : la nouvelle valeur remplace l'ancienne."""
        with self._lock:
            self._last.pop(old, None)
            self._last[new] = t
