"""
Protocole de messages entre agents (section III.3.2).

Un message est le quadruplet m = (type, émetteur → destinataire, charge,
horodatage), avec type ∈ {DET, LECT, CORR, REQ_DET, VAL} (éq. III.09-III.10) :

  DET      A_D → A_L : boîtes (b_k, s_k)
  LECT     A_L → A_C : lecture (ŷ, c) et indicateurs de qualité
  CORR     A_C → A_L : appliquer une correction a ∈ {a1, a2, a3}
  REQ_DET  A_C → A_D : re-détection ciblée (a4, a5) — canal de retour
  VAL      A_V → …   : verdict final

Enchaînements autorisés (protocole Π) : DET → LECT → CORR, puis
CORR → LECT, ou CORR/REQ_DET → DET, en boucle jusqu'à un VAL. Le pipeline
séquentiel est le cas particulier où aucun CORR n'est émis.
"""
import time
from dataclasses import dataclass, field

DET, LECT, CORR, REQ_DET, VAL = "DET", "LECT", "CORR", "REQ_DET", "VAL"
TYPES = (DET, LECT, CORR, REQ_DET, VAL)

# Transitions autorisées par le protocole Π (type précédent → types suivants)
ALLOWED_NEXT = {
    None: {DET},
    DET: {LECT},
    LECT: {CORR, REQ_DET, VAL},
    CORR: {LECT},
    REQ_DET: {DET},
    VAL: set(),
}


@dataclass
class Message:
    type: str
    sender: str
    receiver: str
    payload: dict = field(default_factory=dict)
    timestamp: float = field(default_factory=time.perf_counter)

    def __post_init__(self):
        if self.type not in TYPES:
            raise ValueError(f"Type de message inconnu : {self.type}")


class Conversation:
    """Trace des messages échangés pour une hypothèse de plaque.

    Vérifie que chaque message respecte le protocole Π, ce qui rend la
    boucle de correction observable (nombre de CORR / REQ_DET, durée)."""

    def __init__(self, plate_id=None):
        self.plate_id = plate_id
        self.messages = []

    def send(self, type_, sender, receiver, **payload):
        last = self.messages[-1].type if self.messages else None
        if type_ not in ALLOWED_NEXT[last]:
            raise RuntimeError(f"Protocole violé : {last} → {type_}")
        msg = Message(type_, sender, receiver, payload)
        self.messages.append(msg)
        return msg

    def count(self, type_):
        return sum(1 for m in self.messages if m.type == type_)

    def summary(self):
        return [(m.type, m.sender, m.receiver) for m in self.messages]
