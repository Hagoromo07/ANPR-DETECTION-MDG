"""
Agent de Validation A_V (Tableau III.2).

  • normalise la lecture et applique la table de confusion (I.8)
  • verdict du pipeline séquentiel V(ŷ, c) : accepté si ŷ ∈ L et c ≥ τ_c (éq. III.03)
  • décision finale de la boucle (éq. III.36) : la meilleure lecture est
    délivrée si p_t* ≥ p*, sinon abstention (⊥)
  • statut « incertain » si la paire W/H ne peut pas être tranchée
"""
from anpr_mas.config import p_star
from anpr_mas.plate_format import apply_confusion_rules

ACCEPTE, REJETE, ABSTENTION, INCERTAIN = "accepté", "rejeté", "abstention", "incertain"


class ValidationAgent:
    name = "A_V"

    def __init__(self, cfg):
        self.cfg = cfg
        self.p_star = p_star(cfg)

    def check(self, raw_text):
        """Normalisation + table de confusion → {text, valid, substitutions, ambiguous}."""
        return apply_confusion_rules(raw_text, self.cfg["plate_format"])

    def verdict_seq(self, text, valid, conf):
        """V(ŷ, c) du pipeline séquentiel (éq. III.03)."""
        return ACCEPTE if valid and conf >= self.cfg["tau_c"] else REJETE

    def final(self, best_text, best_p, ambiguous=False):
        """Décision finale de la boucle (éq. III.36) → (sortie, statut)."""
        if best_p < self.p_star or not best_text:
            return None, ABSTENTION
        if ambiguous:
            return best_text, INCERTAIN
        return best_text, ACCEPTE
