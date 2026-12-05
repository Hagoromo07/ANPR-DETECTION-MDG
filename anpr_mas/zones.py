"""
Partition de l'image en zones avec recouvrement et fusion des détections
(sections III.4.1 et III.4.2).

Z_ij = [i·s_x, (i+1)·s_x + ρ_x] × [j·s_y, (j+1)·s_y + ρ_y] ∩ Ω   (éq. III.13)

Proposition 1 : si ρ_x ≥ w_max et ρ_y ≥ h_max, toute plaque est entièrement
contenue dans au moins une zone.

B = NMS(⋃_j φ_j(B_j), τ_IoU)   (éq. III.14)
"""
from anpr_mas.agents.perception_agent import iou

GRIDS = {1: (1, 1), 2: (2, 1), 4: (2, 2)}


def grid_for(m):
    if m in GRIDS:
        return GRIDS[m]
    raise ValueError("Nombre de zones pris en charge : 1, 2 ou 4")


def partition(width, height, m, overlap):
    """Renvoie la liste des zones (x1, y1, x2, y2). `overlap` est ρ, en
    fraction de la largeur et de la hauteur de l'image (ou en pixels si > 1)."""
    mx, my = grid_for(m)
    sx, sy = width / mx, height / my
    rx = overlap if overlap > 1 else overlap * width
    ry = overlap if overlap > 1 else overlap * height
    zones = []
    for j in range(my):
        for i in range(mx):
            x1, y1 = i * sx, j * sy
            x2 = width if i == mx - 1 else min(width, (i + 1) * sx + rx)
            y2 = height if j == my - 1 else min(height, (j + 1) * sy + ry)
            zones.append((int(x1), int(y1), int(round(x2)), int(round(y2))))
    return zones


def contains(zone, box):
    return zone[0] <= box[0] and zone[1] <= box[1] and box[2] <= zone[2] and box[3] <= zone[3]


def owner_zone(zones, box):
    """Zone qui contient entièrement la boîte (la première), sinon celle qui la recouvre le plus."""
    for j, z in enumerate(zones):
        if contains(z, box):
            return j

    def overlap_area(z):
        w = max(0.0, min(z[2], box[2]) - max(z[0], box[0]))
        h = max(0.0, min(z[3], box[3]) - max(z[1], box[1]))
        return w * h
    return max(range(len(zones)), key=lambda j: overlap_area(zones[j]))


def fuse(detections, tau_iou):
    """NMS sur l'union des détections ramenées en coordonnées globales : en cas
    de doublon, on garde la boîte de plus fort score."""
    kept = []
    for box, score in sorted(detections, key=lambda d: -d[1]):
        if all(iou(box, k[0]) < tau_iou for k in kept):
            kept.append((box, score))
    return kept
