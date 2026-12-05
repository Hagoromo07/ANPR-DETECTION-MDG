"""
Vérité terrain textuelle et scénarios de dégradation (sections IV.2.3 et IV.2.6).

1) Gabarit de vérité terrain à remplir à la main :
     python experiments/degrade.py gabarit --split datasets_MGA/test --sortie eval/verite.csv
   Colonnes : image, verite (chaîne normalisée, sans espace), retenue (oui/non), motif.
   Une image est écartée (retenue = non) si la plaque est coupée, absente ou illisible.

2) Génération des six conditions (graine fixe 42) :
     python experiments/degrade.py generer --split datasets_MGA/test \
         --verite eval/verite.csv --sortie eval/conditions
   Produit eval/conditions/<condition>/<image> et eval/conditions/manifest.csv
   (16 plaques × 6 conditions = 96 lectures dans le mémoire).

Conditions :
  normale             aucune transformation
  occlusion_20/40/60  rectangles sombres couvrant 20, 40 ou 60 % de la plaque
  faible_luminosite   multiplication des pixels par un facteur → luminance moyenne < 40/255
  angle_defavorable   homographie (rotation 3D de 35° autour de l'axe vertical de la plaque)
"""
import glob
import os
import shutil

import cv2
import numpy as np

from _common import CONDITIONS, base_parser, read_csv, write_csv
from anpr_mas.plate_format import normalize

IMG_EXT = (".jpg", ".jpeg", ".png")


def list_images(split):
    d = os.path.join(split, "images") if os.path.isdir(os.path.join(split, "images")) else split
    return sorted(p for p in glob.glob(os.path.join(d, "*")) if p.lower().endswith(IMG_EXT))


def plate_box(img_path, shape):
    """Boîte de la plus grande plaque annotée (format YOLO : classe cx cy w h normalisés)."""
    lbl = img_path.replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}")
    lbl = os.path.splitext(lbl)[0] + ".txt"
    if not os.path.isfile(lbl):
        return None
    h, w = shape[:2]
    best = None
    for line in open(lbl):
        parts = line.split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = (float(v) for v in parts[1:5])
        box = ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
        if best is None or bw * bh > (best[2] - best[0]) * (best[3] - best[1]) / (w * h):
            best = box
    return best


def occlude(img, box, frac, rng):
    """Masque `frac` de la surface de la plaque par 1 à 3 rectangles verticaux sombres."""
    out = img.copy()
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    pw = max(1, x2 - x1)
    n = int(rng.integers(1, 4))
    widths = np.maximum(1, np.round(rng.dirichlet(np.ones(n)) * frac * pw)).astype(int)
    free = list(range(x1, x2))
    for wd in widths:                      # bandes sans chevauchement → surface masquée = frac
        starts = [s for s in free if all(c in free for c in range(s, min(s + wd, x2)))]
        if not starts:
            break
        s = int(rng.choice(starts))
        out[y1:y2, s:s + wd] = 0
        free = [c for c in free if not (s <= c < s + wd)]
    return out


def darken(img, target=35.0):
    mean = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
    f = min(1.0, target / max(mean, 1e-6))
    return np.clip(img.astype(np.float32) * f, 0, 255).astype(np.uint8)


def tilt(img, box, yaw_deg=35.0):
    """Rotation 3D du plan de l'image de yaw_deg autour de l'axe vertical passant par
    le centre de la plaque, puis projection perspective (homographie, warpPerspective)."""
    h, w = img.shape[:2]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    f = float(max(w, h))
    t = np.radians(yaw_deg)
    R = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    A = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]])           # pixel → plan centré sur la plaque
    M = np.column_stack([R[:, 0], R[:, 1], [0, 0, f]])           # plan tourné, placé à la profondeur f
    H = K @ M @ A
    return cv2.warpPerspective(img, H, (w, h), borderMode=cv2.BORDER_CONSTANT)


def degrade(img, box, condition, rng):
    if condition == "normale":
        return img.copy()
    if condition.startswith("occlusion_"):
        return occlude(img, box, int(condition.split("_")[1]) / 100.0, rng)
    if condition == "faible_luminosite":
        return darken(img)
    if condition == "angle_defavorable":
        return tilt(img, box)
    raise ValueError(condition)


def cmd_gabarit(args):
    rows = [{"image": os.path.basename(p), "verite": "", "retenue": "", "motif": ""}
            for p in list_images(args.split)]
    write_csv(args.sortie, rows)
    print(f"{len(rows)} images → {args.sortie} (à compléter à la main)")


def cmd_generer(args):
    imgs = {os.path.basename(p): p for p in list_images(args.split)}
    gt = [r for r in read_csv(args.verite) if r.get("retenue", "").strip().lower() in ("oui", "o", "1", "yes")]
    manifest = []
    for k, row in enumerate(gt):
        path = imgs.get(row["image"])
        if path is None:
            print(f"[!] image introuvable : {row['image']}")
            continue
        img = cv2.imread(path)
        box = plate_box(path, img.shape)
        if box is None:
            print(f"[!] pas d'annotation de plaque : {row['image']}")
            continue
        for ci, cond in enumerate(CONDITIONS):
            rng = np.random.default_rng([args.seed, k, ci])          # graine fixe (42)
            out = degrade(img, box, cond, rng)
            d = os.path.join(args.sortie, cond)
            os.makedirs(d, exist_ok=True)
            dst = os.path.join(d, row["image"])
            cv2.imwrite(dst, out)
            manifest.append({"id": os.path.splitext(row["image"])[0], "condition": cond,
                             "image": os.path.relpath(dst, args.sortie),
                             "verite": normalize(row["verite"]),
                             "boite": ";".join(f"{v:.1f}" for v in box)})
    write_csv(os.path.join(args.sortie, "manifest.csv"), manifest)
    shutil.copy(args.verite, os.path.join(args.sortie, "verite_source.csv"))
    print(f"{len(manifest)} lectures ({len(manifest) // len(CONDITIONS)} plaques × {len(CONDITIONS)} conditions)"
          f" → {args.sortie}/manifest.csv")


if __name__ == "__main__":
    p = base_parser("Vérité terrain et scénarios de dégradation")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gabarit")
    g.add_argument("--split", required=True)
    g.add_argument("--sortie", required=True)
    q = sub.add_parser("generer")
    q.add_argument("--split", required=True)
    q.add_argument("--verite", required=True)
    q.add_argument("--sortie", required=True)
    args = p.parse_args()
    args.seed = 42 if args.seed is None else args.seed
    {"gabarit": cmd_gabarit, "generer": cmd_generer}[args.cmd](args)
