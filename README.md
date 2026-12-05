# ANPR multi-agent — plaques malgaches

Reconnaissance automatique de plaques d'immatriculation (YOLO11 + OCR), organisée en architecture multi-agent (perception, OCR, validation, correction, zones, mémoire, orchestrateur). Fonctionne sur des images, des vidéos, des flux RTSP/HTTP et des liens YouTube.

## 1. Prérequis

- Python 3.11
- macOS, Linux ou Windows (CPU suffisant ; GPU / Apple `mps` optionnels)
- Des poids YOLO :
  - fournis dans `models/bestA_openvino_model/` (modèle OpenVINO, utilisé par défaut)
  - ou un autre modèle (par exemple `best.pt`) à passer avec `--weights`

## 2. Installation

```bash
git clone https://github.com/Hagoromo07/ANPR-DETECTION-MDG.git
cd ANPR-DETECTION-MDG

python3.11 -m venv venv
source venv/bin/activate          # Windows : venv\Scripts\activate

python -m pip install -U pip
python -m pip install -r requirements.txt

# Recommandé : OCR spécialisé plaques (utilisé par défaut, sinon repli sur EasyOCR)
python -m pip install fast-plate-ocr "onnxruntime==1.23.2"

# Nécessaire pour le modèle par défaut (OpenVINO)
python -m pip install openvino
```

## 3. Lancer le projet

Point d'entrée unique : `deploy.py`. Les résultats sont écrits dans `output/`.

### Images

```bash
# Une image ou un dossier d'images (architecture multi-agent, politique adaptative)
python deploy.py img/img1.png
python deploy.py mon_dossier/

# Variantes
python deploy.py photo.jpg --mode sequentiel        # pipeline séquentiel de référence
python deploy.py photo.jpg --strategie fixe         # aussi : adaptatif, aleatoire, tout, aucune
python deploy.py photo.jpg --zones 4                # 4 Agents de Zone en parallèle
python deploy.py photo.jpg --format libre           # sans contrainte de format malgache
```

Sortie : `output/result_<nom_image>` + les plaques lues dans le terminal.

### Vidéos

```bash
python deploy.py ma_video.mp4
```

Une fenêtre affiche le traitement en direct : **`q`** ou **`Échap`** pour quitter. La vidéo annotée est enregistrée dans `output/result_<nom>.mp4`, les captures de plaques dans `output/captures/`.

### YouTube et flux

```bash
# Lecture en ligne (sans téléchargement), 2 minutes à partir de 1:00
python deploy.py "https://youtu.be/XXXXXXXX" --debut 60 --duree 120

# Télécharger d'abord la vidéo dans input/youtube/
python deploy.py "https://youtu.be/XXXXXXXX" --telecharger

# Caméra IP
python deploy.py "rtsp://utilisateur:motdepasse@192.168.1.10/stream"
```

Si YouTube refuse : `python -m pip install -U yt-dlp`, ou ajouter `--cookies-navigateur chrome` (ou `safari`, `firefox`).

### Options utiles

| Option | Rôle | Défaut |
|---|---|---|
| `--weights` | Poids YOLO (`.pt` ou dossier OpenVINO) | `models/bestA_openvino_model` |
| `--seuil` | Seuil de détection YOLO | `0.35` |
| `--masque-bas` | Part basse de l'image ignorée (tableau de bord, texte incrusté) ; `0` pour tout garder | `0.25` |
| `--imgsz` | Résolution de détection (1280 recommandé avec `bestA`) | celle du modèle |
| `--tuiles` | Vidéo : détection en 4 morceaux (plaques lointaines, plus lent) | non |
| `--ocr` | `fast-plate-ocr` ou `easyocr` | `fast-plate-ocr` |
| `--device` | `cpu`, `mps`, `0`… | automatique |
| `--complet` / `--pas N` | Vidéo : aucune image sautée / détection 1 image sur N | temps réel / 3 |
| `--afficher` | Vidéo : `lues`, `valides` ou `tout` | `lues` |
| `--cadres` | Vidéo : cadres sur l'image au lieu du panneau latéral | non |

Liste complète : `python deploy.py --help`.

## 4. Configuration (facultatif)

Les paramètres par défaut sont dans [anpr_mas/config.py](anpr_mas/config.py). Pour les modifier sans toucher au code, créer un `config.yaml` à la racine :

```yaml
mas:
  weights: best.pt         # autre modèle que celui par défaut
  tau_D: 0.55

api:                     # envoi des plaques détectées vers une API externe
  enabled: false
  url: "https://exemple.com/plates"
  api_key: ""
  timeout: 5
```

La partie `api` peut aussi être fournie par variables d'environnement : `ANPR_API_ENABLED`, `ANPR_API_URL`, `ANPR_API_KEY`, `ANPR_API_TIMEOUT`.

La politique adaptative apprise est lue dans `models/politique.json`. Si ce fichier n'existe pas, des gains *a priori* sont utilisés (voir `experiments/train_policy.py`).

## 5. Tests

Les tests utilisent des modèles simulés : ils ne nécessitent pas de poids YOLO.

```bash
python tests/test_logique.py
# ou, si pytest est installé :
python -m pytest tests/
```

## 6. Expérimentations

Scripts du chapitre IV du mémoire, dans `experiments/` :

```bash
python experiments/degrade.py gabarit --split datasets_MGA/test --sortie eval/verite.csv
python experiments/degrade.py generer --split datasets_MGA/test --verite eval/verite.csv --sortie eval/conditions
python experiments/train_policy.py --apprentissage eval/app/manifest.csv --calibration eval/cal/manifest.csv --sortie models/politique.json --device cpu
python experiments/evaluate.py --manifest eval/conditions/manifest.csv --sortie eval/resultats.csv --device cpu
python experiments/stats.py --resultats eval/resultats.csv --sortie eval/rapport
python experiments/latency.py --manifest eval/conditions/manifest.csv --condition normale --runs 48 --device cpu --sortie eval/latence
```

Ces scripts demandent le jeu de données `datasets_MGA/`, qui n'est pas inclus.

Le notebook `retrain_yolo_colab.ipynb` permet de réentraîner le détecteur sur Google Colab à partir de `best.pt`.

## 7. Structure

```
deploy.py                  point d'entrée (images, vidéos, flux)
anpr_mas/                  architecture multi-agent (agents, décision, zones, format de plaque)
helpers/                   modèle YOLO, OCR, suivi vidéo, client API
models/                    poids YOLO (bestA_openvino_model/) et politique apprise
experiments/               scripts d'évaluation du mémoire
tests/                     tests avec modèles simulés
img/                       images d'exemple
input/                     vidéos téléchargées (non versionné)
output/                    résultats (non versionné, créé au lancement)
```
