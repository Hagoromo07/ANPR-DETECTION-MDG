"""
Point d'entrée ANPR.

Images (fichier ou dossier) :
  python deploy.py input/                                 architecture multi-agent, politique adaptative
  python deploy.py img.jpg --mode sequentiel              pipeline séquentiel de référence (f_seq)
  python deploy.py img.jpg --strategie fixe               π_fix (aussi : aucune, aleatoire, tout)
  python deploy.py img.jpg --zones 4                      4 Agents de Zone en parallèle
  python deploy.py img.jpg --format libre                 sans contrainte de format malgache

Vidéos et flux (fichier .mp4/.avi/.mov/.mkv, URL RTSP/RTMP/HTTP, YouTube) :
  python deploy.py video.mp4                              pipeline vidéo avec suivi et vote majoritaire
  python deploy.py "https://youtu.be/…" --debut 60 --duree 120
      YouTube : lecture en ligne sans téléchargement (720p max, --hauteur), traitement
      de 2 minutes à partir de 1:00 ; --telecharger pour passer par un fichier local
  python deploy.py video.mp4 --masque-bas 0.25 --seuil 0.30
      caméra embarquée : ignore le quart bas (tableau de bord, texte incrusté)
  python deploy.py video.mp4 --weights bestA.pt --imgsz 1280 --tuiles
      plaques lointaines : résolution 1280 et découpage de l'image en 4 morceaux

Les paramètres par défaut sont ceux du mémoire (anpr_mas/config.py) ; la
section « mas » de config.yaml permet de les modifier.
"""
import argparse
import os
import re
import sys

import cv2

IMG_EXT = ('.jpg', '.jpeg', '.png')
VID_EXT = ('.mp4', '.avi', '.mov', '.mkv')


def is_url(path):
    return bool(re.match(r'^(https?|rtsp|rtmp)://', path))


def stream_youtube(url, max_height=720, cookies_browser=None):
    """Adresse de lecture directe (sans téléchargement) d'une vidéo YouTube.

    On demande en priorité le format HLS (m3u8, flux découpé en petits
    morceaux), qu'OpenCV/FFmpeg lit directement ; le format DASH utilisé
    pour le téléchargement, lui, n'est pas lisible en direct par OpenCV.
    Renvoie (adresse, infos) ou (None, None)."""
    import yt_dlp
    h = int(max_height)
    opts = {
        "format": (f"best[protocol^=m3u8][height<={h}]/best[protocol^=m3u8]"
                   f"/best[ext=mp4][acodec!=none][vcodec!=none][height<={h}]"),
        "noplaylist": True, "quiet": True, "no_warnings": True,
    }
    if cookies_browser:
        opts["cookiesfrombrowser"] = (cookies_browser,)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
        print(f"[ANPR] Lecture en ligne : « {info.get('title', '')[:60]} » "
              f"({info.get('height')}p, {info.get('protocol')}, {info.get('duration')} s)")
        return info["url"], info
    except Exception as e:
        print(f"[ANPR] Lecture en ligne impossible : {str(e)[:200]}")
        return None, None


def download_youtube(url, max_height=720, cookies_browser=None):
    """Télécharge la vidéo YouTube dans input/youtube/ et renvoie le chemin local.

    OpenCV ne sait pas lire directement les flux googlevideo renvoyés par
    yt-dlp (en-têtes HTTP propres au client YouTube) : on passe donc par un
    fichier local. On prend la piste vidéo seule (pas besoin de ffmpeg pour
    fusionner l'audio), en MP4/H.264, limitée à max_height pixels de haut.
    Un fichier déjà téléchargé est réutilisé."""
    import yt_dlp
    h = int(max_height)
    ydl_opts = {
        "format": (f"bestvideo[height<={h}][ext=mp4][vcodec^=avc1]/bestvideo[height<={h}][ext=mp4]"
                   f"/best[height<={h}][ext=mp4]/best[height<={h}]"),
        "outtmpl": os.path.join("input", "youtube", "%(id)s_%(height)sp.%(ext)s"),
        "noplaylist": True,
        # YouTube coupe (HTTP 403) les longues requêtes : téléchargement par
        # morceaux de 10 Mo, avec reprise du fichier .part et nouvelles tentatives.
        "http_chunk_size": 10 * 1024 * 1024,
        "continuedl": True,
        "retries": 10,
        "fragment_retries": 10,
        "quiet": False,
        "no_warnings": True,
    }
    if cookies_browser:
        ydl_opts["cookiesfrombrowser"] = (cookies_browser,)
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            path = ydl.prepare_filename(info)
    except yt_dlp.utils.DownloadError as e:
        print(f"\n[ERREUR] Téléchargement YouTube impossible : {e}")
        print("  1. Mets yt-dlp à jour :  python -m pip install -U yt-dlp")
        print("  2. Relance la commande (le téléchargement reprend où il s'est arrêté).")
        print("  3. Sinon, ajoute --cookies-navigateur chrome (ou safari).")
        sys.exit(1)
    print(f"[ANPR] Vidéo YouTube : {path} ({info.get('height')}p, {info.get('duration')} s)")
    return path


def _ocr_engine(args):
    """Moteur OCR demandé ; repli sur EasyOCR si fast-plate-ocr n'est pas installé."""
    if args.ocr == "easyocr":
        return "easyocr"
    try:
        import fast_plate_ocr  # noqa: F401
        import onnxruntime     # noqa: F401
        return "fast_plate_ocr"
    except ImportError:
        print("[ANPR] fast-plate-ocr n'est pas installé : lecture avec EasyOCR.")
        print('       Pour l\'installer : python -m pip install fast-plate-ocr "onnxruntime==1.23.2"')
        return "easyocr"


def run_images(paths, args, output_dir):
    from anpr_mas.config import load_config
    from anpr_mas.render import draw
    from helpers.api_client import send_detection

    print(f"[ANPR] Seuil de détection {args.seuil}, bande basse ignorée {100 * args.masque_bas:.0f} % "
          f"(--seuil / --masque-bas pour changer).")
    cfg = load_config({"ocr_engine": _ocr_engine(args), "tau_D": args.seuil, "imgsz": args.imgsz, "zones": args.zones, "plate_format": args.format, "weights": args.weights,
                       "device": args.device, "budget_ms": args.budget})
    if args.mode == "sequentiel":
        from anpr_mas.sequential import SequentialPipeline
        engine = SequentialPipeline(cfg)
        run = lambda img, src: engine.process(img, source=src)          # noqa: E731
        close = lambda: None                                            # noqa: E731
    else:
        from anpr_mas.agents.orchestrator_agent import OrchestratorAgent
        engine = OrchestratorAgent(cfg)
        if cfg["zones"] == 1 and not engine.local.models.trained:
            print("[ANPR] Politique non apprise (models/politique.json absent) : gains a priori utilisés.")
            print("       Voir experiments/train_policy.py.")
        run = lambda img, src: engine.process(img, strategy=args.strategie, source=src)  # noqa: E731
        close = engine.close

    try:
        for path in paths:
            frame = cv2.imread(path)
            if frame is None:
                print(f"[ERROR] Impossible de lire : {path}")
                continue
            out = run(frame, path)
            if args.masque_bas:
                y_lim = frame.shape[0] * (1 - args.masque_bas)
                out["results"] = [r for r in out["results"] if (r["box"][1] + r["box"][3]) / 2 < y_lim]
            print(f"\n[ANPR] {path} — {len(out['results'])} plaque(s), {out['latency_ms']:.0f} ms")
            if not out["results"]:
                _hint_threshold(frame, cfg)
            for r in out["results"]:
                actions = " → ".join(r["actions"]) or "aucune"
                print(f"   {r['output'] or '⊥'} | statut={r['status']} | p={r['best_p']:.2f} "
                      f"| corrections={actions}")
                if r["output"]:
                    send_detection(r["output"], r["status"] == "accepté", source="image")
            dst = os.path.join(output_dir, f"result_{os.path.basename(path)}")
            cv2.imwrite(dst, draw(frame, out["results"], out.get("zones")))
            print(f"[ANPR] Résultat sauvegardé : {dst}")
    finally:
        close()


def _hint_threshold(frame, cfg):
    """Aucune plaque au-dessus du seuil : indique les candidats plus faibles."""
    from anpr_mas.agents.perception_agent import PerceptionAgent
    try:
        low = PerceptionAgent(cfg).detect(frame, tau=0.25)
    except Exception:
        return
    if low:
        best = max(s for _, s in low)
        print(f"   Aucune plaque au-dessus du seuil {cfg['tau_D']}, mais {len(low)} candidat(s) "
              f"jusqu'à {best:.2f}. Essaie --seuil {max(0.25, round(best - 0.05, 2))}"
              f" (le mémoire utilise 0,55 avec les poids MGA_02).")


def run_video(source, args, live=None, name=None):
    from helpers import yolo_model
    from helpers.media_utils import process_video
    yolo_model._CFG["ocr_engine"] = _ocr_engine(args)
    if args.weights:
        yolo_model._CFG["weights"] = args.weights
    if args.seuil is not None:
        yolo_model._CFG["video_tau_D"] = args.seuil
    if args.masque_bas is not None:
        yolo_model._CFG["video_mask_bottom"] = args.masque_bas
    if args.imgsz:
        yolo_model._CFG["video_imgsz"] = args.imgsz
    if args.tuiles:
        yolo_model._CFG["video_tiles"] = True
    if args.pas:
        yolo_model._CFG["video_stride"] = args.pas
    if args.complet:
        yolo_model._CFG["video_mode"] = "complet"
    if args.agents:
        yolo_model._CFG["video_detect_agents"] = args.agents
    if args.intervalle is not None:
        yolo_model._CFG["video_dedup_minutes"] = args.intervalle
    if args.cadres:
        yolo_model._CFG["video_style"] = "cadres"
    if args.afficher:
        yolo_model._CFG["video_show"] = args.afficher
        import helpers.ocr_utils as _ou
        _ou._SHOW = args.afficher
    c = yolo_model._CFG
    print(f"[ANPR] Vidéo : poids {c['weights']}, seuil {c['video_tau_D']}, {c['video_imgsz'] or 'auto'} px, "
          f"tuiles {'oui' if c['video_tiles'] else 'non'}, bande basse ignorée {100 * c['video_mask_bottom']:.0f} %")
    model, classes = yolo_model.load_model()
    return process_video(source, model, classes, "./output", start_s=args.debut, duration_s=args.duree,
                         live=live, name=name)


def anpr(path, args):
    output_dir = "./output"
    os.makedirs(output_dir, exist_ok=True)

    if is_url(path):
        is_youtube = bool(re.search(r'(youtube\.com|youtu\.be)', path))
        if not is_youtube:
            run_video(path, args)
            return
        if not args.telecharger:
            # Par défaut : lecture directe du lien, sans téléchargement
            stream_url, info = stream_youtube(path, args.hauteur, args.cookies_navigateur)
            if stream_url and run_video(stream_url, args, live=bool(info.get("is_live")),
                                        name=f"youtube_{info.get('id', 'video')}"):
                return
            print("[ANPR] Repli : téléchargement de la vidéo (option --telecharger pour le faire directement).")
        run_video(download_youtube(path, args.hauteur, args.cookies_navigateur), args)
    elif os.path.isdir(path):
        images = sorted(os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(IMG_EXT))
        if not images:
            print("No images found in folder.")
            return
        run_images(images, args, output_dir)
    elif os.path.isfile(path):
        ext = os.path.splitext(path)[1].lower()
        if ext in IMG_EXT:
            run_images([path], args, output_dir)
        elif ext in VID_EXT:
            run_video(path, args)
        else:
            print(f"Unsupported file type: {ext}")
    else:
        print("Invalid path. Please provide a valid folder, image, video file, or stream URL.")


def parse_args(argv):
    p = argparse.ArgumentParser(description="ANPR multi-agent — plaques malgaches")
    p.add_argument("path", help="dossier, image, vidéo ou URL de flux")
    p.add_argument("--mode", choices=["multi-agent", "sequentiel"], default="multi-agent")
    p.add_argument("--strategie", choices=["adaptatif", "fixe", "aleatoire", "tout", "aucune"],
                   default="adaptatif")
    p.add_argument("--zones", type=int, choices=[1, 2, 4])
    p.add_argument("--format", choices=["mg", "libre"])
    p.add_argument("--weights")
    p.add_argument("--device", help="cpu, mps, 0…")
    p.add_argument("--budget", type=float, help="budget de latence Λ en ms")
    p.add_argument("--ocr", choices=["fast-plate-ocr", "easyocr"], default="fast-plate-ocr",
                   help="moteur de lecture (fast-plate-ocr par défaut ; easyocr = moteur du mémoire)")
    p.add_argument("--seuil", type=float, default=0.35,
                   help="seuil de détection YOLO (0,35 par défaut ; le mémoire utilise 0,55 avec MGA_02)")
    p.add_argument("--masque-bas", type=float, default=0.25,
                   help="fraction basse de l'image ignorée (0,25 par défaut ; 0 pour tout garder)")
    p.add_argument("--imgsz", type=int, help="résolution de détection (1280 recommandé avec bestA.pt)")
    p.add_argument("--tuiles", action="store_true",
                   help="vidéo : détection sur 4 morceaux de l'image (plaques lointaines, plus lent)")
    p.add_argument("--afficher", choices=["lues", "valides", "tout"],
                   help="vidéo : plaques affichées — lues (défaut : tout texte lu, orange si hors format), "
                        "valides (format malgache seulement), tout (+ véhicules pas encore lus)")
    p.add_argument("--agents", type=int, help="vidéo : nombre d'agents de détection en parallèle (6 par défaut, réduit si la mémoire manque)")
    p.add_argument("--intervalle", type=float,
                   help="vidéo : minutes pendant lesquelles un véhicule déjà enregistré est ignoré (5 par défaut)")
    p.add_argument("--cadres", action="store_true",
                   help="vidéo : cadres sur l'image au lieu du panneau latéral des plaques")
    p.add_argument("--complet", action="store_true",
                   help="fichier vidéo : aucune image sautée (plus de plaques lues, affichage moins fluide)")
    p.add_argument("--pas", type=int,
                   help="mode complet : détection 1 image sur N (3 par défaut ; plus grand = plus rapide)")
    p.add_argument("--debut", type=float, default=0.0, help="vidéo : position de départ en secondes")
    p.add_argument("--duree", type=float, help="vidéo : durée maximale traitée en secondes")
    p.add_argument("--telecharger", action="store_true",
                   help="YouTube : télécharger la vidéo avant traitement au lieu de la lire en ligne")
    p.add_argument("--hauteur", type=int, default=720, help="YouTube : résolution maximale téléchargée")
    p.add_argument("--cookies-navigateur", help="YouTube : chrome, safari ou firefox, si YouTube demande une connexion")
    return p.parse_args(argv)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        a = parse_args(sys.argv[1:])
        anpr(a.path, a)
    else:
        print("Usage: python deploy.py <folder_path | image_path | video_path | stream_url> [options]")
        print("       python deploy.py --help")
