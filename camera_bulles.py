"""
Détection de bulles EN TEMPS RÉEL depuis la caméra (webcam ou caméra USB).

Lancer :
    python camera_bulles.py                 # webcam par défaut
    python camera_bulles.py --camera 1      # autre caméra (USB, microscope...)
    python camera_bulles.py --source video.mp4   # tester sur une vidéo
    python camera_bulles.py --source bulles.jpg  # tester sur une image
    python camera_bulles.py --poids best.pt      # utiliser un modèle YOLO entraîné
    python camera_bulles.py --calc 480           # plus rapide si l'ordinateur est lent

Touches pendant la vidéo :
    m : changer de méthode (Watershed / Hough / YOLO si --poids)
    i : inverser (bulles claires sur fond sombre <-> bulles sombres sur fond clair)
    s : enregistrer une capture (capture_XXX.png)
    q ou Échap : quitter

Les curseurs de la fenêtre "Reglages" permettent d'ajuster la détection en direct.
"""
import argparse
import time
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import regionprops
from skimage.segmentation import watershed

FEN = "Detection de bulles"
REG = "Reglages"


def rien(_):
    pass


def creer_curseurs():
    cv2.namedWindow(REG, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(REG, 420, 300)
    cv2.createTrackbar("Sensibilite (Hough)", REG, 25, 100, rien)  # bas = plus de bulles
    cv2.createTrackbar("Rayon min", REG, 2, 100, rien)
    cv2.createTrackbar("Rayon max", REG, 40, 300, rien)
    cv2.createTrackbar("Ecart min", REG, 6, 100, rien)
    cv2.createTrackbar("Contraste", REG, 12, 60, rien)  # haut = seulement les bulles bien visibles
    cv2.createTrackbar("Confiance YOLO %", REG, 25, 100, rien)


def lire(nom):
    return cv2.getTrackbarPos(nom, REG)


def pretraiter(frame, inverser):
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if inverser:
        gris = 255 - gris
    # égalisation locale : compense un éclairage non uniforme
    gris = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gris)
    return cv2.GaussianBlur(gris, (5, 5), 1.0)


def detecter_hough(gris, sensib, rmin, rmax, ecart):
    c = cv2.HoughCircles(gris, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(1, ecart),
                         param1=80, param2=max(1, sensib),
                         minRadius=rmin, maxRadius=max(rmin + 1, rmax))
    return [] if c is None else [(x, y, r) for x, y, r in c[0]]


def detecter_watershed(frame, contraste, rmin, rmax, inverser, largeur_calc=640):
    """Bords des bulles plus sombres que le fond local -> remplissage -> séparation par watershed.
    Les amas fusionnés (formes non rondes) sont repris par Hough."""
    H, W = frame.shape[:2]
    f = min(1.0, largeur_calc / W)  # on calcule sur une image réduite pour aller vite
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if f < 1:
        g = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    if inverser:
        g = 255 - g
    rmin_c, rmax_c = max(1.0, rmin * f), max(3.0, rmax * f)
    # fond local (éclairage) : une fermeture morphologique efface les bords sombres des bulles
    k = max(3, int(2 * rmax_c / 4)) | 1
    petit = cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    fond = cv2.morphologyEx(petit, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    fond = cv2.GaussianBlur(cv2.resize(fond, (g.shape[1], g.shape[0])), (0, 0), 3)
    m = cv2.subtract(fond, g) > contraste
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
    brut = m
    m = ndi.binary_fill_holes(m)
    # trous remplis = intérieurs de bulles ; une zone qui en contient plusieurs est un amas
    trous, _ = ndi.label(m & ~brut)
    d = ndi.distance_transform_edt(m)
    lab, _ = ndi.label(m)
    pics = peak_local_max(d, min_distance=3, threshold_abs=rmin_c, labels=lab, exclude_border=False)
    mk = np.zeros(d.shape, np.int32)
    if len(pics):
        mk[tuple(pics.T)] = np.arange(1, len(pics) + 1)
    et = watershed(-d, mk, mask=m)

    bulles, gris_lisse = [], None
    for rp in regionprops(et):
        if rp.area < np.pi * rmin_c ** 2:
            continue
        y, x = rp.centroid
        r = rp.equivalent_diameter_area / 2
        sl = rp.slice
        t = trous[sl][rp.image]
        n_trous = len(np.unique(t[t > 0]))
        if n_trous <= 1 and r <= rmax_c:
            bulles.append((x / f, y / f, r / f))
        elif r > 2 * rmin_c:  # amas : on cherche les cercles à l'intérieur avec Hough
            if gris_lisse is None:
                gris_lisse = cv2.GaussianBlur(g, (3, 3), 0.8)
            y0, x0, y1, x1 = rp.bbox
            roi = gris_lisse[y0:y1, x0:x1]
            c = cv2.HoughCircles(roi, cv2.HOUGH_GRADIENT, dp=1, minDist=max(2, int(rmin_c * 2)),
                                 param1=80, param2=18, minRadius=int(rmin_c), maxRadius=int(rmax_c))
            if c is not None:
                for cx, cy, cr in c[0]:
                    if et[min(int(cy + y0), et.shape[0] - 1), min(int(cx + x0), et.shape[1] - 1)] == rp.label:
                        bulles.append(((cx + x0) / f, (cy + y0) / f, cr / f))
    return supprimer_doublons(bulles)


def supprimer_doublons(bulles, chevauchement=0.6):
    """Garde la plus grosse bulle quand deux centres sont trop proches (calcul vectorisé)."""
    if len(bulles) < 2:
        return bulles
    b = np.array(sorted(bulles, key=lambda t: -t[2]), dtype=np.float32)
    d2 = (b[:, None, 0] - b[None, :, 0]) ** 2 + (b[:, None, 1] - b[None, :, 1]) ** 2
    seuil = (chevauchement * np.maximum(b[:, None, 2], b[None, :, 2])) ** 2
    conflit = np.triu(d2 <= seuil, k=1)
    garde = np.ones(len(b), bool)
    for i in range(len(b)):
        if garde[i]:
            garde[conflit[i]] = False
    return [tuple(v) for v in b[garde]]


def detecter_yolo(modele, frame, conf):
    res = modele.predict(frame, conf=conf, imgsz=960, max_det=2000, verbose=False)[0]
    out = []
    for x0, y0, x1, y1 in res.boxes.xyxy.cpu().numpy():
        out.append(((x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 2))
    return out


def ouvrir_source(a):
    if a.source:
        if a.source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
            img = cv2.imread(a.source)
            if img is None:
                raise SystemExit(f"Image introuvable : {a.source}")
            return None, img
        cap = cv2.VideoCapture(a.source)
    else:
        # CAP_DSHOW : ouverture plus rapide et fiable sous Windows
        cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(a.camera)
        if not cap.isOpened():
            cap = cv2.VideoCapture(a.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.largeur)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.hauteur)
    if not cap.isOpened():
        raise SystemExit("Impossible d'ouvrir la caméra/vidéo. Essayez --camera 1 ou vérifiez qu'aucune autre "
                         "application (Teams, Zoom...) ne l'utilise.")
    return cap, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--source", default=None, help="vidéo ou image à la place de la caméra")
    ap.add_argument("--poids", default=None, help="modèle YOLO entraîné (best.pt)")
    ap.add_argument("--largeur", type=int, default=1280)
    ap.add_argument("--hauteur", type=int, default=720)
    ap.add_argument("--inverser", action="store_true")
    ap.add_argument("--calc", type=int, default=640,
                    help="largeur de calcul (plus petit = plus rapide, ex. 480 ; plus grand = plus précis)")
    ap.add_argument("--test", action="store_true", help="traite une image et enregistre, sans fenêtre")
    a = ap.parse_args()

    modele = None
    methodes = ["Watershed", "Hough"]
    if a.poids:
        from ultralytics import YOLO
        modele = YOLO(a.poids)
        methodes.append("YOLO")
    mode = methodes.index("YOLO") if modele else 0
    inverser = a.inverser

    cap, image_fixe = ouvrir_source(a)

    if a.test:  # vérification sans affichage
        frame = image_fixe if image_fixe is not None else cap.read()[1]
        g = pretraiter(frame, inverser)
        for nom, b in [("Watershed", detecter_watershed(frame, 12, 2, 40, inverser)),
                       ("Hough", detecter_hough(g, 25, 2, 40, 6))]:
            vis = frame.copy()
            for x, y, r in b:
                cv2.circle(vis, (int(x), int(y)), max(1, int(r)), (0, 0, 255), 1)
            cv2.imwrite(f"test_{nom}.png", vis)
            print(nom, len(b), "bulles")
        return

    creer_curseurs()
    cv2.namedWindow(FEN, cv2.WINDOW_NORMAL)
    n_capture, t_prec, fps = 0, time.time(), 0.0

    while True:
        if image_fixe is not None:
            frame = image_fixe.copy()
        else:
            ok, frame = cap.read()
            if not ok:
                if a.source:  # vidéo : on reboucle
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                print("Plus d'image reçue de la caméra.")
                break

        rmin, rmax = lire("Rayon min"), lire("Rayon max")
        methode = methodes[mode]
        if methode == "YOLO":
            bulles = detecter_yolo(modele, frame, max(1, lire("Confiance YOLO %")) / 100)
        else:
            if methode == "Hough":
                gris = pretraiter(frame, inverser)
                bulles = detecter_hough(gris, lire("Sensibilite (Hough)"), rmin, rmax, lire("Ecart min"))
            else:
                bulles = detecter_watershed(frame, lire("Contraste"), rmin, rmax, inverser, a.calc)

        for x, y, r in bulles:
            cv2.circle(frame, (int(x), int(y)), max(1, int(r)), (0, 0, 255), 2)
            cv2.circle(frame, (int(x), int(y)), 1, (0, 255, 0), -1)

        t = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(t - t_prec, 1e-6))
        t_prec = t
        rayons = [r for _, _, r in bulles]
        info = f"{methode} | {len(bulles)} bulles | diam. moyen {2*np.mean(rayons):.1f}px | {fps:.0f} FPS" \
            if rayons else f"{methode} | 0 bulle | {fps:.0f} FPS"
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(frame, info, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "m: methode  i: inverser  s: capture  q: quitter", (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
        cv2.imshow(FEN, frame)

        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("m"):
            mode = (mode + 1) % len(methodes)
        elif k == ord("i"):
            inverser = not inverser
        elif k == ord("s"):
            nom = f"capture_{n_capture:03d}.png"
            cv2.imwrite(nom, frame)
            print("Capture enregistrée :", nom)
            n_capture += 1
        if cv2.getWindowProperty(FEN, cv2.WND_PROP_VISIBLE) < 1:
            break

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
