"""Téléchargement et organisation du dataset Kaggle « Car License Plate Detection ».

Dataset : andrewmvd/car-plate-detection — 433 images PNG + annotations Pascal VOC (XML).

Résultat attendu :
    data/raw/
    ├── images/       Cars0.png ... Cars432.png
    └── annotations/  Cars0.xml ... Cars432.xml

Stratégie de téléchargement (dans l'ordre) :
    1. --zip <archive>  : une archive déjà téléchargée manuellement depuis Kaggle ;
    2. API Kaggle       : si ~/.kaggle/kaggle.json (ou KAGGLE_USERNAME/KAGGLE_KEY) existe ;
    3. repli anonyme    : le dataset est public, l'archive est récupérée via l'URL
                          publique de l'API Kaggle sans authentification.

Usage :
    python -m src.download_dataset
    python -m src.download_dataset --zip ~/Downloads/archive.zip
    python -m src.download_dataset --force      # retélécharge même si data/raw est rempli
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from src.paths import KAGGLE_DATASET, RAW_ANNOTATIONS_DIR, RAW_DIR, RAW_IMAGES_DIR

PUBLIC_URL = f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_DATASET}"
EXPECTED_COUNT = 433


# --------------------------------------------------------------------------- #
# Téléchargement
# --------------------------------------------------------------------------- #
def _download_with_kaggle_api(dest_dir: Path) -> Path | None:
    """Télécharge l'archive avec l'API Kaggle officielle. Retourne None si indisponible."""
    try:
        # L'import du module `kaggle` déclenche l'authentification : il lève une
        # exception si aucun identifiant n'est configuré.
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
    except Exception as exc:  # pas d'identifiants, package absent, etc.
        print(f"[info] API Kaggle indisponible ({type(exc).__name__}: {exc}).")
        return None

    print(f"[info] Téléchargement via l'API Kaggle : {KAGGLE_DATASET}")
    api.dataset_download_files(KAGGLE_DATASET, path=str(dest_dir), unzip=False, quiet=False)
    zips = sorted(dest_dir.glob("*.zip"))
    return zips[0] if zips else None


def _download_public(dest_dir: Path) -> Path:
    """Télécharge l'archive publique du dataset sans authentification."""
    print(f"[info] Téléchargement anonyme : {PUBLIC_URL}")
    out = dest_dir / "car-plate-detection.zip"
    req = urllib.request.Request(PUBLIC_URL, headers={"User-Agent": "python-urllib/dataset-downloader"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(out, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while chunk := resp.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total and sys.stdout.isatty():
                print(f"\r  {done / 1e6:6.1f} / {total / 1e6:.1f} Mo", end="", flush=True)
    print()
    return out


# --------------------------------------------------------------------------- #
# Extraction et organisation
# --------------------------------------------------------------------------- #
def _safe_extract(zip_path: Path, dest_dir: Path) -> None:
    """Extrait l'archive en refusant les chemins absolus ou remontant hors de dest_dir."""
    dest_dir = dest_dir.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            name = PurePosixPath(member.filename)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"Chemin suspect dans l'archive : {member.filename}")
            target = (dest_dir / Path(*name.parts)).resolve()
            if dest_dir not in target.parents and target != dest_dir:
                raise ValueError(f"Chemin hors du dossier cible : {member.filename}")
        zf.extractall(dest_dir)


def _organize(extracted_dir: Path) -> tuple[int, int]:
    """Copie les PNG et XML trouvés (où qu'ils soient dans l'archive) vers data/raw."""
    RAW_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    RAW_ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)

    n_img = n_xml = 0
    for p in extracted_dir.rglob("*"):
        if not p.is_file() or p.is_symlink():
            continue
        suffix = p.suffix.lower()
        if suffix in {".png", ".jpg", ".jpeg"}:
            shutil.copy2(p, RAW_IMAGES_DIR / p.name)
            n_img += 1
        elif suffix == ".xml":
            shutil.copy2(p, RAW_ANNOTATIONS_DIR / p.name)
            n_xml += 1
    return n_img, n_xml


def check_raw_dataset() -> dict:
    """Vérifie la cohérence images <-> annotations dans data/raw et affiche un résumé."""
    imgs = {p.stem for p in RAW_IMAGES_DIR.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
    xmls = {p.stem for p in RAW_ANNOTATIONS_DIR.glob("*.xml")}
    report = {
        "images": len(imgs),
        "annotations": len(xmls),
        "paired": len(imgs & xmls),
        "images_without_xml": sorted(imgs - xmls),
        "xml_without_image": sorted(xmls - imgs),
    }
    print(
        f"[check] images={report['images']}  annotations={report['annotations']}  "
        f"paires={report['paired']} (attendu : {EXPECTED_COUNT})"
    )
    if report["images_without_xml"] or report["xml_without_image"]:
        print(f"[warn] sans XML : {report['images_without_xml'][:10]}")
        print(f"[warn] sans image : {report['xml_without_image'][:10]}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", type=Path, help="Archive Kaggle déjà téléchargée.")
    parser.add_argument("--force", action="store_true", help="Retélécharger même si data/raw est rempli.")
    args = parser.parse_args(argv)

    already = RAW_IMAGES_DIR.exists() and any(RAW_IMAGES_DIR.iterdir())
    if already and not args.force:
        print("[info] data/raw/images existe déjà : rien à télécharger (utilisez --force pour forcer).")
        report = check_raw_dataset()
        return 0 if report["paired"] > 0 else 1

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lpr_dl_") as tmp:
        tmp = Path(tmp)
        dl_dir, ex_dir = tmp / "download", tmp / "extract"
        dl_dir.mkdir()
        ex_dir.mkdir()

        if args.zip:
            zip_path = args.zip.expanduser().resolve()
        else:
            zip_path = _download_with_kaggle_api(dl_dir) or _download_public(dl_dir)

        print(f"[info] Extraction de {zip_path.name} ...")
        _safe_extract(zip_path, ex_dir)
        n_img, n_xml = _organize(ex_dir)
        print(f"[info] Copiés : {n_img} images, {n_xml} annotations -> {RAW_DIR}")

    report = check_raw_dataset()
    return 0 if report["paired"] == EXPECTED_COUNT else 1


if __name__ == "__main__":
    sys.exit(main())
