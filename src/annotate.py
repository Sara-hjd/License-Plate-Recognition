"""Outil d'annotation semi-automatique des plaques (interface web locale, Streamlit).

Principe : pour chaque plaque recadrée, on affiche la plaque, sa segmentation et les
caractères découpés numérotés. L'annotatrice tape le texte de la plaque ; si le nombre de
lettres tapées est égal au nombre de caractères découpés, chaque caractère reçoit
automatiquement sa lettre, et l'annotatrice vérifie chaque paire (image, lettre) : un seul
caractère mal découpé (case décochée) exclut toute la plaque de l'apprentissage.

Lancement (identique sur Mac et Windows, depuis la racine du projet, venv activé) :
    python -m src.annotate --annotateur sara
    python -m src.annotate --annotateur marwa
Le navigateur s'ouvre sur http://localhost:8501 ; Ctrl+C dans le terminal pour arrêter.
Pour ouvrir directement une plaque : http://localhost:8501/?plaque=Cars6_0.png

Prérequis : data/plates/all/ (python -m src.detect_plate --split all) et
annotations/image_groups.csv (python -m src.convert_voc_to_yolo).

Partage du travail :
    - on n'annote qu'UNE copie par groupe d'images identiques (annotations/image_groups.csv) ;
      les copies recevront le même texte lors de la fusion (python -m src.merge_annotations) ;
    - les groupes sont répartis une fois sur deux entre sara et marwa : chacune a sa moitié,
      et son propre fichier annotations/plates_<annotateur>.csv (pas de conflit git).

Sauvegarde : après chaque plaque, dans annotations/plates_<annotateur>.csv. À la relance,
l'outil reprend à la première plaque non traitée.

Statuts : valide | a_verifier | passe | illisible | fantaisie | hors_latin | pas_une_plaque
    - a_verifier : pré-rempli, à relire. Deux sources :
        * annotations/plates_reference_sample.csv (43 plaques lues à la main, source = reference) ;
        * annotations/plates_proposals.csv (lecture visuelle de toutes les autres plaques,
          source = proposition) : texte proposé, statut proposé (illisible, fantaisie...),
          hésitations (O/0, I/1, B/8, S/5) et remarque. Rien n'est validé tant qu'une
          annotatrice n'a pas cliqué sur un bouton.
    - illisible, fantaisie, hors_latin, pas_une_plaque : plaque exclue de l'apprentissage.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # `streamlit run` n'ajoute que src/ au chemin d'import
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.duplicates import GROUPS_CSV, load_groups  # noqa: E402
from src.paths import DATA_DIR  # noqa: E402
from src.segment_chars import REFERENCE_CSV, SEGMENTATION_VERSION, options_for, segment_plate  # noqa: E402

ANNOT_DIR = ROOT / "annotations"
PROPOSALS_CSV = ANNOT_DIR / "plates_proposals.csv"
PLATES_DIR = DATA_DIR / "plates" / "all"
ANNOTATEURS = ("sara", "marwa")
FIELDS = ["crop", "image", "groupe", "annotateur", "statut", "texte", "n_segmentes",
          "segmentation_ok", "caracteres_refuses", "modifie_le", "source", "proposition", "doute", "note",
          "segmentation"]  # version de la segmentation affichée (vide = version 1, voir src/segment_chars.py)
STATUTS = {
    "valide": "✅ validée",
    "a_verifier": "🔎 à vérifier",
    "passe": "⏭️ passée",
    "illisible": "🌫️ illisible",
    "fantaisie": "🎭 fantaisie",
    "hors_latin": "🔤 hors alphabet latin",
    "pas_une_plaque": "🚫 pas une plaque",
}
DONE = {"valide", "illisible", "fantaisie", "hors_latin", "pas_une_plaque"}
SEPARATORS = re.compile(r"[\s\-\.·•_/:]+")


# --------------------------------------------------------------------------- #
# Données (sans interface : testable et réutilisable)
# --------------------------------------------------------------------------- #
def normalize_text(text: str) -> str:
    """Majuscules, sans espaces ni séparateurs (tirets, points...) : « kl-01 ca » -> « KL01CA »."""
    return SEPARATORS.sub("", text.upper())


def is_latin(text: str) -> bool:
    return re.fullmatch(r"[A-Z0-9]*", text) is not None


def _num(name: str) -> tuple[int, int]:
    """Clé de tri « Cars12_1 » -> (12, 1)."""
    stem = Path(name).stem
    img, _, k = stem.rpartition("_")
    digits = "".join(ch for ch in img if ch.isdigit())
    return int(digits or 0), int(k) if k.isdigit() else 0


def crop_image(crop: str) -> str:
    return Path(crop).stem.rpartition("_")[0]


def assignment(groups: dict[str, dict]) -> dict[str, str]:
    """Groupe (représentant) -> annotatrice, en alternant sara / marwa sur la liste triée."""
    reps = sorted({g["group"] for g in groups.values()}, key=lambda s: _num(s + "_0"))
    return {rep: ANNOTATEURS[i % 2] for i, rep in enumerate(reps)}


def crops_for(annotateur: str, groups: dict[str, dict], plates_dir: Path = PLATES_DIR) -> list[str]:
    """Plaques à annoter par `annotateur` : une seule copie par groupe (le représentant)."""
    owner = assignment(groups)
    out = []
    for p in plates_dir.glob("*.png"):
        img = crop_image(p.name)
        g = groups.get(img)
        if g and g["group"] == img and owner[img] == annotateur:
            out.append(p.name)
    return sorted(out, key=_num)


def csv_path(annotateur: str, out_dir: Path = ANNOT_DIR) -> Path:
    return out_dir / f"plates_{annotateur}.csv"


def load_annotations(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:  # colonnes absentes (ancien fichier) -> ""
        return {r["crop"]: {k: r.get(k) or "" for k in FIELDS} for r in csv.DictReader(f)}


def save_annotations(path: Path, rows: dict[str, dict]) -> None:
    """Écrit tout le fichier de façon atomique (fichier temporaire puis remplacement)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for crop in sorted(rows, key=_num):
            w.writerow({k: rows[crop].get(k, "") for k in FIELDS})
    os.replace(tmp, path)


def make_row(crop: str, groups: dict, annotateur: str, statut: str, texte: str = "",
             n_seg: int | str = "", refused: list[int] | None = None, source: str = "",
             proposition: str = "", doute: str = "", note: str = "", seg_version: str = SEGMENTATION_VERSION) -> dict:
    img = crop_image(crop)
    seg_ok = (statut in ("valide", "a_verifier") and texte != "" and n_seg != "" and len(texte) == int(n_seg)
              and not refused)  # un seul caractère mal découpé -> toute la plaque est exclue de l'apprentissage
    return {
        "crop": crop, "image": img, "groupe": groups[img]["group"], "annotateur": annotateur,
        "statut": statut, "texte": texte, "n_segmentes": n_seg, "segmentation_ok": int(seg_ok),
        "caracteres_refuses": ";".join(map(str, refused or [])),
        "modifie_le": dt.datetime.now().isoformat(timespec="seconds"),
        "source": source, "proposition": proposition, "doute": doute, "note": note,
        "segmentation": seg_version,
    }


def prefill_reference(annotateur: str, crops: list[str], groups: dict, rows: dict, ref_csv: Path = REFERENCE_CSV) -> int:
    """Ajoute les plaques de la référence (lues à la main) avec le statut « a_verifier »."""
    if not ref_csv.exists():
        return 0
    mine, added = set(crops), 0
    with open(ref_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            img, k = crop_image(r["crop"]), Path(r["crop"]).stem.rpartition("_")[2]
            if img not in groups:
                continue
            rep_crop = f"{groups[img]['group']}_{k}.png"  # la copie annotée est celle du représentant
            if rep_crop in mine and rep_crop not in rows:
                n_seg = len(segment_plate(cv2.imread(str(PLATES_DIR / rep_crop))).boxes)
                rows[rep_crop] = make_row(rep_crop, groups, annotateur, "a_verifier", normalize_text(r["text"]), n_seg,
                                          source="reference")
                added += 1
    return added


def prefill_proposals(annotateur: str, crops: list[str], groups: dict, rows: dict,
                      prop_csv: Path = PROPOSALS_CSV) -> int:
    """Ajoute les propositions de lecture (plates_proposals.csv) avec le statut « a_verifier ».

    Seulement pour les plaques de `annotateur` qui ne sont pas encore dans son fichier :
    un travail déjà fait n'est jamais écrasé.
    """
    if not prop_csv.exists():
        return 0
    mine, added = set(crops), 0
    with open(prop_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            crop = r["crop"]
            if crop in mine and crop not in rows:
                n_seg = len(segment_plate(cv2.imread(str(PLATES_DIR / crop))).boxes)
                rows[crop] = make_row(crop, groups, annotateur, "a_verifier", normalize_text(r["texte"]), n_seg,
                                      source="proposition", proposition=r["proposition"], doute=r["doute"],
                                      note=r["note"])
                added += 1
    return added


def first_todo(crops: list[str], rows: dict) -> int:
    """Index de la première plaque sans statut définitif et non passée."""
    for i, c in enumerate(crops):
        if c not in rows or rows[c]["statut"] == "a_verifier":
            return i
    return 0


# --------------------------------------------------------------------------- #
# Interface Streamlit
# --------------------------------------------------------------------------- #
def _draw_numbered(seg) -> np.ndarray:
    vis = seg.resized.copy()
    for i, (x, y, w, h) in enumerate(seg.boxes):
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(vis, str(i), (x + 2, max(16, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return vis


def _char_tile(c: np.ndarray, size: int = 64) -> np.ndarray:
    s = (size - 8) / max(c.shape)
    r = cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))), interpolation=cv2.INTER_AREA)
    t = np.zeros((size, size), np.uint8)
    y0, x0 = (size - r.shape[0]) // 2, (size - r.shape[1]) // 2
    t[y0 : y0 + r.shape[0], x0 : x0 + r.shape[1]] = r
    return t


def run_app(annotateur: str, out_dir: Path = ANNOT_DIR) -> None:
    import streamlit as st

    st.set_page_config(page_title=f"Annotation des plaques — {annotateur}", page_icon="🔤", layout="wide")

    @st.cache_data
    def _groups():
        return load_groups(GROUPS_CSV)

    @st.cache_data
    def _crops(a: str):
        return crops_for(a, _groups())

    @st.cache_data(max_entries=256)
    def _seg(crop: str, version: str = SEGMENTATION_VERSION):
        seg = segment_plate(cv2.imread(str(PLATES_DIR / crop)), opts=options_for(version))
        return {"plate": seg.resized, "numbered": _draw_numbered(seg), "binary": seg.binary,
                "chars": [_char_tile(c) for c in seg.chars], "n": len(seg.boxes)}

    if not GROUPS_CSV.exists() or not PLATES_DIR.exists():
        st.error("Il manque annotations/image_groups.csv ou data/plates/all/. Lancez d'abord :\n\n"
                 "`python -m src.convert_voc_to_yolo` puis `python -m src.detect_plate --split all`.")
        st.stop()

    groups, crops, path = _groups(), _crops(annotateur), csv_path(annotateur, out_dir)
    rows = load_annotations(path)

    def _to_review(c: str) -> bool:
        """Validée avec une ancienne segmentation au mauvais nombre de caractères, que la version
        actuelle découpe au bon nombre : à revalider pour qu'elle serve à l'apprentissage."""
        r = rows.get(c)
        return (bool(r) and r["statut"] == "valide" and (r.get("segmentation") or "1") != SEGMENTATION_VERSION
                and str(r["segmentation_ok"]) != "1" and len(r["texte"]) == _seg(c, SEGMENTATION_VERSION)["n"])
    if "prefilled" not in st.session_state:
        added = prefill_reference(annotateur, crops, groups, rows)
        added += prefill_proposals(annotateur, crops, groups, rows)
        if added:
            save_annotations(path, rows)
        st.session_state.prefilled = True
        st.session_state.idx = first_todo(crops, rows)
        wanted = st.query_params.get("plaque")  # ex. http://localhost:8501/?plaque=Cars6_0.png
        if wanted in crops:
            st.session_state.idx = crops.index(wanted)
            st.session_state.filtre = "Toutes"
    if not crops:
        st.warning("Aucune plaque à annoter.")
        st.stop()

    # ---------------- barre latérale : progression + navigation ----------------
    with st.sidebar:
        st.markdown(f"### 👤 {annotateur.capitalize()}")
        n_done = sum(1 for c in crops if rows.get(c, {}).get("statut") in DONE)
        st.progress(n_done / len(crops), text=f"{n_done} / {len(crops)} plaques traitées")
        counts = {s: sum(1 for c in crops if rows.get(c, {}).get("statut") == s) for s in STATUTS}
        counts["non traitée"] = sum(1 for c in crops if c not in rows)
        st.caption(" · ".join(f"{STATUTS.get(k, k)} : {v}" for k, v in counts.items() if v))
        filtre = st.radio("Parcourir", ["À faire", "À vérifier", "Hésitations", "Segmentation améliorée", "Passées",
                                        "Toutes"], key="filtre",
                          help="« À faire » = non traitées + à vérifier. « Hésitations » = propositions à vérifier "
                               "avec un doute O/0, I/1, B/8 ou S/5 : à regarder en priorité. « Segmentation "
                               "améliorée » = plaques validées avec un mauvais découpage que la nouvelle version "
                               "découpe au bon nombre de caractères : à revalider.")
        keep = {
            "À faire": lambda c: c not in rows or rows[c]["statut"] == "a_verifier",
            "À vérifier": lambda c: rows.get(c, {}).get("statut") == "a_verifier",
            "Hésitations": lambda c: rows.get(c, {}).get("statut") == "a_verifier" and bool(rows[c].get("doute")),
            "Segmentation améliorée": lambda c: _to_review(c),
            "Passées": lambda c: rows.get(c, {}).get("statut") == "passe",
            "Toutes": lambda c: True,
        }[filtre]
        visible = [i for i, c in enumerate(crops) if keep(c)]
        if visible and st.session_state.idx not in visible:
            st.session_state.idx = next((i for i in visible if i > st.session_state.idx), visible[0])
        jump = st.selectbox("Aller à", [crops[i] for i in visible] or [crops[st.session_state.idx]],
                            index=visible.index(st.session_state.idx) if st.session_state.idx in visible else 0)
        if crops.index(jump) != st.session_state.idx:
            st.session_state.idx = crops.index(jump)
        shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        st.caption(f"Fichier : `{shown}` (sauvegardé après chaque plaque)")

    idx = st.session_state.idx
    crop = crops[idx]
    row = rows.get(crop)
    review = _to_review(crop)
    # Une plaque déjà traitée est montrée avec la segmentation de sa validation (cohérence avec les
    # cases cochées) ; les autres, et celles à revalider, avec la version actuelle.
    seg_version = (row.get("segmentation") or "1") if row and row["statut"] in DONE and not review \
        else SEGMENTATION_VERSION
    data = _seg(crop, seg_version)
    n = data["n"]

    def _goto_next():
        later = [i for i in visible if i > idx] or [i for i in visible if i != idx]
        st.session_state.idx = later[0] if later else idx

    def _current_text() -> str:
        return normalize_text(st.session_state.get(f"txt_{crop}", ""))

    def _save(statut: str, keep_text: bool = True):
        rows[crop] = make_row(crop, groups, annotateur, statut, _current_text() if keep_text else "", n,
                              seg_version=seg_version)
        save_annotations(path, rows)
        _goto_next()

    def _validate(shown_text: str):
        """Valide seulement le texte dont les paires (caractère, lettre) ont été affichées."""
        texte = _current_text()
        if texte != shown_text:  # texte modifié sans Entrée : on montre d'abord les paires
            st.session_state.msg = "Texte modifié : vérifiez les paires ci-dessous puis cliquez à nouveau sur Valider."
            return
        refused = [i for i in range(n) if len(texte) == n and not st.session_state.get(f"ok_{crop}_{texte}_{i}", True)]
        rows[crop] = make_row(crop, groups, annotateur, "valide", texte, n, refused, seg_version=seg_version)
        save_annotations(path, rows)
        _goto_next()

    # ---------------- en-tête ----------------
    copies = sorted((s for s, g in groups.items() if g["group"] == crop_image(crop) and s != crop_image(crop)),
                    key=lambda s: _num(s + "_0"))
    statut = STATUTS.get(row["statut"], row["statut"]) if row else "non traitée"
    st.markdown(f"## {crop}  ·  {idx + 1} / {len(crops)}  ·  {statut}")
    if copies:
        st.caption(f"Copies identiques (recevront le même texte à la fusion) : {', '.join(copies)}")

    if review:
        st.info(f"🔧 La segmentation a été améliorée (version {SEGMENTATION_VERSION}) : cette plaque est maintenant "
                f"découpée en {n} caractères, comme son texte. Vérifiez chaque caractère ci-dessous puis revalidez "
                "pour qu'elle serve à l'apprentissage.")
    elif seg_version != SEGMENTATION_VERSION:
        st.caption(f"Segmentation affichée : version {seg_version}, celle utilisée lors de la validation.")
    c1, c2 = st.columns([3, 2])
    c1.image(data["numbered"], channels="BGR", caption=f"Segmentation : {n} caractère(s) trouvé(s), numérotés de gauche à droite",
             width="stretch")
    c2.image(data["binary"], caption="Image binaire (caractères en blanc)", width="stretch")

    if data["chars"]:
        cols = st.columns(max(n, 1))
        for i, (col, tile) in enumerate(zip(cols, data["chars"])):
            col.image(tile, caption=f"n° {i}", width=64)

    # ---------------- saisie du texte ----------------
    default = row["texte"] if row else ""
    key = f"txt_{crop}"
    if key not in st.session_state:
        st.session_state[key] = default

    def _normalize_field():  # « ab-12 cd » + Entrée -> le champ affiche « AB12CD »
        st.session_state[key] = normalize_text(st.session_state[key])

    if row and row["statut"] == "a_verifier":
        origin = "une proposition de lecture" if row.get("source") == "proposition" else "la lecture de référence"
        prop = row.get("proposition")
        if prop:
            st.info(f"🔎 Proposition à vérifier : **{STATUTS.get(prop, prop)}**"
                    + (f" — {row['note']}" if row.get("note") else "")
                    + ". Si vous êtes d'accord, cliquez sur le bouton correspondant ; sinon tapez le texte et validez.")
        else:
            st.info(f"🔎 Texte pré-rempli depuis {origin} : relisez-le et corrigez-le si besoin."
                    + (f" Remarque : {row['note']}." if row.get("note") else ""))
        if row.get("doute"):
            st.warning(f"⚠️ Hésitation : **{row['doute']}**. Vérifiez ces caractères avec la forme et le format du pays "
                       "(règles d'annotation du README) ; en cas de doute, « Illisible ».")
    if st.session_state.pop("msg", None):
        st.warning("Texte modifié : vérifiez les paires ci-dessous puis cliquez à nouveau sur Valider.")
    raw = st.text_input("Texte de la plaque puis Entrée (mis en majuscules ; espaces, tirets et points retirés)",
                        key=key, on_change=_normalize_field)
    texte = normalize_text(raw)
    can_validate = bool(texte) and is_latin(texte)
    if texte and not is_latin(texte):
        st.warning("Le texte contient des caractères hors A-Z / 0-9. Si la plaque n'est pas en alphabet latin, "
                   "utilisez « Hors alphabet latin ».")
    elif texte and len(texte) == n:
        st.success(f"{len(texte)} lettres pour {n} caractères découpés : chaque caractère reçoit sa lettre. "
                   "Si une lettre est fausse, corrigez le texte. Si un caractère est mal découpé, décochez-le : "
                   "la plaque entière sera exclue de l'apprentissage.")
        prev_refused = set(map(int, filter(None, row["caracteres_refuses"].split(";")))) if row and row["texte"] == texte else set()
        cols = st.columns(n)
        for i, (col, tile) in enumerate(zip(cols, data["chars"])):
            col.image(tile, width=64)
            col.checkbox(f"**{texte[i]}**", value=i not in prev_refused, key=f"ok_{crop}_{texte}_{i}")
        if any(not st.session_state.get(f"ok_{crop}_{texte}_{i}", True) for i in range(n)):
            st.warning("Un caractère est mal découpé : la plaque entière sera exclue de l'apprentissage "
                       "(le texte est gardé pour l'évaluation finale).")
    elif texte:
        st.warning(f"Le texte a {len(texte)} caractères mais la segmentation en a trouvé {n}. "
                   "Le texte sera gardé (pour l'évaluation finale), mais les caractères de cette plaque "
                   "ne serviront pas à l'apprentissage.")

    # ---------------- actions ----------------
    b = st.columns(8)
    b[0].button("✅ Valider", type="primary", disabled=not can_validate, on_click=_validate, args=(texte,),
                width="stretch")
    b[1].button("⏭️ Passer", on_click=_save, args=("passe",), width="stretch")
    b[2].button("🌫️ Illisible", on_click=_save, args=("illisible", False), width="stretch")
    b[3].button("🎭 Fantaisie", on_click=_save, args=("fantaisie",), width="stretch")
    b[4].button("🔤 Hors latin", on_click=_save, args=("hors_latin", False), width="stretch")
    b[5].button("🚫 Pas une plaque", on_click=_save, args=("pas_une_plaque", False), width="stretch")

    def _prev():
        earlier = [i for i in visible if i < idx]
        st.session_state.idx = earlier[-1] if earlier else idx

    b[6].button("◀ Précédente", on_click=_prev, width="stretch")
    b[7].button("Suivante ▶", on_click=_goto_next, width="stretch")


# --------------------------------------------------------------------------- #
# Lancement
# --------------------------------------------------------------------------- #
def _parse(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--annotateur", required=True, choices=ANNOTATEURS)
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--no-browser", action="store_true", help="Ne pas ouvrir le navigateur automatiquement.")
    p.add_argument("--dossier-sortie", type=Path, default=ANNOT_DIR,
                   help="Dossier du fichier plates_<annotateur>.csv (défaut : annotations/).")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """`python -m src.annotate --annotateur sara` relance ce fichier avec `streamlit run`."""
    a = _parse(sys.argv[1:] if argv is None else argv)
    cmd = [sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()),
           "--server.port", str(a.port), "--browser.gatherUsageStats", "false",
           "--client.toolbarMode", "minimal",  # masque le bouton « Deploy », inutile ici
           "--server.headless", "true" if a.no_browser else "false",
           "--", "--annotateur", a.annotateur, "--dossier-sortie", str(a.dossier_sortie.resolve())]
    return subprocess.call(cmd, cwd=str(ROOT))


def _inside_streamlit() -> bool:
    try:
        from streamlit.runtime import exists
        return exists()
    except Exception:
        return False


if _inside_streamlit():
    _args = _parse(sys.argv[1:])
    run_app(_args.annotateur, _args.dossier_sortie)
elif __name__ == "__main__":
    sys.exit(main())
