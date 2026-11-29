import io
import pandas as pd
import streamlit as st

# Liste des valeurs considérées comme manquantes lors de la lecture des fichiers
NA_VALUES = ['', ' ', 'NA', 'N/A', 'na', 'n/a', 'NaN', 'nan',
             'NULL', 'null', 'None', 'none', '?', '-', '--', '#N/A']

# Extensions acceptées (utilisées aussi par app.py dans le file_uploader)
SUPPORTED_TYPES = ['csv', 'tsv', 'txt', 'xlsx', 'xls', 'ods', 'json', 'parquet', 'arff']


def _read_text_table(f):
    """CSV / TSV / TXT : séparateur auto-détecté, UTF-8 puis Latin-1."""
    kwargs = dict(sep=None, engine="python", keep_default_na=True, na_values=NA_VALUES)
    try:
        f.seek(0)
        return pd.read_csv(f, **kwargs)
    except UnicodeDecodeError:
        f.seek(0)
        return pd.read_csv(f, encoding="latin1", **kwargs)


def _decode(raw):
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin1")


def _read_json(f):
    f.seek(0)
    text = _decode(f.read())
    try:
        return pd.read_json(io.StringIO(text))
    except ValueError:
        pass
    try:  # JSON Lines : un objet par ligne
        return pd.read_json(io.StringIO(text), lines=True)
    except ValueError:
        pass
    import json
    return pd.json_normalize(json.loads(text))  # JSON imbriqué


def _read_arff(f):
    from scipy.io import arff
    f.seek(0)
    data, _ = arff.loadarff(io.StringIO(_decode(f.read())))
    df = pd.DataFrame(data)
    # Les colonnes nominales/texte sont lues en bytes : on les décode
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].apply(lambda v: v.decode("utf-8") if isinstance(v, bytes) else v)
    return df


def _apply_na_values(df):
    """Pour JSON / Parquet / ARFF : applique la même liste NA_VALUES que pour CSV/Excel."""
    obj_cols = df.select_dtypes(include="object").columns
    for c in obj_cols:
        df[c] = df[c].replace(NA_VALUES, pd.NA)
    return df


def load_data(f):
    # Si aucun fichier n'est fourni, on retourne None
    if f is None:
        return None

    try:
        # Récupération du nom du fichier en minuscules
        name = f.name.lower()

        # --- Fichiers texte : CSV, TSV, TXT ---
        if name.endswith((".csv", ".tsv", ".txt")):
            return _read_text_table(f)

        # --- Fichiers Excel / LibreOffice ---
        if name.endswith((".xlsx", ".xls", ".ods")):
            f.seek(0)
            return pd.read_excel(f, keep_default_na=True, na_values=NA_VALUES)

        # --- JSON ---
        if name.endswith(".json"):
            return _apply_na_values(_read_json(f))

        # --- Parquet ---
        if name.endswith(".parquet"):
            f.seek(0)
            return _apply_na_values(pd.read_parquet(f))

        # --- ARFF (Weka) ---
        if name.endswith(".arff"):
            return _apply_na_values(_read_arff(f))

        # Si le format n'est pas reconnu
        st.error(f"Format non supporté. Formats acceptés : {', '.join(SUPPORTED_TYPES)}.")

    except ImportError as e:
        st.error(
            f"Bibliothèque manquante : {e}. Installez-la avec pip "
            "(xlrd pour .xls, odfpy pour .ods, pyarrow pour .parquet, scipy pour .arff)."
        )
    except Exception as e:
        # Gestion des erreurs générales
        st.error(f"Erreur de chargement : {e}")

    # Retourne None si rien n'a pu être chargé
    return None