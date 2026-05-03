import pandas as pd
import streamlit as st

# Liste des valeurs considérées comme manquantes lors de la lecture des fichiers
NA_VALUES = ['', ' ', 'NA', 'N/A', 'na', 'n/a', 'NaN', 'nan',
             'NULL', 'null', 'None', 'none', '?', '-', '--', '#N/A']


def load_data(f):
    # Si aucun fichier n’est fourni, on retourne None
    if f is None:
        return None

    try:
        # Récupération du nom du fichier en minuscules
        name = f.name.lower()

        # --- Cas des fichiers CSV ---
        if name.endswith(".csv"):
            try:
                # Remet le curseur du fichier au début
                f.seek(0)
                # Lecture du CSV avec détection automatique du séparateur
                return pd.read_csv(
                    f,
                    sep=None,              # laisse pandas deviner le séparateur
                    engine="python",       # moteur plus flexible
                    keep_default_na=True,  # garde les valeurs NaN par défaut
                    na_values=NA_VALUES,   # ajoute la liste personnalisée de valeurs manquantes
                )
            except UnicodeDecodeError:
                # Si problème d’encodage, on réessaie avec latin1
                f.seek(0)
                return pd.read_csv(
                    f,
                    sep=None,
                    engine="python",
                    encoding="latin1",     # encodage alternatif
                    keep_default_na=True,
                    na_values=NA_VALUES,
                )

        # --- Cas des fichiers Excel ---
        if name.endswith((".xlsx", ".xls")):
            f.seek(0)
            return pd.read_excel(
                f,
                keep_default_na=True,
                na_values=NA_VALUES,
            )

        # Si le format n’est pas reconnu
        st.error("Format non supporté. Utilisez CSV ou Excel.")

    except Exception as e:
        # Gestion des erreurs générales
        st.error(f"Erreur de chargement : {e}")

    # Retourne None si rien n’a pu être chargé
    return None
