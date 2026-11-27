import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler


def clean_missing(df, sn='Moyenne', sc='Mode'):
    """
    Nettoie les valeurs manquantes avec des stratégies adaptées au type de colonne.

    Colonnes numériques  : Moyenne | Médiane | Supprimer les lignes
    Colonnes catégorielles : Mode | Valeur 'Inconnu' | Supprimer les lignes

    ⚠️ Moyenne/Médiane ne s’appliquent JAMAIS aux colonnes catégorielles.
    ⚠️ Mode/Inconnu ne s’appliquent JAMAIS aux colonnes numériques.
    """
    d = df.copy()

    # Si une stratégie demande de supprimer les lignes, on supprime toutes les lignes avec NaN
    if sn == 'Supprimer les lignes' or sc == 'Supprimer les lignes':
        return d.dropna().reset_index(drop=True)

    # --- Colonnes numériques ---
    for c in d.select_dtypes(include='number').columns:
        if sn == 'Moyenne':
            d[c] = d[c].fillna(d[c].mean())
        elif sn == 'Médiane':
            d[c] = d[c].fillna(d[c].median())
        # Supprimer les lignes déjà géré plus haut

    # --- Colonnes catégorielles / objets ---
    for c in d.select_dtypes(exclude='number').columns:
        if sc == 'Mode':
            mode_vals = d[c].mode(dropna=True)
            if not mode_vals.empty:
                d[c] = d[c].fillna(mode_vals.iloc[0])
            # Si aucune valeur de mode (tout NaN), on laisse tel quel
        elif sc == "Valeur 'Inconnu'":
            d[c] = d[c].fillna('Inconnu')
        # Supprimer les lignes déjà géré plus haut

    return d


def remove_duplicates(df, strategy='Garder la première occurrence'):
    """
    Traite les lignes en double (lignes strictement identiques sur toutes les colonnes).

    - Garder la première occurrence : on conserve la 1re ligne, on supprime les copies suivantes
    - Garder la dernière occurrence : on conserve la dernière ligne, on supprime les copies précédentes
    - Supprimer toutes les occurrences : on supprime TOUTES les lignes concernées (même la 1re)
    """
    keep_map = {
        'Garder la première occurrence': 'first',
        'Garder la dernière occurrence': 'last',
        'Supprimer toutes les occurrences': False,
    }
    d = df.copy()
    return d.drop_duplicates(keep=keep_map.get(strategy, 'first')).reset_index(drop=True)


def encode_categorical(df, cols=None, method='Label Encoding'):
    """
    Encode les colonnes non numériques en valeurs numériques.

    - Label Encoding     : chaque catégorie -> un entier (0, 1, 2...), ordre alphabétique
    - One-Hot Encoding   : une colonne 0/1 par catégorie (col_valeur)
    - Encodage fréquence : chaque catégorie -> sa fréquence relative dans la colonne

    cols=None : toutes les colonnes non numériques sont encodées.
    Les NaN restent NaN (avec One-Hot, la ligne a simplement 0 partout pour cette colonne).
    """
    d = df.copy()
    if cols is None:
        cols = d.select_dtypes(exclude='number').columns.tolist()
    if not cols:
        return d

    if method == 'One-Hot Encoding':
        # dtype=int : sinon pandas crée des booléens, non reconnus comme "numériques"
        return pd.get_dummies(d, columns=cols, dtype=int)

    for c in cols:
        if method == 'Label Encoding':
            codes, _ = pd.factorize(d[c], sort=True)  # NaN -> -1
            d[c] = pd.Series(codes, index=d.index).where(codes != -1)  # on remet NaN
        elif method == 'Encodage fréquence':
            d[c] = d[c].map(d[c].value_counts(normalize=True))

    return d


def find_duplicates(df):
    """
    Retourne TOUTES les lignes concernées par un doublon (toutes les occurrences, y compris la 1re),
    regroupées : les lignes identiques ont le même numéro dans la colonne 'Groupe de doublons'.
    L'index d'origine est conservé pour retrouver la ligne dans le dataset.
    Retourne un DataFrame vide s'il n'y a aucun doublon.
    """
    d = df[df.duplicated(keep=False)].copy()
    if d.empty:
        return d
    groupe = d.groupby(list(d.columns), dropna=False, sort=False).ngroup() + 1
    d.insert(0, 'Groupe de doublons', groupe)
    return d.sort_values('Groupe de doublons', kind='stable')


def encoding_preview(df, cols, method):
    """
    Table de correspondance de l'encodage (sans modifier le dataframe) :
    une ligne par (colonne, catégorie) avec l'effectif et la valeur/colonne produite.
    """
    value_name = {'Label Encoding': 'Code',
                  'One-Hot Encoding': 'Nouvelle colonne',
                  'Encodage fréquence': 'Fréquence'}.get(method, 'Valeur')
    rows = []
    for c in cols:
        counts = df[c].value_counts(dropna=True)
        _, uniques = pd.factorize(df[c], sort=True)
        total = counts.sum()
        for i, u in enumerate(uniques):
            n = int(counts.get(u, 0))
            if method == 'Label Encoding':
                val = i
            elif method == 'One-Hot Encoding':
                val = f'{c}_{u}'
            else:
                val = round(n / total, 4) if total else 0
            rows.append({'Colonne': c, 'Catégorie': str(u), 'Effectif': n, value_name: val})
    return pd.DataFrame(rows)


def normalize(df, cols, method):
    """
    Normalise ou standardise les colonnes spécifiées.

    - Standardisation : moyenne = 0, variance = 1
    - Normalisation (MinMax) : valeurs ramenées dans [0,1]
    """
    d = df.copy()
    if cols:
        scaler = StandardScaler() if method == 'Standardisation' else MinMaxScaler()
        d[cols] = scaler.fit_transform(d[cols])
    return d