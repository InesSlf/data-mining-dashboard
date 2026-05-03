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
