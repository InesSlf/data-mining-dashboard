import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.multiclass import type_of_target
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    precision_score,
    recall_score,
    f1_score,
)
from scipy.cluster.hierarchy import linkage, dendrogram
from modules.data_loader import load_data, SUPPORTED_TYPES
from modules.preprocessing import clean_missing, normalize, remove_duplicates, encode_categorical, find_duplicates, encoding_preview
from modules.clustering import run, elbow, best_k_from_elbow, sil, sil_samples, summary, project, reps, max_diameter

st.set_page_config(page_title='Mini-Projet FD1', page_icon='📊', layout='wide')
st.markdown(open('assets/style.css', encoding='utf-8').read().join(['<style>', '</style>']), unsafe_allow_html=True)
sns.set_theme(style='whitegrid')

# ── Session state flags ────────────────────────────────────────────────────
if 'nettoyage_ok' not in st.session_state:
    st.session_state.nettoyage_ok = False
if 'doublons_ok' not in st.session_state:
    st.session_state.doublons_ok = False
if 'encodage_ok' not in st.session_state:
    st.session_state.encodage_ok = False
if 'normalisation_ok' not in st.session_state:
    st.session_state.normalisation_ok = False
if 'clustering_ok' not in st.session_state:
    st.session_state.clustering_ok = False
if 'confirm_reset' not in st.session_state:
    st.session_state.confirm_reset = False


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS dendrogrammes
# ══════════════════════════════════════════════════════════════════════════════
def afficher_dendrogramme_agnes(X, link, seuil):
    if st.button('🌳 Afficher le Dendrogramme AGNES', key='btn_dendro'):
        st.caption('Dendrogramme AGNES (agglomératif). La ligne rouge = seuil de coupure.')
        max_display = st.slider('Nb lignes max affichées', 20, min(120, len(X)), min(60, len(X)), key='agnes_dmax')
        X_d = X.sample(n=max_display, random_state=42) if len(X) > max_display else X
        Z = linkage(X_d, method=link)
        fig, ax = plt.subplots(figsize=(12, 5.8))
        dendrogram(Z, ax=ax, leaf_rotation=90, leaf_font_size=8)
        ax.axhline(y=seuil, color='#E45756', linestyle='--', linewidth=2, label='Seuil de coupure')
        ax.set_title('Dendrogramme - AGNES', fontsize=15, fontweight='bold')
        ax.set_xlabel('Observations'); ax.set_ylabel('Distance')
        ax.grid(True, axis='y', alpha=.25); ax.legend()
        st.pyplot(fig, use_container_width=True)


def afficher_dendrogramme_diana(X, seuil):
    if st.button('🌳 Afficher le Dendrogramme DIANA', key='btn_dendro_diana'):
        st.caption('Dendrogramme approximatif DIANA (liaison "complete"). La ligne rouge = seuil de division.')
        max_display = st.slider('Nb lignes max affichées', 20, min(120, len(X)), min(60, len(X)), key='diana_dmax')
        X_d = X.sample(n=max_display, random_state=42) if len(X) > max_display else X
        Z = linkage(X_d, method='complete')
        fig, ax = plt.subplots(figsize=(12, 5.8))
        dendrogram(Z, ax=ax, leaf_rotation=90, leaf_font_size=8)
        ax.axhline(y=seuil, color='#E45756', linestyle='--', linewidth=2, label='Seuil de division')
        ax.set_title('Dendrogramme approximatif - DIANA', fontsize=15, fontweight='bold')
        ax.set_xlabel('Observations'); ax.set_ylabel('Distance')
        ax.grid(True, axis='y', alpha=.25); ax.legend()
        st.pyplot(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# HERO
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class='hero'>
  <h1>Interface Fouille de Données 1</h1>
  <b>Prétraitement + Clustering + Classification + Régression</b><br>
  K-Means | K-Medoids | DBSCAN | DIANA | AGNES | KNN | Naive Bayes | Régression linéaire
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown('### 📂 Chargement')
    f = st.file_uploader('Importer un dataset', type=SUPPORTED_TYPES)

    st.markdown('---')
    st.markdown('### 🧭 Navigation')
    volet = st.radio('Choisir le volet', ['Prétraitement', 'Clustering', 'Classification', 'Régression'])

    st.markdown('---')
    st.markdown('### 🔄 État du pipeline')
    fichier_ok = f is not None
    st.markdown(f"{'✅' if fichier_ok else '⬜'} Fichier chargé")
    st.markdown(f"{'✅' if st.session_state.nettoyage_ok else '⬜'} Nettoyage appliqué")
    st.markdown(f"{'✅' if st.session_state.doublons_ok else '⬜'} Doublons traités")
    st.markdown(f"{'✅' if st.session_state.encodage_ok else '⬜'} Encodage appliqué")
    st.markdown(f"{'✅' if st.session_state.normalisation_ok else '⬜'} Normalisation appliquée")
    st.markdown(f"{'✅' if st.session_state.clustering_ok else '⬜'} Clustering effectué")

    st.markdown('---')
    st.markdown('### ⚠️ Réinitialisation')
    if not st.session_state.confirm_reset:
        if st.button('🔴 Réinitialiser le dataset', use_container_width=True):
            st.session_state.confirm_reset = True
            st.rerun()
    else:
        st.warning('Êtes-vous sûr ? Toutes les transformations seront perdues.')
        col_oui, col_non = st.columns(2)
        if col_oui.button('✅ Oui', use_container_width=True):
            if 'orig' in st.session_state:
                st.session_state.df = st.session_state.orig.copy()
                st.session_state.nettoyage_ok = False
                st.session_state.doublons_ok = False
                st.session_state.encodage_ok = False
                st.session_state.normalisation_ok = False
                st.session_state.clustering_ok = False
            st.session_state.confirm_reset = False
            st.rerun()
        if col_non.button('❌ Non', use_container_width=True):
            st.session_state.confirm_reset = False
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# GUARD — no file
# ══════════════════════════════════════════════════════════════════════════════
if f is None:
    st.markdown("""
<div class='card' style='text-align:center; padding:40px;'>
    <h2 style='color:#1F4E79'>👆 Commencez par importer un fichier</h2>
    <p>Utilisez le panneau de gauche pour charger un fichier <b>CSV, TSV, TXT, Excel, ODS, JSON, Parquet ou ARFF</b>.<br>
    L'interface se débloquera automatiquement après le chargement.</p><br>
    <b>Formats acceptés :</b> .csv .tsv .txt (séparateur auto-détecté), .xlsx .xls .ods, .json, .parquet, .arff<br>
    <b>Encodages supportés :</b> UTF-8, Latin-1
</div>
""", unsafe_allow_html=True)
    st.stop()

df0 = load_data(f)
if df0 is None or df0.empty:
    st.stop()

if st.session_state.get('name') != f.name:
    st.session_state.name = f.name
    st.session_state.orig = df0.copy()
    st.session_state.df = df0.copy()
    st.session_state.nettoyage_ok = False
    st.session_state.doublons_ok = False
    st.session_state.encodage_ok = False
    st.session_state.normalisation_ok = False
    st.session_state.clustering_ok = False

df = st.session_state.df
nums = df.select_dtypes(include='number').columns.tolist()
cats = df.select_dtypes(exclude='number').columns.tolist()
total_nan = int(df.isna().sum().sum())

# Info card
nan_color = '#E45756' if total_nan > 0 else '#54A24B'
st.markdown(
    f"<div class='card'>"
    f"<b>📄 Fichier :</b> {f.name} &nbsp;|&nbsp; "
    f"<b>📊 Lignes :</b> {df.shape[0]} &nbsp;|&nbsp; "
    f"<b>📋 Colonnes :</b> {df.shape[1]} &nbsp;|&nbsp; "
    f"<b style='color:{nan_color}'>❓ NaN : {total_nan}</b>"
    f"</div>",
    unsafe_allow_html=True
)

# Smart warnings for clustering volet
if volet == 'Clustering':
    if total_nan > 0:
        st.warning(
            f"⚠️ **{total_nan} valeurs manquantes** détectées. Elles seront exclues automatiquement du clustering. "
            "Pensez à appliquer le nettoyage dans le volet Prétraitement."
        )
    if not st.session_state.normalisation_ok:
        st.warning(
            "⚠️ **Vous n'avez pas normalisé vos données.** "
            "Les algorithmes basés sur des distances (K-Means, DBSCAN...) sont sensibles aux échelles différentes. "
            "Recommandé : appliquer une normalisation dans Prétraitement → Normalisation."
        )


# ══════════════════════════════════════════════════════════════════════════════
# VOLET PRÉTRAITEMENT
# ══════════════════════════════════════════════════════════════════════════════
if volet == 'Prétraitement':
    st.header('1. Volet Prétraitement')
    tabs = st.tabs(['🔍 Exploration', '🧹 Nettoyage', '🔤 Encodage', '📐 Normalisation', '📊 Visualisation'])

    # ── Exploration ────────────────────────────────────────────────────────
    with tabs[0]:
        st.subheader('Dataset complet')
        st.dataframe(df, use_container_width=True, height=600)
        c1, c2 = st.columns(2)
        with c1:
            st.subheader('Types des colonnes')
            st.dataframe(pd.DataFrame({'Colonne': df.columns, 'Type': df.dtypes.astype(str)}), use_container_width=True)
        with c2:
            st.subheader('Statistiques descriptives')
            st.dataframe(df.describe(include='all').T, use_container_width=True)

    # ── Nettoyage ──────────────────────────────────────────────────────────
    with tabs[1]:
        st.subheader('Stratégie de nettoyage des valeurs manquantes')

        if total_nan == 0:
            st.success('✅ Aucune valeur manquante détectée — le dataset est déjà propre.')
        else:
            n_cols_nan = sum(df[c].isna().any() for c in df.columns)
            st.info(f"ℹ️ **{total_nan} valeurs manquantes** réparties sur **{n_cols_nan} colonne(s)**.")

        col_sn, col_sc = st.columns(2)
        sn = col_sn.selectbox(
            'Stratégie pour colonnes numériques',
            ['Moyenne', 'Médiane', 'Supprimer les lignes'],
            help='Moyenne : rapide mais sensible aux outliers. Médiane : robuste face aux valeurs extrêmes. Supprimer : sûr si peu de NaN.'
        )
        sc = col_sc.selectbox(
            'Stratégie pour colonnes catégorielles',
            ['Mode', "Valeur 'Inconnu'", 'Supprimer les lignes'],
            help='Mode : valeur la plus fréquente. Inconnu : crée une nouvelle catégorie explicite. Supprimer : si peu de NaN.'
        )

        if st.button('🧹 Appliquer le nettoyage', use_container_width=True):
            avant = int(df.isna().sum().sum())
            new_df = clean_missing(df, sn, sc)
            apres = int(new_df.isna().sum().sum())
            remplacees = avant - apres
            lignes_supp = len(df) - len(new_df)
            st.session_state.df = new_df
            st.session_state.nettoyage_ok = True
            if sn == 'Supprimer les lignes' or sc == 'Supprimer les lignes':
                st.success(f"✅ Nettoyage appliqué : **{lignes_supp} ligne(s) supprimée(s)**. Dataset : {len(new_df)} lignes restantes.")
            else:
                st.success(f"✅ Nettoyage appliqué : **{remplacees} valeur(s) remplacée(s)**. Plus aucun NaN restant.")
            st.rerun()

        # Missing values table
        st.markdown('#### Détail par colonne')
        missing_rows = []
        for col in df.columns:
            dtype = 'Numérique' if pd.api.types.is_numeric_dtype(df[col]) else 'Catégorielle'
            n = int(df[col].isna().sum())
            pct = round(n / len(df) * 100, 1) if len(df) > 0 else 0
            missing_rows.append({'Colonne': col, 'Type': dtype, 'Valeurs manquantes': n, '% du total': pct})
        mdf = pd.DataFrame(missing_rows)
        st.dataframe(mdf, use_container_width=True)

        # Doublons
        st.markdown('---')
        st.subheader('Traitement des doublons')

        dups = find_duplicates(df)
        n_extra = int(df.duplicated().sum())
        n_concernees = len(dups)
        n_groupes = int(dups['Groupe de doublons'].nunique()) if n_concernees else 0

        d1, d2, d3 = st.columns(3)
        d1.metric('Doublons (copies en trop)', n_extra,
                  help='Nombre de lignes supprimées avec la stratégie « première/dernière occurrence ».')
        d2.metric('Lignes concernées', n_concernees,
                  help='Toutes les lignes impliquées dans un doublon, y compris l’exemplaire d’origine.')
        d3.metric('Groupes de lignes identiques', n_groupes,
                  help='Nombre de lignes distinctes qui apparaissent plusieurs fois.')

        if n_extra == 0:
            st.success('✅ Aucune ligne en double détectée.')
        else:
            st.warning(f"⚠️ **{n_extra} ligne(s) en double** détectée(s), réparties en **{n_groupes} groupe(s)**.")
            with st.expander(f'👁️ Voir les {n_concernees} lignes concernées', expanded=True):
                st.caption(
                    'Les lignes identiques sont regroupées (même numéro de groupe). '
                    "L'index à gauche est la position d'origine de la ligne dans le dataset."
                )
                st.dataframe(dups, use_container_width=True, height=min(500, 45 + 35 * n_concernees))

            strat_dup = st.selectbox(
                'Stratégie pour les doublons',
                ['Garder la première occurrence', 'Garder la dernière occurrence', 'Supprimer toutes les occurrences'],
                help="Première/dernière : on garde un exemplaire de chaque ligne. "
                     "Supprimer toutes : on retire aussi l'exemplaire d'origine."
            )
            n_supp = n_concernees if strat_dup == 'Supprimer toutes les occurrences' else n_extra
            st.caption(f"Après application : **{len(df) - n_supp}** lignes restantes ({n_supp} supprimée(s)).")

            if st.button('🧹 Appliquer le traitement des doublons', use_container_width=True):
                new_df = remove_duplicates(df, strat_dup)
                st.session_state.df = new_df
                st.session_state.doublons_ok = True
                st.toast(f"✅ {len(df) - len(new_df)} ligne(s) supprimée(s). Dataset : {len(new_df)} lignes.")
                st.rerun()

    # ── Encodage ───────────────────────────────────────────────────────────
    with tabs[2]:
        st.subheader('Encodage des colonnes non numériques')

        if not cats:
            st.success("✅ Aucune colonne non numérique — pas d'encodage nécessaire.")
        else:
            st.info(
                f"ℹ️ **{len(cats)} colonne(s) non numérique(s)** : le clustering n'utilise que les colonnes "
                "numériques, il faut donc les encoder pour qu'elles soient prises en compte."
            )
            if total_nan > 0:
                st.warning(
                    "⚠️ Des valeurs manquantes sont présentes : elles restent NaN après encodage "
                    "(One-Hot : 0 partout). Pensez à appliquer le nettoyage (onglet Nettoyage)."
                )

            st.markdown('#### Colonnes non numériques')
            card_rows = []
            for c in cats:
                sr = df[c]
                card_rows.append({
                    'Colonne': c, 'Type': str(sr.dtype), 'Nb catégories': int(sr.nunique()),
                    'Valeurs manquantes': int(sr.isna().sum()),
                    'Exemples': ', '.join(map(str, sr.dropna().unique()[:3])),
                })
            st.dataframe(pd.DataFrame(card_rows), use_container_width=True)

            sel_enc = st.multiselect(
                'Colonnes à encoder', cats, default=cats,
                help='Seules les colonnes non numériques sont proposées.'
            )
            method_enc = st.radio(
                "Type d'encodage",
                ['Label Encoding', 'One-Hot Encoding', 'Encodage fréquence'], horizontal=True,
                help='Label : un entier par catégorie. One-Hot : une colonne 0/1 par catégorie. Fréquence : la fréquence de la catégorie.'
            )
            st.caption(
                'ℹ️ Label : compact mais crée un ordre artificiel entre catégories. '
                'One-Hot : sans ordre, mais ajoute autant de colonnes que de catégories. '
                'Fréquence : une seule colonne, mais deux catégories de même fréquence deviennent identiques.'
            )

            if sel_enc:
                n_new = int(sum(df[c].nunique() for c in sel_enc))
                if method_enc == 'One-Hot Encoding':
                    st.info(f"ℹ️ One-Hot : {len(sel_enc)} colonne(s) remplacée(s) par **{n_new} nouvelle(s) colonne(s)**.")
                    if n_new > 50:
                        st.warning('⚠️ Beaucoup de colonnes vont être créées (> 50). Préférez Label ou Fréquence pour les colonnes à nombreuses catégories.')
                id_like = [c for c in sel_enc if len(df) > 1 and df[c].nunique() == len(df)]
                if id_like:
                    st.warning(
                        f"⚠️ {', '.join(id_like)} : chaque ligne a une valeur différente "
                        "(probablement un identifiant). Cette colonne n'est pas utile au clustering."
                    )
                with st.expander('👁️ Aperçu de la correspondance (avant application)'):
                    prev = encoding_preview(df, sel_enc, method_enc)
                    if len(prev) > 500:
                        st.caption(f'Aperçu limité aux 500 premières lignes sur {len(prev)}.')
                    st.dataframe(prev.head(500), use_container_width=True, height=320)

            if st.button("🔤 Appliquer l'encodage", use_container_width=True):
                if not sel_enc:
                    st.warning('⚠️ Sélectionnez au moins une colonne.')
                else:
                    new_df = encode_categorical(df, sel_enc, method_enc)
                    st.session_state.df = new_df
                    st.session_state.encodage_ok = True
                    st.toast(
                        f"✅ Encodage ({method_enc}) appliqué sur {len(sel_enc)} colonne(s). "
                        f"Colonnes : {df.shape[1]} → {new_df.shape[1]}."
                    )
                    st.rerun()

            st.markdown('#### Dataset')
            st.dataframe(df, use_container_width=True, height=480)

    # ── Normalisation ──────────────────────────────────────────────────────
    with tabs[3]:
        st.info('ℹ️ Les valeurs négatives après Standardisation sont normales. Avec Min-Max, les valeurs sont entre 0 et 1.')

        if not nums:
            st.warning('⚠️ Aucune colonne numérique disponible pour la normalisation.')
        else:
            if not st.session_state.nettoyage_ok and total_nan > 0:
                st.warning("⚠️ Des valeurs manquantes sont présentes. Appliquez d'abord le nettoyage (onglet Nettoyage).")

            sel = st.multiselect(
                'Colonnes numériques à normaliser', nums, default=nums,
                help='Sélectionnez toutes les colonnes à normaliser avant le clustering.'
            )
            method = st.radio(
                'Méthode de normalisation',
                ['Standardisation', 'Min-Max Scaling'], horizontal=True,
                help='Standardisation : z-score (moyenne=0, écart-type=1). Min-Max : ramène entre 0 et 1.'
            )

            if st.button('📐 Appliquer la normalisation', use_container_width=True):
                st.session_state.df = normalize(df, sel, method)
                st.session_state.normalisation_ok = True
                st.success(f"✅ Normalisation ({method}) appliquée sur {len(sel)} colonne(s) : **{', '.join(sel)}**.")
                st.rerun()

            st.dataframe(df, use_container_width=True, height=480)

    # ── Visualisation ──────────────────────────────────────────────────────
    with tabs[4]:
        typ = st.radio('Type de graphique', ['Boxplot', 'Scatter plot', 'Histogramme'], horizontal=True)

        if not nums:
            st.warning('⚠️ Aucune colonne numérique.')

        elif typ == 'Boxplot':
            st.markdown('### Boxplot')
            b1, b2, b3 = st.columns(3)
            box_cols = b1.multiselect('Colonnes numériques', nums, default=[nums[0]])
            hue_box = b2.selectbox('Comparer par catégorie (optionnel)', [None] + cats)
            show_points = b3.checkbox('Afficher les points', value=True)
            b4, b5, b6 = st.columns(3)
            show_outliers = b4.checkbox('Afficher les outliers', value=True)
            palette = b5.selectbox('Palette', ['Set2', 'tab10', 'viridis', 'pastel'])
            orientation = b6.radio('Orientation', ['Horizontale', 'Verticale'], horizontal=True)

            if not box_cols:
                st.warning('⚠️ Sélectionnez au moins une colonne numérique.')
            else:
                plot_cols = box_cols + ([hue_box] if hue_box else [])
                plot_df = df[plot_cols].dropna()
                fig, ax = plt.subplots(figsize=(11, 5.8))
                if len(box_cols) == 1 and hue_box:
                    c = box_cols[0]
                    if orientation == 'Verticale':
                        sns.boxplot(data=plot_df, x=hue_box, y=c, ax=ax, palette=palette, showfliers=show_outliers)
                        if show_points: sns.stripplot(data=plot_df, x=hue_box, y=c, ax=ax, color='black', alpha=.35, size=3, jitter=True)
                    else:
                        sns.boxplot(data=plot_df, x=c, y=hue_box, ax=ax, palette=palette, showfliers=show_outliers)
                        if show_points: sns.stripplot(data=plot_df, x=c, y=hue_box, ax=ax, color='black', alpha=.35, size=3, jitter=True)
                    ax.set_title(f'Boxplot de {c} par {hue_box}', fontsize=15, fontweight='bold')
                else:
                    melted = plot_df[box_cols].melt(var_name='Variable', value_name='Valeur')
                    if orientation == 'Verticale':
                        sns.boxplot(data=melted, x='Variable', y='Valeur', ax=ax, palette=palette, showfliers=show_outliers)
                        if show_points: sns.stripplot(data=melted, x='Variable', y='Valeur', ax=ax, color='black', alpha=.30, size=3, jitter=True)
                        ax.tick_params(axis='x', rotation=20)
                    else:
                        sns.boxplot(data=melted, x='Valeur', y='Variable', ax=ax, palette=palette, showfliers=show_outliers)
                        if show_points: sns.stripplot(data=melted, x='Valeur', y='Variable', ax=ax, color='black', alpha=.30, size=3, jitter=True)
                    ax.set_title('Comparaison des distributions', fontsize=15, fontweight='bold')
                ax.grid(True, alpha=.25)
                st.pyplot(fig, use_container_width=True)
                rows = []
                for c in box_cols:
                    s = df[c].dropna()
                    q1 = s.quantile(.25); q3 = s.quantile(.75); iqr = q3 - q1
                    low = q1 - 1.5 * iqr; high = q3 + 1.5 * iqr
                    rows.append({'Colonne': c, 'Q1': round(q1, 4), 'Médiane': round(s.median(), 4),
                                 'Q3': round(q3, 4), 'IQR': round(iqr, 4),
                                 'Borne inf.': round(low, 4), 'Borne sup.': round(high, 4),
                                 'Nb outliers': int(((s < low) | (s > high)).sum())})
                st.subheader('Résumé statistique'); st.dataframe(pd.DataFrame(rows), use_container_width=True)

        elif typ == 'Histogramme':
            c = st.selectbox('Colonne', nums)
            fig, ax = plt.subplots(figsize=(10, 4.6))
            sns.histplot(df[c].dropna(), kde=True, ax=ax, color='#54A24B')
            ax.set_title(f'Distribution de {c}', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=.25)
            st.pyplot(fig, use_container_width=True)

        elif len(nums) >= 2:
            st.markdown('### Scatter plot')
            col1, col2, col3 = st.columns(3)
            x = col1.selectbox('Variable X', nums, index=0)
            y = col2.selectbox('Variable Y', nums, index=1)
            hue = col3.selectbox('Couleur par catégorie', [None] + cats)
            col4, col5, col6 = st.columns(3)
            size_col = col4.selectbox('Taille des points (optionnel)', [None] + nums)
            show_reg = col5.checkbox('Ligne de tendance', value=True)
            alpha = col6.slider('Transparence', 0.2, 1.0, 0.75, 0.05)

            needed_cols = []
            for col in [x, y, hue, size_col]:
                if col is not None and col not in needed_cols:
                    needed_cols.append(col)
            plot_df = df[needed_cols].dropna()

            if x == y:
                st.warning('⚠️ Choisissez deux variables différentes pour X et Y.')
                corr = None
            elif len(plot_df) > 1:
                corr = plot_df[x].astype(float).corr(plot_df[y].astype(float))
            else:
                corr = None

            if corr is not None and pd.notna(corr):
                st.metric('Corrélation de Pearson (X/Y)', f'{corr:.3f}',
                          help='Proche de ±1 : forte corrélation. Proche de 0 : pas de corrélation linéaire.')

            fig, ax = plt.subplots(figsize=(11, 6.2))
            sns.scatterplot(data=plot_df, x=x, y=y, hue=hue, size=size_col, sizes=(35, 220),
                            palette='tab10', alpha=alpha, edgecolor='white', linewidth=0.6, ax=ax)
            if show_reg and hue is None and x != y and len(plot_df) > 1:
                sns.regplot(data=plot_df, x=x, y=y, scatter=False, ax=ax, color='#E45756', line_kws={'linewidth': 2.3})
            ax.set_title(f'Scatter plot : {x} vs {y}', fontsize=15, fontweight='bold')
            ax.set_xlabel(x, fontsize=12, fontweight='bold')
            ax.set_ylabel(y, fontsize=12, fontweight='bold')
            ax.grid(True, alpha=.25)
            if hue or size_col:
                ax.legend(title='Légende', bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)
            st.pyplot(fig, use_container_width=True)
        else:
            st.warning('⚠️ Il faut au moins 2 colonnes numériques pour le scatter plot.')


# ══════════════════════════════════════════════════════════════════════════════
# VOLET CLUSTERING
# ══════════════════════════════════════════════════════════════════════════════
elif volet == 'Clustering':
    st.header('2. Volet Clustering')

    if not nums:
        st.warning('⚠️ Aucune variable numérique disponible.')
        st.stop()

    cols = st.multiselect(
        'Variables numériques à utiliser', nums, default=nums,
        help='Seules les colonnes numériques sont utilisées pour le clustering.'
    )
    if not cols:
        st.warning('⚠️ Sélectionnez au moins une variable numérique.')
        st.stop()

    X = df[cols].dropna()
    if len(X) < 3:
        st.warning('⚠️ Données insuffisantes (moins de 3 lignes après suppression des NaN).')
        st.stop()

    if len(X) < len(df):
        st.info(f"ℹ️ {len(df) - len(X)} ligne(s) exclues (NaN). Le clustering portera sur **{len(X)} lignes**.")

    st.markdown('---')
    c1, c2, c3 = st.columns(3)
    alg = c1.selectbox(
        'Algorithme', ['K-Means', 'K-Medoids', 'DBSCAN', 'DIANA', 'AGNES'],
        help='K-Means/K-Medoids : partitionnement. DBSCAN : densité. DIANA/AGNES : hiérarchique.'
    )
    maxk = min(12, max(3, len(X) - 1))
    k = 3; eps = 0.5; ms = 5; link = 'ward'
    agnes_seuil = None; diana_seuil = None

    # ── DBSCAN ────────────────────────────────────────────────────────────
    if alg == 'DBSCAN':
        eps = c2.slider('eps — rayon de voisinage', 0.1, 10.0, 0.5, 0.1,
                        help='Distance max entre deux voisins. Utilisez le graphe k-distance pour choisir.')
        ms = c3.slider('minPts — points minimum', 2, 20, 5,
                       help='Nb minimum de points dans un voisinage pour former un point noyau.')
        st.markdown('---')
        if st.button('📉 Afficher le graphe k-distance (aide au choix de eps)'):
            from sklearn.neighbors import NearestNeighbors
            st.caption('Le "coude" de la courbe indique un bon epsilon. La ligne rouge = valeur eps actuelle.')
            nbrs = NearestNeighbors(n_neighbors=ms).fit(X)
            distances, _ = nbrs.kneighbors(X)
            k_dists = np.sort(distances[:, -1])[::-1]
            fig, ax = plt.subplots(figsize=(10, 4.5))
            ax.plot(k_dists, color='#4C78A8', linewidth=2)
            ax.axhline(y=eps, color='#E45756', linestyle='--', linewidth=2, label=f'eps actuel = {eps}')
            ax.set_title(f'Graphe k-distance (k = {ms})', fontsize=14, fontweight='bold')
            ax.set_xlabel('Points triés par distance décroissante')
            ax.set_ylabel(f'Distance au {ms}ème voisin')
            ax.grid(True, alpha=.25); ax.legend()
            st.pyplot(fig, use_container_width=True)
        st.caption("ℹ️ DBSCAN ne dépend pas de k : la courbe Elbow n'est pas applicable.")

    # ── K-Means / K-Medoids ───────────────────────────────────────────────
    elif alg in ['K-Means', 'K-Medoids']:
        max_k = c2.slider('k max pour Elbow', 3, maxk, min(8, maxk),
                          help='Nombre maximum de clusters à tester dans la courbe Elbow.')
        k = c3.slider('k — nombre de clusters', 2, min(10, len(X) - 1), min(3, len(X) - 1),
                      help='Nombre de clusters à former. Consultez la courbe Elbow pour choisir.')
        st.markdown('---')
        if st.button('📈 Lancer la courbe Elbow'):
            with st.spinner('Calcul de la courbe Elbow...'):
                ks, vals = elbow(X, alg, max_k)
            best_k = best_k_from_elbow(ks, vals)
            fig, ax = plt.subplots(figsize=(10, 4.8))
            ax.plot(ks, vals, marker='o', linewidth=2.5, color='#4C78A8', label='Inertie / dispersion')
            ax.fill_between(ks, vals, alpha=.08, color='#4C78A8')
            if best_k is not None:
                best_val = vals[ks.index(best_k)]
                ax.scatter([best_k], [best_val], s=170, color='#E45756', edgecolor='white',
                           linewidth=1.2, zorder=5, label=f'Meilleur k estimé = {best_k}')
                ax.axvline(best_k, color='#E45756', linestyle='--', alpha=.75)
                ax.annotate(f'Meilleur k ≈ {best_k}', xy=(best_k, best_val),
                            xytext=(best_k + 0.15, best_val), fontsize=11, fontweight='bold',
                            color='#E45756', arrowprops=dict(arrowstyle='->', color='#E45756'))
                st.success(f'✅ Meilleur k estimé : **{best_k}**. Ajustez le slider "k" ci-dessus.')
            ax.set_xlabel('Nombre de clusters k', fontsize=12, fontweight='bold')
            ax.set_ylabel('Inertie / dispersion', fontsize=12, fontweight='bold')
            ax.set_title(f'Courbe Elbow — {alg}', fontsize=15, fontweight='bold')
            ax.grid(True, alpha=.25); ax.legend()
            st.pyplot(fig, use_container_width=True)
            elbow_df = pd.DataFrame({'k': ks, 'Inertie/dispersion': vals})
            elbow_df['Meilleur k'] = elbow_df['k'].apply(lambda v: '✔' if v == best_k else '')
            st.dataframe(elbow_df, use_container_width=True)

    # ── AGNES ─────────────────────────────────────────────────────────────
    elif alg == 'AGNES':
        diam = max_diameter(X)
        agnes_seuil = c2.slider('Seuil de coupure', 0.0, float(diam),
                                float(diam * 0.45) if diam > 0 else 0.0,
                                help='Niveau de coupure de la hiérarchie. Bas = plus de clusters. Haut = moins de clusters.')
        link = st.selectbox('Méthode de liaison', ['single', 'complete', 'average', 'ward'],
                            help='ward : minimise la variance intra-cluster (recommandé). complete : distance max. average : distance moyenne. single : distance min.')
        st.caption("ℹ️ AGNES est hiérarchique agglomératif : fusions successives jusqu'au seuil choisi.")
        st.markdown('---')
        afficher_dendrogramme_agnes(X, link, agnes_seuil)

    # ── DIANA ─────────────────────────────────────────────────────────────
    elif alg == 'DIANA':
        diam = max_diameter(X)
        diana_seuil = c2.slider('Seuil de division', 0.0, float(diam),
                                float(diam * 0.45) if diam > 0 else 0.0,
                                help='Si le diamètre d\'un cluster dépasse ce seuil, il est divisé en deux.')
        st.caption("ℹ️ DIANA est hiérarchique divisif : divisions successives tant que le diamètre dépasse le seuil.")
        st.markdown('---')
        afficher_dendrogramme_diana(X, diana_seuil)

    # ── Run clustering ────────────────────────────────────────────────────
    st.markdown('---')
    if st.button('🚀 Lancer le clustering', use_container_width=True):
        with st.spinner(f'Clustering en cours avec {alg}...'):
            m, labels = run(X, alg, k, eps, ms, link, agnes_seuil=agnes_seuil, diana_seuil=diana_seuil)

        n_clusters = len(set(labels)) - (1 if -1 in set(labels) else 0)
        score_sil = sil(X, labels)
        ss = sil_samples(X, labels)
        st.session_state.clustering_ok = True

        # Metrics
        col_a, col_b, col_c, col_d = st.columns(4)
        col_a.metric('Algorithme', alg)
        col_b.metric('Clusters', n_clusters)
        col_c.metric('Outliers (bruit)', int((labels == -1).sum()),
                     help='Points non assignés à un cluster — uniquement pour DBSCAN.')
        col_d.metric('Silhouette ↑', f'{score_sil:.4f}' if pd.notna(score_sil) else 'N/A',
                     help='Entre -1 et 1. Plus proche de 1 = clusters bien séparés et denses.')

        st.subheader('Résumé des clusters')
        st.dataframe(summary(labels), use_container_width=True)

        st.subheader('Représentants des clusters')
        st.dataframe(reps(X, m, alg, labels), use_container_width=True)

        P, info = project(X)
        P['Cluster'] = labels.astype(str)
        st.caption(f'ℹ️ {info}')
        fig, ax = plt.subplots(figsize=(9, 6))
        sns.scatterplot(data=P, x='Axe 1', y='Axe 2', hue='Cluster', palette='tab10', ax=ax)
        ax.set_title('Projection 2D des clusters (PCA)', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=.25)
        st.pyplot(fig, use_container_width=True)

        res = df.loc[X.index].copy()
        res['Cluster'] = labels
        res['Silhouette_ligne'] = pd.Series(ss, index=X.index).round(4)
        res['PCA_Axe_1'] = P['Axe 1'].values.round(4)
        res['PCA_Axe_2'] = P['Axe 2'].values.round(4)

        st.subheader('Tableau détaillé')
        st.dataframe(res, use_container_width=True, height=600)
        st.download_button(
            '⬇️ Télécharger les résultats (CSV)',
            res.to_csv(index=False).encode('utf-8'),
            'resultats_clustering.csv', 'text/csv',
            use_container_width=True
        )


# ══════════════════════════════════════════════════════════════════════════════
# VOLET CLASSIFICATION
# ══════════════════════════════════════════════════════════════════════════════
elif volet == 'Classification':
    st.header('3. Classification')

    # 1. Choix de l'algorithme
    st.subheader("1. Choix de l'algorithme")

    algorithm = st.selectbox(
        "Sélectionner un algorithme",
        ["KNN", "Gaussian Naive Bayes"]
    )

    if algorithm == "KNN":
        st.info(
            "KNN : classe une observation selon les classes "
            "de ses K plus proches voisins."
        )
    else:
        st.info(
            "Gaussian Naive Bayes : utilise le théorème de Bayes "
            "et suppose une distribution gaussienne des variables."
        )

    # 2. Vérification du dataset
    if len(df.columns) < 2:
        st.warning("Le dataset doit contenir au moins deux colonnes.")
        st.stop()

    # 3. Configuration des données
    st.markdown("### 2. Configuration des données")

    target = st.selectbox(
        "Choisir la variable cible (Target)",
        df.columns
    )

    available_features = [
        c for c in nums if c != target
    ]

    if not available_features:
        st.warning(
            "Aucune variable numérique explicative disponible. "
            "Encodez les variables catégorielles dans Prétraitement."
        )
        st.stop()

    features = st.multiselect(
        "Choisir les variables explicatives",
        available_features,
        default=available_features
    )

    if not features:
        st.warning("Sélectionnez au moins une variable explicative.")
        st.stop()

    # 4. Préparation des données
    data = df[features + [target]].dropna()

    X = data[features]
    y = data[target]

    # Vérification de la variable cible
    target_type = type_of_target(y)

    if target_type not in ["binary", "multiclass"]:
        st.error(
            "La variable cible doit contenir des classes "
            "(exemple : 0/1 ou A/B/C), et non des valeurs continues."
        )
        st.stop()

    if y.nunique() < 2:
        st.warning("La cible doit contenir au moins deux classes.")
        st.stop()

    if y.value_counts().min() < 2:
        st.warning(
            "Chaque classe doit contenir au moins deux observations."
        )
        st.stop()

    if len(data) < 5:
        st.warning("Pas assez de données pour effectuer la classification.")
        st.stop()

    # 5. Informations sur les données
    st.markdown("### 3. Informations sur les données")

    c1, c2, c3 = st.columns(3)

    c1.metric("Observations disponibles", len(data))
    c2.metric("Variables explicatives", len(features))
    c3.metric("Nombre de classes", y.nunique())

    st.markdown("#### Répartition des classes")

    st.dataframe(
        y.value_counts().rename_axis("Classe").reset_index(
            name="Effectif"
        ),
        use_container_width=True
    )

    # 6. Paramètres d'apprentissage
    st.markdown("---")
    st.markdown("### 4. Paramètres d'apprentissage")

    test_size = st.slider(
        "Pourcentage des données de test",
        min_value=10,
        max_value=40,
        value=20,
        step=5
    )

    test_count = math.ceil(len(data) * test_size / 100)
    train_count = len(data) - test_count

    if train_count < 1 or test_count < 1:
        st.warning("Nombre de données insuffisant.")
        st.stop()

    class_counts = y.value_counts()

    stratify_y = (
        y if class_counts.min() >= 2
        and test_count >= y.nunique()
        and train_count >= y.nunique()
        else None
    )

    if stratify_y is None:
        st.warning(
            "La répartition exacte des classes entre apprentissage "
            "et test n'est pas garantie."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size / 100,
        random_state=42,
        stratify=stratify_y
    )

    st.caption(
        f"Apprentissage : {len(X_train)} observations | "
        f"Test : {len(X_test)} observations"
    )

    # 7. Paramètres spécifiques à KNN
    if algorithm == "KNN":

        col1, col2, col3 = st.columns(3)

        k = col1.slider(
            "Nombre de voisins (K)",
            min_value=1,
            max_value=min(20, len(X_train)),
            value=min(5, len(X_train))
        )

        weights = col2.selectbox(
            "Pondération des voisins",
            ["uniform", "distance"]
        )

        metric = col3.selectbox(
            "Distance",
            ["euclidean", "manhattan"]
        )

    # 8. Entraînement et évaluation
    st.markdown("---")

    if st.button(
        "🚀 Lancer la classification",
        use_container_width=True
    ):

        with st.spinner("Classification en cours..."):

            # Création du modèle
            if algorithm == "KNN":

                model = Pipeline([
                    ("scaler", StandardScaler()),
                    ("knn", KNeighborsClassifier(
                        n_neighbors=k,
                        weights=weights,
                        metric=metric
                    ))
                ])

            else:
                model = GaussianNB()

            # Entraînement
            model.fit(X_train, y_train)

            # Prédictions
            y_pred = model.predict(X_test)

            # Accuracy
            accuracy = accuracy_score(y_test, y_pred)

            st.success(
                f"Classification {algorithm} terminée avec succès !"
            )

            # 9. Résultats
            st.markdown("### 5. Résultats de classification")

            c1, c2, c3 = st.columns(3)

            c1.metric("Algorithme", algorithm)
            c2.metric("Accuracy", f"{accuracy * 100:.2f}%")
            c3.metric("Données de test", len(X_test))

            # Rapport de classification
            st.markdown("#### Rapport de classification")

            report = classification_report(
                y_test,
                y_pred,
                output_dict=True,
                zero_division=0
            )

            report_df = pd.DataFrame(report).T.round(4)

            st.dataframe(
                report_df,
                use_container_width=True
            )

            # Matrice de confusion
            st.markdown("#### Matrice de confusion")

            labels = model.classes_ if algorithm == "KNN" else np.unique(
                np.concatenate([np.asarray(y_test), np.asarray(y_pred)])
            )

            cm = confusion_matrix(
                y_test,
                y_pred,
                labels=labels
            )

            fig, ax = plt.subplots(figsize=(8, 6))

            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=labels,
                yticklabels=labels,
                ax=ax
            )

            ax.set_xlabel("Classe prédite")
            ax.set_ylabel("Classe réelle")
            ax.set_title(f"Matrice de confusion - {algorithm}")

            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            # Détail des prédictions
            st.markdown("#### Détail des prédictions")

            results = X_test.copy()
            results["Classe réelle"] = y_test
            results["Classe prédite"] = y_pred

            results["Résultat"] = np.where(
                y_test.to_numpy() == y_pred,
                "Correct",
                "Incorrect"
            )

            st.dataframe(
                results,
                use_container_width=True
            )

            # Téléchargement
            st.download_button(
                "⬇️ Télécharger les résultats (CSV)",
                results.to_csv(index=False).encode("utf-8"),
                f"resultats_{algorithm.replace(' ', '_')}.csv",
                "text/csv",
                use_container_width=True
            )


# ══════════════════════════════════════════════════════════════════════════════
# VOLET RÉGRESSION
# ══════════════════════════════════════════════════════════════════════════════
else:
    st.header('4. Régression')
    st.caption(
        "Régression linéaire simple (1 variable) et multiple (plusieurs variables) "
        "pour prédire une variable cible **continue**."
    )

    # 1. Vérifications
    if len(nums) < 2:
        st.warning(
            "Il faut au moins 2 colonnes numériques (1 cible + 1 variable explicative). "
            "Encodez les colonnes catégorielles dans Prétraitement si besoin."
        )
        st.stop()

    # 2. Choix du type de régression
    st.subheader('1. Type de régression')
    reg_mode = st.radio(
        'Modèle',
        ['Régression simple', 'Régression multiple', 'Comparer simple et multiple'],
        horizontal=True,
        help="Simple : Y = aX + b (une seule variable). "
             "Multiple : Y = b0 + b1·X1 + ... + bn·Xn."
    )

    # 3. Configuration des données
    st.subheader('2. Configuration des données')
    target_r = st.selectbox(
        'Variable cible (continue)', nums,
        help="La cible doit être une valeur numérique continue (ex : prix, progression d'une maladie)."
    )
    feats_available = [c for c in nums if c != target_r]

    if df[target_r].nunique() <= 10:
        st.warning(
            f"⚠️ « {target_r} » ne prend que {df[target_r].nunique()} valeurs distinctes : "
            "elle ressemble à une variable de classe. Utilisez plutôt le volet Classification."
        )

    simple_feat = None
    if reg_mode in ['Régression simple', 'Comparer simple et multiple']:
        default_idx = feats_available.index('bmi') if 'bmi' in feats_available else 0
        simple_feat = st.selectbox(
            'Variable explicative pour la régression simple (X)',
            feats_available, index=default_idx
        )

    multi_feats = []
    if reg_mode in ['Régression multiple', 'Comparer simple et multiple']:
        multi_feats = st.multiselect(
            'Variables explicatives pour la régression multiple',
            feats_available, default=feats_available
        )
        if len(multi_feats) < 2:
            st.warning('⚠️ Sélectionnez au moins 2 variables pour la régression multiple.')
            st.stop()

    used_cols = list(dict.fromkeys(([simple_feat] if simple_feat else []) + multi_feats + [target_r]))
    data_r = df[used_cols].dropna()

    if len(data_r) < 10:
        st.warning('⚠️ Pas assez de données (moins de 10 lignes après suppression des NaN).')
        st.stop()
    if len(data_r) < len(df):
        st.info(f"ℹ️ {len(df) - len(data_r)} ligne(s) exclues (NaN). La régression portera sur **{len(data_r)} lignes**.")

    # 4. Corrélations avec la cible
    with st.expander('📊 Corrélations avec la cible', expanded=False):
        corr_all = df[feats_available + [target_r]].corr()[target_r].drop(target_r).sort_values(ascending=False)
        st.dataframe(corr_all.rename('Corrélation').round(3).to_frame(), use_container_width=True)
        fig_c, ax_c = plt.subplots(figsize=(8, 5))
        sns.heatmap(df[feats_available + [target_r]].corr(), annot=len(feats_available) <= 12,
                    fmt='.2f', cmap='coolwarm', center=0, ax=ax_c)
        ax_c.set_title('Matrice de corrélation', fontsize=13, fontweight='bold')
        st.pyplot(fig_c, use_container_width=True)
        plt.close(fig_c)

    # 5. Paramètres d'apprentissage
    st.markdown('---')
    st.subheader("3. Paramètres d'apprentissage")
    p1, p2 = st.columns(2)
    test_pct = p1.slider('Pourcentage des données de test', 10, 40, 20, 5, key='reg_test')
    seed = p2.number_input('Graine aléatoire (random_state)', 0, 9999, 42, key='reg_seed')

    y_all = data_r[target_r]
    idx_train, idx_test = train_test_split(
        data_r.index, test_size=test_pct / 100, random_state=int(seed)
    )
    y_train_r, y_test_r = y_all.loc[idx_train], y_all.loc[idx_test]
    st.caption(f'Apprentissage : {len(idx_train)} observations | Test : {len(idx_test)} observations')

    st.markdown('---')

    # ── Fonctions utilitaires ─────────────────────────────────────────────
    def reg_metrics(y_true, y_pred):
        mse = mean_squared_error(y_true, y_pred)
        return {
            'MSE': mse,
            'RMSE': float(np.sqrt(mse)),
            'MAE': mean_absolute_error(y_true, y_pred),
            'R²': r2_score(y_true, y_pred),
        }

    def fit_model(feats):
        mdl = LinearRegression().fit(data_r.loc[idx_train, feats], y_train_r)
        pred = mdl.predict(data_r.loc[idx_test, feats])
        return mdl, pred

    def equation(mdl, feats):
        if len(feats) == 1:
            return f"{target_r} = {mdl.coef_[0]:.4f} × {feats[0]} + {mdl.intercept_:.4f}"
        terms = ' + '.join(f"({c:.3f}·{n})" for n, c in zip(feats, mdl.coef_))
        return f"{target_r} = {mdl.intercept_:.3f} + {terms}"

    # 6. Lancement
    if st.button('🚀 Lancer la régression', use_container_width=True):
        models = {}   # nom -> (modèle, prédictions, liste de variables)

        with st.spinner('Régression en cours...'):
            if simple_feat:
                m_s, p_s = fit_model([simple_feat])
                models[f'Simple ({simple_feat})'] = (m_s, p_s, [simple_feat])
            if multi_feats:
                m_m, p_m = fit_model(multi_feats)
                models[f'Multiple ({len(multi_feats)} variables)'] = (m_m, p_m, multi_feats)

        st.success('Régression terminée avec succès !')

        # ── Régression simple : équation + droite ─────────────────────────
        if simple_feat:
            name_s = f'Simple ({simple_feat})'
            mdl_s, pred_s, _ = models[name_s]
            st.markdown('### 📈 Régression linéaire simple')
            a, b = mdl_s.coef_[0], mdl_s.intercept_
            st.code(equation(mdl_s, [simple_feat]), language=None)
            st.caption(
                f"Pente a = {a:.4f} : quand « {simple_feat} » augmente d'une unité, "
                f"« {target_r} » {'augmente' if a > 0 else 'diminue'} en moyenne de {abs(a):.4f}. "
                f"Ordonnée à l'origine b = {b:.4f}."
            )

            fig, ax = plt.subplots(figsize=(9, 5.5))
            ax.scatter(data_r.loc[idx_train, simple_feat], y_train_r, alpha=.4, label='Apprentissage')
            ax.scatter(data_r.loc[idx_test, simple_feat], y_test_r, alpha=.8, color='green', label='Test')
            xs = np.linspace(data_r[simple_feat].min(), data_r[simple_feat].max(), 100)
            ax.plot(xs, mdl_s.predict(pd.DataFrame({simple_feat: xs})), color='red', lw=2,
                    label='Droite de régression')
            ax.set_xlabel(simple_feat); ax.set_ylabel(target_r)
            ax.set_title('Régression linéaire simple', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=.25); ax.legend()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        # ── Régression multiple : coefficients ────────────────────────────
        if multi_feats:
            name_m = f'Multiple ({len(multi_feats)} variables)'
            mdl_m, pred_m, _ = models[name_m]
            st.markdown('### 📊 Régression linéaire multiple')
            st.code(equation(mdl_m, multi_feats), language=None)

            coefs = pd.Series(mdl_m.coef_, index=multi_feats).sort_values()
            fig, ax = plt.subplots(figsize=(8, max(3.5, 0.45 * len(coefs) + 1.5)))
            colors = ['#E45756' if v < 0 else '#4C78A8' for v in coefs.values]
            ax.barh(coefs.index, coefs.values, color=colors)
            ax.axvline(0, color='k', lw=.8)
            ax.set_title('Coefficients de la régression multiple', fontsize=14, fontweight='bold')
            ax.grid(True, axis='x', alpha=.25)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.caption(
                "Un coefficient positif augmente la valeur prédite, un coefficient négatif la diminue "
                "(toutes choses égales par ailleurs). Les coefficients ne sont comparables entre eux que "
                "si les variables sont à la même échelle (voir Prétraitement → Normalisation). "
                "Des variables fortement corrélées entre elles (multicolinéarité) peuvent rendre les coefficients instables."
            )

        # ── Évaluation : métriques de régression ──────────────────────────
        st.markdown('### 🎯 Évaluation : métriques de régression')
        st.caption("La cible est continue : on utilise MSE, RMSE, MAE et R².")
        res_df = pd.DataFrame({n: reg_metrics(y_test_r, v[1]) for n, v in models.items()}).T
        st.dataframe(res_df.round(4), use_container_width=True)

        cm_cols = st.columns(len(models))
        for col_, (n, v) in zip(cm_cols, models.items()):
            r2v = r2_score(y_test_r, v[1])
            col_.metric(f'R² — {n}', f'{r2v:.3f}',
                        help="Part de la variance de la cible expliquée par le modèle (1 = parfait, 0 = pas mieux que la moyenne).")

        if len(models) == 2:
            names = list(models.keys())
            r2_a = r2_score(y_test_r, models[names[0]][1])
            r2_b = r2_score(y_test_r, models[names[1]][1])
            best = names[0] if r2_a >= r2_b else names[1]
            st.info(f"ℹ️ Meilleur modèle selon le R² : **{best}**.")

        # Réel vs prédit
        fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5), squeeze=False)
        for ax, (n, v) in zip(axes[0], models.items()):
            ax.scatter(y_test_r, v[1], alpha=.6)
            lim = [min(y_test_r.min(), v[1].min()), max(y_test_r.max(), v[1].max())]
            ax.plot(lim, lim, 'r--', label='Prédiction parfaite')
            ax.set_xlabel('Valeur réelle'); ax.set_ylabel('Valeur prédite')
            ax.set_title(n, fontsize=13, fontweight='bold')
            ax.grid(True, alpha=.25); ax.legend()
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # Résidus
        with st.expander('📉 Analyse des résidus'):
            fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 4.5), squeeze=False)
            for ax, (n, v) in zip(axes[0], models.items()):
                resid = y_test_r.values - v[1]
                ax.scatter(v[1], resid, alpha=.6)
                ax.axhline(0, color='r', ls='--')
                ax.set_xlabel('Valeur prédite'); ax.set_ylabel('Résidu (réel − prédit)')
                ax.set_title(n, fontsize=13, fontweight='bold')
                ax.grid(True, alpha=.25)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.caption("Des résidus répartis au hasard autour de 0 indiquent un bon ajustement linéaire.")

        # ── Évaluation : métriques de classification (cible binarisée) ────
        st.markdown('### 🧮 Métriques de classification (cible binarisée)')
        st.caption(
            "Accuracy, Precision, Recall et F1 sont des métriques de classification : on binarise donc la cible. "
            "Classe 1 si la valeur > médiane du jeu d'apprentissage, sinon 0 ; "
            "les prédictions sont binarisées avec le même seuil."
        )
        seuil = y_train_r.median()
        st.write(f"Seuil (médiane d'apprentissage) : **{seuil:.3f}**")
        yb_true = (y_test_r > seuil).astype(int)

        clf_rows, yb_preds = {}, {}
        for n, v in models.items():
            yb = (v[1] > seuil).astype(int)
            yb_preds[n] = yb
            clf_rows[n] = {
                'Accuracy': accuracy_score(yb_true, yb),
                'Precision': precision_score(yb_true, yb, zero_division=0),
                'Recall': recall_score(yb_true, yb, zero_division=0),
                'F1-score': f1_score(yb_true, yb, zero_division=0),
            }
        st.dataframe(pd.DataFrame(clf_rows).T.round(4), use_container_width=True)

        fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4), squeeze=False)
        for ax, (n, yb) in zip(axes[0], yb_preds.items()):
            ConfusionMatrixDisplay(confusion_matrix(yb_true, yb, labels=[0, 1])).plot(ax=ax, colorbar=False)
            ax.set_title(f'Matrice de confusion — {n}', fontsize=11, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # ── Détail des prédictions + téléchargement ───────────────────────
        st.markdown('### 📋 Détail des prédictions')
        out = data_r.loc[idx_test].copy()
        out['Valeur réelle'] = y_test_r
        for n, v in models.items():
            out[f'Prédit — {n}'] = np.round(v[1], 3)
            out[f'Erreur — {n}'] = np.round(y_test_r.values - v[1], 3)
        st.dataframe(out, use_container_width=True, height=400)
        st.download_button(
            '⬇️ Télécharger les résultats (CSV)',
            out.to_csv(index=False).encode('utf-8'),
            'resultats_regression.csv', 'text/csv',
            use_container_width=True
        )