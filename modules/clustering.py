import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, silhouette_samples, pairwise_distances
from sklearn.decomposition import PCA

# --- Implémentation simple de K-Medoids ---
class KMedoids:
    def __init__(self, k=3): 
        self.k = k

    def fit(self, X):
        X = np.asarray(X)
        rng = np.random.default_rng(42)  # générateur aléatoire reproductible
        medoids = rng.choice(len(X), self.k, replace=False)  # choix aléatoire des médoïdes initiaux
        D = pairwise_distances(X)  # matrice des distances

        # Boucle d’optimisation
        for _ in range(100):
            labels = np.argmin(D[:, medoids], axis=1)  # attribution au médoïde le plus proche
            new = medoids.copy()
            for i in range(self.k):
                idx = np.where(labels == i)[0]
                if len(idx):
                    # choisir le point minimisant la somme des distances intra-cluster
                    new[i] = idx[np.argmin(D[np.ix_(idx, idx)].sum(axis=1))]
            if np.array_equal(new, medoids): 
                break  # convergence
            medoids = new

        # Sauvegarde des résultats
        self.medoids_indices_ = medoids
        self.labels_ = np.argmin(D[:, medoids], axis=1)
        self.inertia_ = float(np.sum(np.min(D[:, medoids], axis=1)))
        return self


# --- Diamètre maximal d’un cluster (utilisé pour DIANA) ---
def max_diameter(X):
    A = np.asarray(X)
    if len(A) <= 1: return 0.0
    return float(pairwise_distances(A).max())


# --- DIANA : clustering hiérarchique divisif ---
def diana(X, seuil=None, max_clusters=30):
    # On divise les clusters tant que leur diamètre dépasse un seuil
    A = np.asarray(X)
    clusters = [np.arange(len(A))]
    if seuil is None: seuil = 0.0
    max_clusters = min(max_clusters, len(A))

    while len(clusters) < max_clusters:
        diam = [0.0 if len(i) <= 1 else float(pairwise_distances(A[i]).max()) for i in clusters]
        p = int(np.argmax(diam))  # cluster le plus large
        if diam[p] <= seuil: break
        idx = clusters.pop(p)

        # Si cluster trop petit, on arrête
        if len(idx) <= 2:
            clusters.append(idx); break

        # Division en 2 sous-clusters avec K-Means
        lab = KMeans(n_clusters=2, random_state=42, n_init=10).fit_predict(A[idx])
        if (lab == 0).sum() == 0 or (lab == 1).sum() == 0:
            clusters.append(idx); break
        clusters += [idx[lab == 0], idx[lab == 1]]

    # Attribution des labels finaux
    labels = np.empty(len(A), dtype=int)
    for i, idx in enumerate(clusters): labels[idx] = i

    class M: pass
    m = M(); m.labels_ = labels; m.seuil_ = seuil
    return m, labels


# --- Fonction générique pour exécuter un algorithme ---
def run(X, alg, k=3, eps=.5, min_samples=5, linkage='ward', agnes_seuil=None, diana_seuil=None):
    if alg == 'K-Means':
        m = KMeans(n_clusters=k, random_state=42, n_init=10)
        return m, m.fit_predict(X)
    if alg == 'K-Medoids':
        m = KMedoids(k).fit(X.values)
        return m, m.labels_
    if alg == 'DBSCAN':
        m = DBSCAN(eps=eps, min_samples=min_samples)
        return m, m.fit_predict(X)
    if alg == 'AGNES':
        # AGNES = clustering hiérarchique agglomératif
        if agnes_seuil is not None:
            m = AgglomerativeClustering(n_clusters=None, distance_threshold=agnes_seuil, linkage=linkage)
        else:
            m = AgglomerativeClustering(n_clusters=k, linkage=linkage)
        return m, m.fit_predict(X)
    return diana(X, seuil=diana_seuil)


# --- Dispersion intra-cluster (alternative à inertia) ---
def dispersion(X, labels):
    A = np.asarray(X); total = 0.0
    for lab in set(labels):
        if lab == -1: continue  # ignore bruit DBSCAN
        P = A[np.asarray(labels) == lab]
        if len(P): total += float(((P - P.mean(axis=0))**2).sum())
    return total


# --- Méthode du coude (elbow) ---
def elbow(X, alg, max_k):
    ks = list(range(2, min(max_k, len(X)-1)+1))
    vals = []
    for k in ks:
        m, lab = run(X, alg, k=k)
        vals.append(float(getattr(m, 'inertia_', dispersion(X, lab))))
    return ks, vals


# --- Détermination automatique du "meilleur k" ---
def best_k_from_elbow(ks, vals):
    if len(ks) < 3 or max(vals) == min(vals): 
        return ks[0] if ks else None
    x = (np.array(ks) - min(ks)) / (max(ks) - min(ks))
    y = (np.array(vals) - min(vals)) / (max(vals) - min(vals))
    p1 = np.array([x[0], y[0]]); p2 = np.array([x[-1], y[-1]])
    distances = [abs(np.cross(p2-p1, p1-np.array([xi, yi]))) / np.linalg.norm(p2-p1) for xi, yi in zip(x, y)]
    return ks[int(np.argmax(distances))]


# --- Silhouette globale ---
def sil(X, labels):
    labs = set(labels)
    if len(labs) < 2 or len(labs) >= len(X) or (-1 in labs and len(labs) <= 2): 
        return np.nan
    return float(silhouette_score(X, labels))


# --- Silhouette par point ---
def sil_samples(X, labels):
    labs = set(labels)
    if len(labs) < 2 or len(labs) >= len(X) or (-1 in labs and len(labs) <= 2): 
        return np.full(len(X), np.nan)
    return silhouette_samples(X, labels)


# --- Résumé des clusters ---
def summary(labels):
    s = pd.Series(labels)
    c = s.value_counts().sort_index()
    names = ['Bruit / outliers' if i == -1 else str(i) for i in c.index]
    return pd.DataFrame({'Cluster': names, 'Nombre de lignes': c.values, 'Pourcentage (%)': (c.values/len(s)*100).round(2)})


# --- Projection en 2D (PCA si >2 variables) ---
def project(X):
    if X.shape[1] == 1: 
        return pd.DataFrame({'Axe 1': X.iloc[:,0].values, 'Axe 2': np.zeros(len(X))}), '1 variable'
    if X.shape[1] == 2: 
        return pd.DataFrame({'Axe 1': X.iloc[:,0].values, 'Axe 2': X.iloc[:,1].values}), 'Variables originales'
    p = PCA(n_components=2, random_state=42)
    C = p.fit_transform(X)
    return pd.DataFrame({'Axe 1': C[:,0], 'Axe 2': C[:,1]}), f'PCA 2D - variance expliquée {p.explained_variance_ratio_.sum()*100:.2f}%'


# --- Représentants des clusters ---
def reps(X, m, alg, labels):
    if alg == 'K-Means' and hasattr(m, 'cluster_centers_'):
        return pd.DataFrame(m.cluster_centers_, columns=X.columns).reset_index(names='Cluster')
    if alg == 'K-Medoids' and hasattr(m, 'medoids_indices_'):
        r = X.iloc[m.medoids_indices_].copy()
        r.insert(0, 'Cluster', range(len(r)))
        return r.reset_index(drop=True)
    rows = []
    for lab in sorted(set(labels)):
        if lab != -1:
            row = {'Cluster': lab}
            row.update(X[np.asarray(labels) == lab].mean().to_dict())
            rows.append(row)
    return pd.DataFrame(rows)
