import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# 1. Création de données fictives pour l'exemple
data = {
    'Joueur': ['Mbappé', 'Haaland', 'Van Dijk', 'Casemiro', 'De Bruyne', 'Modric', 'Hakimi'],
    'Buts': [25, 30, 1, 2, 8, 5, 4],
    'Passes_D': [10, 5, 2, 3, 20, 15, 8],
    'Tacles': [5, 2, 40, 55, 10, 12, 35],
    'Interceptions': [3, 1, 35, 50, 8, 15, 30]
}
df = pd.read_csv('data_foot.csv')

# 2. Sélection des colonnes numériques pour le PCA
features = ['Buts', 'Passes_D', 'Tacles', 'Interceptions']
x = df[features]

# 3. Standardisation
scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

# 4. Application du PCA
pca = PCA(n_components=2)
principaux_composants = pca.fit_transform(x_scaled)

# 5. Création du DataFrame de résultat
df_pca = pd.DataFrame(data = principaux_composants, columns = ['Axe_Attaque_Defense', 'Axe_Technique'])
df_pca['Nom'] = df['Joueur']

# 6. Affichage graphique
fig = px.scatter(df_pca, x='Axe_Attaque_Defense', y='Axe_Technique', 
                 text='Nom', title="Positionnement des joueurs par style (PCA)")
fig.update_traces(textposition='top center')
fig.show()

# Affichage de l'importance des axes
print(f"Variance expliquée par les 2 axes : {pca.explained_variance_ratio_.sum()*100:.2f}%")