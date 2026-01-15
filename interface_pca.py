import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# 1. Configuration de la page
st.set_page_config(page_title="Foot PCA Expert Pro", layout="wide", page_icon="⚽")

st.title("⚽ Foot PCA Expert : Analyse de Recrutement")
st.write("Identifiez les profils atypiques et analysez les corrélations de performance.")

# 2. Chargement des données
@st.cache_data
def load_data():
    # Assurez-vous que votre fichier data_foot.csv contient la colonne 'Poste'
    return pd.read_csv('data_foot.csv')

try:
    df = load_data()

    # 3. Sidebar - Paramètres
    st.sidebar.header("Configuration de l'IA")
    features = ['Buts', 'Passes_D', 'Tacles', 'Interceptions', 'Distance_Km']
    selected_features = st.sidebar.multiselect("Statistiques à inclure", features, default=features)

    if len(selected_features) < 2:
        st.warning("⚠️ Sélectionnez au moins 2 statistiques pour lancer l'analyse PCA.")
    else:
        # --- CALCULS PCA ---
        x = df[selected_features]
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x)
        
        pca = PCA(n_components=2)
        components = pca.fit_transform(x_scaled)
        variance = pca.explained_variance_ratio_.sum() * 100

        # Création du DataFrame final
        df_pca = pd.DataFrame(data=components, columns=['Axe_1', 'Axe_2'])
        df_final = pd.concat([df_pca, df.reset_index(drop=True)], axis=1)

        # Calcul de la distance au centre pour l'unicité (Score d'atypisme)
        df_final['Distance_Centre'] = np.sqrt(df_final['Axe_1']**2 + df_final['Axe_2']**2)
        atypique = df_final.loc[df_final['Distance_Centre'].idxmax()]

        # --- 4. AFFICHAGE PRINCIPAL (Graphique PCA) ---
        col1, col2 = st.columns([2, 1])

        with col1:
            st.subheader("📍 Carte de Similarité des Profils")
            fig = px.scatter(
                df_final, x='Axe_1', y='Axe_2', text='Joueur', color='Poste',
                hover_data=selected_features,
                color_discrete_map={"Attaquant": "#EF476F", "Milieu": "#FFD166", "Defenseur": "#06D6A0"},
                height=600
            )
            fig.update_traces(textposition='top center', marker=dict(size=12, line=dict(width=1, color='White')))
            
            # Ajout du cercle blanc autour du joueur le plus atypique
            fig.add_shape(type="circle", 
                          x0=atypique['Axe_1']-0.15, y0=atypique['Axe_2']-0.15, 
                          x1=atypique['Axe_1']+0.15, y1=atypique['Axe_2']+0.15,
                          line_color="White", line_width=3)
            
            st.plotly_chart(fig, width='stretch')

        with col2:
            st.subheader("🕵️ Analyse Automatique")
            st.metric(label="Joueur le plus atypique", value=atypique['Joueur'])
            st.write(f"Ce joueur présente les statistiques les plus éloignées de la moyenne du groupe sélectionné.")
            st.info(f"**Score d'unicité :** {atypique['Distance_Centre']:.2f}")
            
            # Petit tableau des stats du joueur atypique
            st.write(f"**Stats de {atypique['Joueur']} :**")
            st.dataframe(df[df['Joueur'] == atypique['Joueur']][selected_features], hide_index=True)

        # --- 5. SECTION VISIBILITÉ AMÉLIORÉE (Heatmap & Bar Chart) ---
        st.divider()
        st.subheader("🔍 Analyse Approfondie des Données")
        
        col_map1, col_map2 = st.columns(2)

        with col_map1:
            st.write("**Matrice de Corrélation** (Lien entre les stats)")
            corr = df[selected_features].corr()
            fig_corr = px.imshow(corr, text_auto=".2f", color_continuous_scale='RdBu_r', aspect="auto")
            st.plotly_chart(fig_corr, width='stretch')

        with col_map2:
            st.write("**Classement de l'Atypisme** (Qui est le plus unique ?)")
            df_rank = df_final.sort_values(by='Distance_Centre', ascending=False)
            st.bar_chart(df_rank, x="Joueur", y="Distance_Centre", color="#EF476F")

        # --- 6. BOUTON DE TÉLÉCHARGEMENT DU RAPPORT ---
        st.divider()
        st.subheader("📄 Exportation")
        
        # Construction du texte du rapport
        rapport = f"""RAPPORT D'ANALYSE TECHNIQUE - PCA FOOT
-------------------------------------------
Joueur identifié comme Atypique : {atypique['Joueur']}
Poste : {atypique['Poste']}
Score d'unicité : {atypique['Distance_Centre']:.2f}

Critères analysés : {', '.join(selected_features)}
Variance totale expliquée : {variance:.2f}%

DÉTAILS DES STATS :
"""
        for f in selected_features:
            rapport += f"- {f} : {atypique[f]}\n"
        
        st.download_button(
            label="📥 Télécharger le rapport d'analyse (.txt)",
            data=rapport,
            file_name=f"Rapport_Scouting_{atypique['Joueur']}.txt",
            mime="text/plain"
        )

except FileNotFoundError:
    st.error("❌ Fichier 'data_foot.csv' introuvable. Vérifiez l'emplacement du fichier.")