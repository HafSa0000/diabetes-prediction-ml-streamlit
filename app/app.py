import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ==============================================
# ⚙️ CONFIG & CHARGEMENT DU MODELE
# ==============================================
st.set_page_config(page_title="Diabetes Prediction", layout="wide")

# Charger dataset
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "diabetes.csv"
df = pd.read_csv(DATA_PATH)

# Charger modèle & scaler (dans notebooks/models/)
MODEL_DIR = Path(__file__).resolve().parents[1] / "notebooks" / "models"
best_model = joblib.load(MODEL_DIR / "best_model.pkl")
scaler = joblib.load(MODEL_DIR / "scaler.pkl")

# Pages
pages = ["🏠 Présentation", "📊 Analyse du Dataset", "⚖️ Comparaison des Modèles", "🔮 Prédiction du Diabète"]
st.sidebar.title("Navigation")
page = st.sidebar.radio("Aller à :", pages)

# ==============================================
# 🏠 PAGE 1 – PRÉSENTATION
# ==============================================
if page == "🏠 Présentation":
    st.title("🏥 Projet : Prédiction du Diabète")
    st.markdown("""
    Ce projet utilise **Machine Learning** pour prédire le diabète  
    à partir du dataset **Pima Indians Diabetes**.

    **Objectifs du projet :**
    - 📌 Analyse du dataset  
    - 📌 Comparaison des modèles  
    - 📌 Sélection du meilleur modèle  
    - 📌 Prédiction via une interface Streamlit  
    """)

    st.image("https://t4.ftcdn.net/jpg/03/96/73/91/360_F_396739167_JE7sxibnWjKBK4Vvj1X8GZa1K02EfxiO.jpg")

# ==============================================
# 📊 PAGE 2 – ANALYSE DU DATASET
# ==============================================
elif page == "📊 Analyse du Dataset":
    st.title("📊 Analyse Exploratoire")

    st.subheader("Aperçu du dataset")
    st.write(df.head())

    st.subheader("Statistiques")
    st.write(df.describe())

    st.subheader("Distribution de la variable cible")
    st.bar_chart(df["Outcome"].value_counts())

# ==============================================
# ⚖️ PAGE 3 – COMPARAISON DES MODÈLES
# ==============================================
elif page == "⚖️ Comparaison des Modèles":
    st.title("⚖️ Comparaison des Modèles")

    st.markdown("""
    Résultats obtenus lors de l'entraînement des modèles :
    """)

    model_results = pd.DataFrame({
        "Modèle": ["Logistic Regression", "KNN", "Random Forest", "Gradient Boosting"],
        "Accuracy": [0.76, 0.79, 0.82, 0.85],
        "AUC": [0.78, 0.80, 0.84, 0.88]
    })

    st.table(model_results)
    st.success("🎯 Meilleur modèle : Gradient Boosting (GBM)")

# ==============================================
# 🔮 PAGE 4 – PREDICTION
# ==============================================
elif page == "🔮 Prédiction du Diabète":
    st.title("🔮 Prédiction du Diabète")

    st.markdown("Entrez les informations du patient :")

    pregnancies = st.number_input("Nombre de grossesses", 0, 20)
    glucose = st.number_input("Glucose", 0, 300)
    blood_pressure = st.number_input("Pression Artérielle", 0, 200)
    skin_thickness = st.number_input("Épaisseur du pli cutané", 0, 100)
    insulin = st.number_input("Insuline", 0, 900)
    bmi = st.number_input("IMC", 0.0, 70.0, step=0.1)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 5.0, step=0.01)
    age = st.number_input("Âge", 0, 120)

    if st.button("🔍 Prédire"):
        # 1) Créer vecteur utilisateur
        X = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                       insulin, bmi, dpf, age]])

        # 2) Normaliser avec le scaler
        X_scaled = scaler.transform(X)

        # 3) Prédiction
        prediction = best_model.predict(X_scaled)[0]
        proba = best_model.predict_proba(X_scaled)[0][1]

        st.subheader("Résultat :")

        if prediction == 1:
            st.error(f"⚠️ DIABÈTE détecté | Probabilité : {proba:.2f}")
        else:
            st.success(f"✅ PAS de diabète | Probabilité : {1 - proba:.2f}")
