print("🔥 Le script predict_diabetes.py démarre correctement !")

import joblib
import numpy as np
from pathlib import Path

# ============================
# Charger le modèle
# ============================

# Ton modèle se trouve dans notebooks/models/best_model.pkl
MODEL_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "models" / "best_model.pkl"

print("📦 Chemin détecté du modèle :", MODEL_PATH)

try:
    best_model = joblib.load(MODEL_PATH)
    print("✅ Modèle chargé avec succès !")
except Exception as e:
    print("❌ ERREUR : Impossible de charger le modèle :", e)
    exit()


# ============================
# Fonction de prédiction
# ============================

FEATURE_ORDER = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

def predict_diabetes(values_dict):
    """
    values_dict = {"Glucose": 120, "BMI": 28.1, ...}
    """
    values = [values_dict[feat] for feat in FEATURE_ORDER]

    X = np.array(values).reshape(1, -1)

    prediction = best_model.predict(X)[0]
    proba = best_model.predict_proba(X)[0][1]

    return prediction, proba


# ============================
# Exemple d'exécution
# ============================

if __name__ == "__main__":

    print("\n🎯 Exemple de prédiction :\n")

    example_input = {
        "Pregnancies": 2,
        "Glucose": 120,
        "BloodPressure": 70,
        "SkinThickness": 20,
        "Insulin": 80,
        "BMI": 28.5,
        "DiabetesPedigreeFunction": 0.35,
        "Age": 30
    }

    print("🧪 Données utilisées :", example_input)

    pred, proba = predict_diabetes(example_input)

    print("\n📊 Résultat :")
    print("➡ Prediction (0 = non, 1 = oui) :", pred)
    print(f"➡ Probabilité d'être diabétique : {proba:.2f}")
