from fastapi import FastAPI
import joblib
import os
from schemas import CustomerData, PredictionResponse
from preprocessing import DataPreprocessor

app = FastAPI(title="Customer Churn Prediction API")

# Charger le modèle avec gestion d'erreurs
try:
    model_path = os.path.join(os.path.dirname(__file__), '../models/best_model.pkl')
    model = joblib.load(model_path)
    print(f"✓ Modèle chargé avec succès depuis {model_path}")
except Exception as e:
    print(f"✗ Erreur lors du chargement du modèle : {e}")
    model = None

# Colonnes attendues par le modèle
EXPECTED_COLUMNS = None

def load_expected_columns():
    """
    Charge les colonnes attendues du modèle.
    """
    global EXPECTED_COLUMNS
    if model is not None and hasattr(model, 'n_features_in_'):
        # Si le modèle conserve les noms de features
        EXPECTED_COLUMNS = model.feature_names_in_ if hasattr(model, 'feature_names_in_') else None
    
    # Fallback : colonnes typiques après preprocessing
    if EXPECTED_COLUMNS is None:
        EXPECTED_COLUMNS = [
            'SeniorCitizen', 'gender', 'Partner', 'Dependents', 
            'PhoneService', 'MonthlyCharges', 'TotalCharges', 'tenure_group',
            'MultipleLines', 'OnlineSecurity', 'OnlineBackup', 
            'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
            'PaperlessBilling', 'Contract_One year', 'Contract_Two year',
            'PaymentMethod_Credit card (automatic)', 'PaymentMethod_Electronic check', 
            'PaymentMethod_Mailed check', 'InternetService_Fiber optic', 
            'InternetService_No internet service'
        ]

load_expected_columns()

@app.get("/")
def home():
    return {
        "message": "API de prédiction de churn pour les clients de télécommunications",
        "endpoint": "/predict",
        "method": "POST"
    }

@app.post("/predict", response_model=PredictionResponse)
def predict_churn(data: CustomerData):
    """
    Prédit si un client est susceptible de quitter (churn) ou non.
    
    Args:
        data (CustomerData): Données du client
        
    Returns:
        PredictionResponse: Résultat de la prédiction ('Churn' ou 'No Churn')
    """
    if model is None:
        return PredictionResponse(result="Erreur : Le modèle n'est pas chargé")
    
    try:
        # Transformer les données
        print(f"Données brutes reçues : {data.model_dump()}")
        df_transformed = DataPreprocessor.transform_customer_data(data)
        print(f"Après transformation : {df_transformed.columns.tolist()}")
        
        # S'assurer que les colonnes correspondent à celles du modèle
        # if EXPECTED_COLUMNS:
        df_transformed = DataPreprocessor.ensure_column_order(df_transformed, EXPECTED_COLUMNS)
        
        print(f"Colonnes finales : {df_transformed.columns.tolist()}")
        print(f"Données prêtes pour prédiction :\n{df_transformed}")
        
        # Faire la prédiction
        prediction = model.predict(df_transformed)[0]
        probability = model.predict_proba(df_transformed)[0][1]  # Probabilité de churn (classe 1)
        
        # Convertir la prédiction (0 ou 1) en label lisible
        result = "Churn" if prediction == 1 else "No Churn"
        
        return PredictionResponse(result=result, probability=probability)
    
    except Exception as e:
        print(f"✗ Erreur lors de la prédiction : {str(e)}")
        import traceback
        traceback.print_exc()
        return PredictionResponse(result=f"Erreur : {str(e)}")