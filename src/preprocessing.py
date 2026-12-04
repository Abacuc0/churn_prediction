import pandas as pd
from schemas import CustomerData


class DataPreprocessor:
    """Classe pour transformer les données brutes en format compatible avec le modèle"""
    
    @staticmethod
    def transform_customer_data(customer_data: CustomerData):
        """
        Transforme les données d'un client (Pydantic model) 
        en format compatible avec le modèle ML
        
        Args:
            customer_data (CustomerData): Données brutes du client
            
        Returns:
            pd.DataFrame: DataFrame avec une seule ligne, prêt pour la prédiction
        """
        # Convertir Pydantic model en dictionnaire
        data_dict = customer_data.dict()
        
        # Convertir les Enums à leurs valeurs string
        data_dict['gender'] = data_dict['gender'].value
        data_dict['internetService'] = data_dict['internetService'].value
        data_dict['contract'] = data_dict['contract'].value
        data_dict['paymentMethod'] = data_dict['paymentMethod'].value
        
        # Convertir les bool en int (0/1)
        bool_fields = [
            'seniorCitizen', 'partner', 'dependents', 'phoneService',
            'multipleLines', 'onlineSecurity', 'onlineBackup', 
            'deviceProtection', 'techSupport', 'streamingTV', 
            'streamingMovies', 'paperlessBilling'
        ]
        for field in bool_fields:
            data_dict[field] = int(data_dict[field])
        
        # Créer un DataFrame avec une seule ligne
        df = pd.DataFrame([data_dict])
        
        # Appliquer les transformations dans l'ordre du notebook data_processing
        df = DataPreprocessor._encode_binary_features(df)
        df = DataPreprocessor._encode_service_features(df)
        df = DataPreprocessor._create_tenure_group(df)
        df = DataPreprocessor._encode_categorical_dummies(df)
        df = DataPreprocessor._drop_unnecessary_columns(df)
        
        return df
    
    @staticmethod
    def _encode_binary_features(df):
        """Mappe les variables binaires déjà en 0/1"""
        # Les bool ont déjà été convertis en 0/1
        # On renomme les colonnes au format du notebook (camelCase -> snake_case ou directement)
        df = df.rename(columns={
            'gender': 'gender',
            'seniorCitizen': 'SeniorCitizen',
            'partner': 'Partner',
            'dependents': 'Dependents',
            'phoneService': 'PhoneService',
            'paperlessBilling': 'PaperlessBilling'
        }, errors='ignore')
        
        # Encoder gender: Male=1, Female=0
        df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})
        
        return df
    
    @staticmethod
    def _encode_service_features(df):
        """Encode les services internet et téléphone (True/False -> 1/0)"""
        df = df.rename(columns={
            'multipleLines': 'MultipleLines',
            'onlineSecurity': 'OnlineSecurity',
            'onlineBackup': 'OnlineBackup',
            'deviceProtection': 'DeviceProtection',
            'techSupport': 'TechSupport',
            'streamingTV': 'StreamingTV',
            'streamingMovies': 'StreamingMovies'
        }, errors='ignore')
        
        # Les valeurs sont déjà en 0/1, pas besoin de transformer
        return df
    
    @staticmethod
    def _create_tenure_group(df):
        """Crée les groupes de tenure comme dans data_processing.ipynb"""
        df = df.rename(columns={'tenure': 'tenure'}, errors='ignore')
        
        df['tenure_group'] = pd.cut(df['tenure'],
                                     bins=[0, 12, 24, 48, 72],
                                     labels=['0-1y', '1-2y', '2-4y', '4-6y'])
        df['tenure_group'] = df['tenure_group'].fillna('0-1y')
        
        # Mapper à des valeurs ordinales
        order = ['0-1y', '1-2y', '2-4y', '4-6y']
        df['tenure_group'] = df['tenure_group'].map({k: i for i, k in enumerate(order)})
        
        return df
    
    @staticmethod
    def _encode_categorical_dummies(df):
        """Crée les dummies pour les variables catégorielles"""
        df = df.rename(columns={
            'contract': 'Contract',
            'paymentMethod': 'PaymentMethod',
            'internetService': 'InternetService'
        }, errors='ignore')
        
        df = pd.get_dummies(df, columns=['Contract', 'PaymentMethod', 'InternetService'], drop_first=True)
        
        return df
    
    @staticmethod
    def _drop_unnecessary_columns(df):
        """Supprime les colonnes inutiles"""
        columns_to_drop = []
        if 'tenure' in df.columns:
            columns_to_drop.append('tenure')
        
        if columns_to_drop:
            df = df.drop(columns_to_drop, axis=1)
        
        return df
    
    @staticmethod
    def ensure_column_order(df, reference_columns):
        """
        Assure que les colonnes du DataFrame correspondent 
        à l'ordre attendu par le modèle
        
        Args:
            df (pd.DataFrame): DataFrame à réorganiser
            reference_columns (list): Liste des colonnes attendues
            
        Returns:
            pd.DataFrame: DataFrame avec colonnes réorganisées et complétées
        """
        # Ajouter les colonnes manquantes avec des zéros
        for col in reference_columns:
            if col not in df.columns:
                df[col] = 0
        
        # Sélectionner et réorganiser les colonnes
        df = df[reference_columns]
        return df
