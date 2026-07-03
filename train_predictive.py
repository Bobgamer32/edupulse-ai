import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from catboost import CatBoostClassifier, Pool

# 1. IMPOSTAZIONE DIRECTORY
OS_DATA_DIR = "data"
OS_MODELS_DIR = "models"
os.makedirs(OS_DATA_DIR, exist_ok=True)
os.makedirs(OS_MODELS_DIR, exist_ok=True)

def generate_synthetic_data(num_samples=2000):
    """Genera un dataset sintetico e realistico di analytics degli studenti."""
    np.random.seed(42)
    
    # Feature categoriche
    facolta = np.random.choice(["Informatica", "Economia", "Giurisprudenza", "Ingegneria"], size=num_samples)
    tipo_abbonamento = np.random.choice(["Free", "Premium", "Enterprise"], size=num_samples)
    
    # Feature numeriche
    ore_studio_settimanali = np.random.gamma(shape=3, scale=4, size=num_samples) # Media intorno alle 12 ore
    media_voti = np.random.uniform(18, 30, size=num_samples)
    percentuale_presenze = np.random.beta(a=5, b=2, size=num_samples) * 100 # Sbilanciato verso frequenze alte
    
    df = pd.DataFrame({
        "facolta": facolta,
        "tipo_abbonamento": tipo_abbonamento,
        "ore_studio": ore_studio_settimanali,
        "media_voti": media_voti,
        "presenze": percentuale_presenze
    })
    
    # Creazione della variabile Target (Rischio Abbandono: 1 = Sì, 0 = No)
    # Introduciamo una logica reale: chi ha voti bassi e poche presenze ha più probabilità di lasciare
    probabilita_base = (30 - df["media_voti"]) / 12 + (100 - df["presenze"]) / 100 - (df["ore_studio"] / 20)
    probabilita_target = 1 / (1 + np.exp(-probabilita_base)) # Funzione Sigmoide per mappare tra 0 e 1
    
    df["abbandono"] = (probabilita_target > 0.65).astype(int)
    return df

def main():
    # 2. GENERAZIONE E SALVATAGGIO DATI
    print("[INFO] Generazione del dataset degli studenti in corso...")
    data = generate_synthetic_data(num_samples=3000)
    data.to_csv(os.path.join(OS_DATA_DIR, "students_data.csv"), index=False)
    
    # 3. SEPARAZIONE FEATURES E TARGET
    X = data.drop(columns=["abbandono"])
    y = data["abbandono"]
    
    # Identifichiamo le colonne categoriche (fondamentale per CatBoost)
    categorical_features = ["facolta", "tipo_abbonamento"]
    
    # 4. SPLIT TRAIN/TEST (Stratificato per mantenere le proporzioni del target)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 5. CREAZIONE DEI POOL DI CATBOOST
    # Il Pool ottimizza la gestione della memoria e processa le feature categoriche nativamente
    train_pool = Pool(X_train, y_train, cat_features=categorical_features)
    test_pool = Pool(X_test, y_test, cat_features=categorical_features)
    
    # 6. INIZIALIZZAZIONE DEL MODELLO
    print("[INFO] Addestramento del modello CatBoost...")
    model = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        eval_metric="AUC",
        random_seed=42,
        verbose=100 # Stampa i log ogni 100 iterazioni
    )
    
    # 7. TRAIN CON EARLY STOPPING
    model.fit(
        train_pool,
        eval_set=test_pool,
        early_stopping_rounds=50, # Si ferma se l'AUC sul test non migliora per 50 epoche
        use_best_model=True
    )
    
    # 8. VALUTAZIONE
    print("\n[INFO] Valutazione delle performance sul Test Set:")
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    
    print(classification_report(y_test, predictions))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, probabilities):.4f}")
    
    # 9. SALVATAGGIO DEL MODELLO
    model_path = os.path.join(OS_MODELS_DIR, "catboost_student_model.cbm")
    model.save_model(model_path)
    print(f"[SUCCESS] Modello salvato correttamente in: {model_path}")

if __name__ == "__main__":
    main()