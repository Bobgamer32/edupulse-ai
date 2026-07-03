import os
import pandas as pd
from flask import Flask, request, jsonify
from catboost import CatBoostClassifier

# Importiamo la classe che hai appena scritto e testato nel file rag_service.py
from rag_service import AdaptiveRAGTutor
# NUOVO IMPORT: Usiamo Ollama invece di OpenAI
from langchain_community.chat_models import ChatOllama

# 1. INIZIALIZZAZIONE FLASK E DEI MODELLI
app = Flask(__name__)

MODEL_PATH = os.path.join("models", "catboost_student_model.cbm")

# Caricamento del modello CatBoost (Modulo 1)
if os.path.exists(MODEL_PATH):
    print("[INFO] Caricamento del modello CatBoost...")
    predictive_model = CatBoostClassifier()
    predictive_model.load_model(MODEL_PATH)
else:
    raise FileNotFoundError(f"Modello predittivo non trovato in {MODEL_PATH}!")

# Caricamento del Tutor RAG (Modulo 2)
print("[INFO] Inizializzazione del Tutor RAG e del Vector DB...")
tutor_rag = AdaptiveRAGTutor()
# Questo metodo caricherà il database FAISS dal disco (visto che lo hai già creato nel test precedente)
tutor_rag.build_or_load_vector_db()

# Inizializzazione dell'LLM (Cervello Generativo)
print("[INFO] Connessione a llama 3.1 in corso...")
# LangChain cercherà automaticamente la variabile d'ambiente OPENAI_API_KEY
llm = ChatOllama(
    model="llama3.1", 
    base_url="http://host.docker.internal:11434", 
    temperature=0.7
)

print("[SUCCESS] Tutti i sistemi AI sono carichi e pronti!")


# 2. ENDPOINT UNIFICATO: /chat
@app.route("/chat", methods=["POST"])
def adaptive_chat():
    try:
        # Riceviamo il payload completo
        payload = request.get_json()
        
        if not payload:
            return jsonify({"error": "Payload JSON vuoto."}), 400
            
        # Estraiamo le due componenti fondamentali del nostro progetto
        metrics = payload.get("metrics")   # Dati tabulari per CatBoost
        question = payload.get("question") # Stringa di testo per la RAG
        
        if not metrics or not question:
            return jsonify({"error": "Mancano i parametri 'metrics' o 'question' nel payload."}), 400

        # --- FASE 1: PREDIZIONE DEL RISCHIO (Modulo 1) ---
        # Trasformiamo il dizionario delle metriche in DataFrame e ordiniamo le colonne
        input_df = pd.DataFrame([metrics])
        required_features = ["facolta", "tipo_abbonamento", "ore_studio", "media_voti", "presenze"]
        input_df = input_df[required_features]
        
        # Calcoliamo la probabilità di abbandono
        probabilities = predictive_model.predict_proba(input_df)[0]
        dropout_probability = float(probabilities[1])
        risk_level = "ALTO" if dropout_probability > 0.65 else "BASSO"

        # --- FASE 2: GENERAZIONE PROMPT ADATTIVO (Modulo 2) ---
        # Passiamo la domanda e il livello di rischio calcolato in tempo reale da CatBoost
        final_prompt = tutor_rag.generate_adaptive_prompt(question, risk_level)
        
        # --- FASE 3: CHIAMATA REALE A LLAMA 3.1 ---
        # Invia il prompt costruito all'intelligenza artificiale e attende la risposta
        ai_message = llm.invoke(final_prompt)
        real_llm_response = ai_message.content

        # Risposta finale strutturata ad uso del Frontend
        response = {
            "status": "success",
            "analytics": {
                "dropout_probability": round(dropout_probability, 4),
                "risk_level": risk_level
            },
            "rag_metadata": {
                "generated_prompt": final_prompt # Ottimo per il debug o per vedere cosa viaggerà verso l'LLM
            },
            "tutor_response": real_llm_response
        }
        
        return jsonify(response), 200

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)