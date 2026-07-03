# 🎓 EduPulse AI: Adaptive RAG & Predictive AI System (100% Local)

EduPulse AI è un microservizio Full-Stack avanzato progettato per l'ottimizzazione del successo accademico. L'architettura unisce in modo sinergico il **Machine Learning Classico (Predictive AI)** e la **Generative AI (RAG)**, garantendo privacy totale sui dati (elaborazione 100% in locale senza costi API).

Il sistema analizza le metriche dello studente per calcolare il rischio di abbandono tramite CatBoost e, contemporaneamente, pilota la generazione di risposte didattiche personalizzate tramite un LLM locale (Llama 3.1), adattando il tono e il focus in base al livello di rischio rilevato.

---

## 🏗️ Architettura del Sistema (Full-Local Stack)

Il sistema adotta un'architettura disaccoppiata Client-Server:

1. **Frontend (Streamlit):** Dashboard interattiva in esecuzione sul sistema host. Permette di simulare il profilo dello studente (voti, presenze, ecc.) e inviare query.
2. **Predizione (CatBoost Classifier):** Modello ML tabulare eseguito nel container Docker che stima la probabilità di abbandono in tempo reale.
3. **Retrieval-Augmented Generation (FAISS):** Motore di ricerca vettoriale locale. Le query sono convertite in embedding tramite `all-MiniLM-L6-v2` e confrontate con una knowledge base per estrarre il contesto didattico certificato.
4. **LLM Locale (Ollama / Llama 3.1):** L'Intelligenza Artificiale Generativa è ospitata nativamente sul sistema host. Garantisce elaborazione privata, zero latenza di rete esterna e nessun costo per token.
5. **Orchestrazione (Flask & Docker):** Un server API Python chiuso in un container Docker orchestra il flusso tra il modello predittivo, il database vettoriale e il motore LLM esterno al container.

---

## 🛠️ Stack Tecnologico

* **Core:** Python 3.10
* **Predictive ML:** CatBoost, Pandas, NumPy
* **Generative AI:** Ollama (Llama 3.1)
* **RAG Framework:** LangChain, FAISS (CPU), HuggingFace (`all-MiniLM-L6-v2`)
* **Backend API:** Flask 3.0.3 (Containerizzato via Docker)
* **Frontend UI:** Streamlit, Requests
* **DevOps / MLOps:** Docker, Docker Networking (`host-gateway`)

---

## 📂 Struttura del Progetto

```text
edupulse-ai/
│
├── data/
│   ├── students_data.csv          # Dataset storico (Training CatBoost)
│   └── dispensa_python.txt        # Knowledge Base (FAISS Vector DB)
├── models/
│   ├── catboost_student_model.cbm # Modello predittivo serializzato
│   └── faiss_index/               # Database vettoriale pre-calcolato
├── train_predictive.py            # Pipeline di addestramento
├── rag_service.py                 # Gestore LangChain, FAISS e Prompting Adattivo
├── app.py                         # Server Flask (Orchestratore Backend)
├── frontend.py                    # Interfaccia Utente Streamlit
├── requirements.txt               # Dipendenze Python
└── Dockerfile                     # Configurazione container di produzione