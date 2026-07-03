import streamlit as st
import requests

# URL del nostro backend Flask (dentro il container Docker)
BACKEND_URL = "http://127.0.0.1:5000/chat"

# Configurazione della pagina
st.set_page_config(page_title="EduPulse AI Dashboard", page_icon="🎓", layout="wide")

st.title("🎓 EduPulse AI - Tutor Adattivo")
st.markdown("Questa dashboard simula l'interfaccia studente. Il sistema analizzerà in background i tuoi parametri per adattare la risposta del Tutor RAG.")

# Dividiamo lo schermo in due colonne
col1, col2 = st.columns([1, 2])

# COLONNA 1: I parametri esatti richiesti dal TUO CatBoost
with col1:
    st.header("⚙️ Profilo Studente")
    st.info("Modifica questi parametri per testare le predizioni reali del tuo modello.")
    
    # Menu a tendina per le variabili di testo (Categoriche)
    facolta = st.selectbox("Facoltà", ["Informatica", "Ingegneria", "Economia", "Medicina", "Giurisprudenza"])
    tipo_abbonamento = st.selectbox("Tipo Abbonamento", ["Base", "Premium"])
    
    # Slider per le variabili numeriche
    ore_studio = st.slider("Ore di Studio", 0.0, 60.0, 25.5, 0.5)
    media_voti = st.slider("Media Voti (su 30)", 18.0, 30.0, 29.0, 0.5)
    presenze = st.slider("Tasso di Presenza (%)", 0.0, 100.0, 95.0, 1.0)

# COLONNA 2: L'interfaccia di Chat
with col2:
    st.header("💬 Chat con il Tutor")
    
    # Input dell'utente
    user_message = st.text_area("Cosa non ti è chiaro dalla dispensa?", placeholder="Es. Come funziona il ciclo for?")
    
    if st.button("Invia Domanda", type="primary"):
        if not user_message:
            st.warning("Inserisci una domanda prima di inviare.")
        else:
            with st.spinner("Il modello sta analizzando il tuo profilo..."):
                
                # PAYLOAD COSTRUITO ESATTAMENTE COME SU POSTMAN
                payload = {
                    "metrics": {
                        "facolta": facolta,
                        "tipo_abbonamento": tipo_abbonamento,
                        "ore_studio": ore_studio,
                        "media_voti": media_voti,
                        "presenze": presenze
                    },
                    "question": user_message
                }
                
                try:
                    # Chiamata HTTP al nostro container Docker
                    response = requests.post(BACKEND_URL, json=payload)
                    
                    if response.status_code != 200:
                        st.error(f"Il backend Flask ha rifiutato i dati (Errore {response.status_code}).")
                        st.warning(f"Messaggio esatto dal server: {response.text}")
                    else:
                        data = response.json()
                        if data is not FileExistsError:
                            st.warning("DEBUG - Ecco cosa manda indietro Flask:")
                            st.json(data)
                        # Estrazione dei dati dalla risposta
                        dropout_prob = data["analytics"]["dropout_probability"]
                        risk_level = data["analytics"]["risk_level"]
                        tutor_reply = data["tutor_response"]
                        
                        st.divider()
                        st.subheader("📊 Analisi Predittiva (Backend)")
                        
                        # Colori dinamici in base al rischio stimato da CatBoost
                        if risk_level == "ALTO RISCHIO":
                            st.error(f"**{risk_level}** - Probabilità di abbandono stimata: {dropout_prob*100:.1f}%")
                        else:
                            st.success(f"**{risk_level}** - Probabilità di abbandono stimata: {dropout_prob*100:.1f}%")
                        
                        # Mostriamo la risposta generativa
                        st.subheader("🤖 Risposta del Tutor")
                        st.write(tutor_reply)
                        
                except requests.exceptions.ConnectionError:
                    st.error("Errore di connessione: Assicurati che il container Docker con Flask sia in esecuzione sulla porta 5000!")