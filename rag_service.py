import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

class AdaptiveRAGTutor:
    def __init__(self):
        self.db_path = "models/faiss_index"
        # Inizializziamo un modello di embedding open-source e locale di HuggingFace
        # Questo modello trasforma le frasi in vettori di numeri (embeddings)
        print("[INFO] Caricamento del modello di Embedding locale (all-MiniLM-L6-v2)...")
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.vector_db = None

    def build_or_load_vector_db(self, file_path="data/dispensa_python.txt"):
        """Crea il Vector DB se non esiste, altrimenti lo carica dalla memoria."""
        if os.path.exists(self.db_path):
            print("[INFO] Caricamento del Vector DB esistente da disco...")
            self.vector_db = FAISS.load_local(self.db_path, self.embeddings, allow_dangerous_deserialization=True)
        else:
            print("[INFO] Creazione del nuovo Vector DB in corso...")
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"Impossibile trovare il file di testo in {file_path}")
            
            # 1. LOADING: Carichiamo il documento di testo
            loader = TextLoader(file_path, encoding="utf-8")
            documents = loader.load()
            
            # 2. CHUNKING: Dividiamo il testo in piccoli pezzi (frammenti)
            # chunk_size è la dimensione del pezzo, chunk_overlap evita di tagliare i concetti a metà
            text_splitter = CharacterTextSplitter(chunk_size=250, chunk_overlap=30, separator="\n\n")
            docs = text_splitter.split_documents(documents)
            
            # 3. EMBEDDING & STORAGE: Calcoliamo i vettori e li salviamo nel database FAISS
            self.vector_db = FAISS.from_documents(docs, self.embeddings)
            self.vector_db.save_local(self.db_path)
            print("[SUCCESS] Vector DB creato e salvato localmente!")

    def generate_adaptive_prompt(self, query, risk_level):
        """Esegue il Retrieval e costruisce il prompt in base al rischio dello studente."""
        if not self.vector_db:
            raise ValueError("Il Vector DB non è stato inizializzato. Esegui prima build_or_load_vector_db().")
        
        # 4. RETRIEVAL: Cerca nel Vector DB i 2 frammenti più simili alla domanda dell'utente
        docs = self.vector_db.similarity_search(query, k=2)
        contesto_estratto = "\n".join([doc.page_content for doc in docs])
        
        # 5. ADAPTIVE AUGMENTATION: Cambiamo il prompt di sistema in base al rischio (Modulo 1)
        if "ALTO" in risk_level:
            system_instruction = (
                "Sei un tutor empatico, super incoraggiante e paziente. Spiega i concetti in modo semplicissimo, "
                "usa metafore pratiche e non dare mai per scontata la conoscenza del codice. Rassicura lo studente."
            )
        else:
            system_instruction = (
                "Sei un assistente didattico tecnico e preciso. Rispondi in modo sintetico, professionale e formale."
            )
            
        # Costruzione del prompt finale (Prompt Arricchito)
        prompt_finale = f"""
Istruzioni di Sistema: {system_instruction}
Usa ESCLUSIVAMENTE il seguente contesto certificato per rispondere alla domanda dello studente. Se la risposta non è presente nel contesto, dì chiaramente che non lo sai, non inventare nulla.

Contesto Certificato:
{contesto_estratto}

Domanda dello studente: {query}
Risposta del Tutor:"""

        return prompt_finale

# Semplice blocco di test per verificare che tutto funzioni localmente
if __name__ == "__main__":
    tutor = AdaptiveRAGTutor()
    tutor.build_or_load_vector_db()
    
    domanda = "Come funziona il ciclo for?"
    
    print("\n--- TEST PROMPT PER STUDENTE REGOLARE (RISCHIO BASSO) ---")
    print(tutor.generate_adaptive_prompt(domanda, risk_level="BASSO RISCHIO"))
    
    print("\n--- TEST PROMPT PER STUDENTE IN DIFFICOLTÀ (RISCHIO ALTO) ---")
    print(tutor.generate_adaptive_prompt(domanda, risk_level="ALTO RISCHIO"))