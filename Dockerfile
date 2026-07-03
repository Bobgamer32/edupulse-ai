# 1. IMMAGINE DI BASE
# Partiamo da un'immagine Linux ufficiale super leggera che ha già Python 3.10 installato
FROM python:3.10-slim

# 2. VARIABILI DI AMBIENTE
# Impedisce a Python di scrivere i file .pyc su disco e forza l'output dei log in tempo reale
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# 3. DIRECTORY DI LAVORO
# Creiamo e ci spostiamo in una cartella interna al container chiamata /app
WORKDIR /app

# 4. INSTALLAZIONE DELLE DIPENDENZE DI SISTEMA
# Alcune librerie come FAISS o CatBoost scritte in C++ hanno bisogno di compilatori di sistema.
# Aggiorniamo Linux e installiamo 'g++' (il compilatore C++), poi puliamo la cache per risparmiare spazio.
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# 5. COPIA E INSTALLAZIONE DEI REQUISITI PYTHON
# Copiamo solo il file dei requisiti per sfruttare il caching dei layer di Docker
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 6. COPIA DEL RESTO DEL CODICE
# Copiamo tutto il contenuto della nostra cartella locale dentro la cartella /app del container
COPY . .

# 7. ESPOSIZIONE DELLA PORTA
# Diciamo a Docker che il container aprirà la porta 5000 verso l'esterno
EXPOSE 5000

# 8. COMANDO DI AVVIO
# Il comando che verrà eseguito automaticamente quando il container si accende
CMD ["python", "app.py"]