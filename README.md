# ASWA Web Application

**Adaptive Seismic Window Algorithm** - Ottimizzazione automatica del taglio di accelerogrammi sismici.

## Caratteristiche

- 🎯 **Riduzione durata 80-98%** mantenendo fedeltà spettrale
- 📊 **Errore pesato <1%** su range periodi configurabile
- 🔒 **Sistema voucher** per accesso controllato
- 📥 **Export completo**: accelerogrammi tagliati + metadati JSON
- 🚀 **Zero dipendenze esterne** (free tier ready)

## Stack Tecnologico

- **Frontend + Backend**: Streamlit
- **Calcolo**: NumPy, SciPy, Numba
- **Deploy**: Streamlit Community Cloud (free)
- **Database**: SQLite locale (futuro: PostgreSQL)

## Setup Locale

### 1. Ambiente virtuale

```bash
python3 -m venv venv
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate   # Windows

pip install -r requirements.txt

streamlit run app/streamlit_app.py

