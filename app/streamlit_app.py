import streamlit as st
import numpy as np
import sys
from pathlib import Path
import io
import json
import hashlib
from datetime import datetime
import matplotlib.pyplot as plt
from scipy import signal
import zipfile
import tempfile

# Setup paths
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine"))

from aswa import adaptive_asymmetric_cut

# Page config
st.set_page_config(
    page_title="ASWA - Adaptive Seismic Window Algorithm",
    page_icon="📊",
    layout="wide"
)

# App state
if 'results' not in st.session_state:
    st.session_state.results = None

# Sidebar
with st.sidebar:
    st.title("ASWA v1.0")
    st.markdown("### Taglio Ottimizzato Accelerogrammi")
    st.divider()
    
    mode = st.radio("Modalità", ["Demo Pubblica", "Accesso Cliente"])
    
    if mode == "Accesso Cliente":
        voucher = st.text_input("Codice Voucher", type="password")
        if voucher:
            # Simple voucher check (hardcoded for demo)
            if voucher == st.secrets.get("demo_voucher", "DEMO2026"):
                st.success("✓ Accesso autorizzato")
                st.session_state.authenticated = True
            else:
                st.error("✗ Voucher non valido")
                st.session_state.authenticated = False
    else:
        st.info("Modalità demo: max 1 file, funzionalità limitate")
        st.session_state.authenticated = False

# Main content
st.title("ASWA - Adaptive Seismic Window Algorithm")
st.markdown("""
**Ottimizzazione automatica del taglio di accelerogrammi sismici**  
Riduce la durata mantenendo l'errore spettrale pesato sotto soglia configurabile.
""")

# File upload
st.header("1. Carica Accelerogramma")

uploaded_file = st.file_uploader(
    "Formato supportato: ASC (ESM/DYNA format)",
    type=['asc', 'ASC'],
    help="File accelerometrico in formato ESM con header NDATA e SAMPLING_INTERVAL_S"
)

if uploaded_file:
    # Parameters
    st.header("2. Parametri ASWA")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        tolerance = st.slider("Tolleranza Errore (%)", 0.1, 2.0, 1.0, 0.1)
    
    with col2:
        damping = st.slider("Smorzamento ξ", 0.01, 0.10, 0.05, 0.01)
    
    with col3:
        n_periods = st.number_input("N° Periodi", 20, 200, 40, 10)
    
    # Process button
    if st.button("🚀 Esegui ASWA", type="primary"):
        with st.spinner("Elaborazione in corso..."):
            try:
                # Load file
                content = uploaded_file.read().decode('latin-1', errors='ignore')
                
                # Parse dt
                import re
                m_dt = re.search(r"SAMPLING_INTERVAL_S:\s*([0-9eE\.\+\-]+)", content)
                dt = float(m_dt.group(1)) if m_dt else 0.005
                if dt <= 0 or dt > 0.2:
                    dt = 0.005
                
                # Parse NDATA
                m_n = re.search(r"NDATA:\s*(\d+)", content)
                ndata = int(m_n.group(1)) if m_n else None
                
                # Extract acceleration
                nums = []
                for tok in content.split():
                    try:
                        nums.append(float(tok))
                    except ValueError:
                        continue
                
                nums = np.asarray(nums, dtype=np.float64)
                
                if ndata and 0 < ndata <= nums.size:
                    acc = nums[-ndata:]
                else:
                    acc = nums[-200000:] if nums.size > 200000 else nums
                
                if acc.size < 200:
                    st.error("File troppo corto o corrotto")
                    st.stop()
                
                # ASWA processing
                periods = np.logspace(np.log10(0.01), np.log10(1.1), n_periods)
                acc_cut, info = adaptive_asymmetric_cut(acc, dt, periods, damping, tolerance=tolerance)
                
                # Compute PSA for plotting
                def get_psa(acc_data, dt_val, T_arr, damp):
                    psa_out = np.zeros(len(T_arr))
                    t = np.arange(len(acc_data)) * dt_val
                    for i, T in enumerate(T_arr):
                        w = 2 * np.pi / T
                        sys_c = signal.StateSpace(
                            [[0, 1], [-(w**2), -2*damp*w]],
                            [[0], [-1]],
                            [[1, 0]],
                            [[0]]
                        )
                        _, y, _ = signal.lsim(sys_c, U=acc_data, T=t)
                        y = np.asarray(y)
                        y_disp = y[:, 0] if y.ndim == 2 else y
                        psa_out[i] = np.max(np.abs(y_disp)) * (w**2)
                    return psa_out
                
                psa_full = get_psa(acc, dt, periods, damping)
                psa_cut = get_psa(acc_cut, dt, periods, damping)
                
                # Store results
                st.session_state.results = {
                    'acc_full': acc,
                    'acc_cut': acc_cut,
                    'dt': dt,
                    'info': info,
                    'periods': periods,
                    'psa_full': psa_full,
                    'psa_cut': psa_cut,
                    'file_name': uploaded_file.name,
                    'tolerance': tolerance,
                    'damping': damping
                }
                
                st.success("✓ Elaborazione completata!")
                
            except Exception as e:
                st.error(f"Errore elaborazione: {str(e)}")
                st.stop()

# Results display
if st.session_state.results:
    st.header("3. Risultati")
    
    res = st.session_state.results
    info = res['info']
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Durata Originale", f"{info['dur_orig']:.2f} s")
    
    with col2:
        st.metric("Durata Tagliata", f"{info['dur_cut']:.2f} s")
    
    with col3:
        st.metric("Risparmio", f"{info['savings']:.1f} %", delta=f"-{info['dur_orig']-info['dur_cut']:.1f}s")
    
    with col4:
        st.metric("Errore Pesato", f"{info['err']:.2f} %", delta=f"Tol: {res['tolerance']:.1f}%")
    
    # Plots
    st.subheader("Spettri di Risposta")
    
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    ax1.semilogx(res['periods'], res['psa_full'], 'k-', lw=2, alpha=0.3, label='Record Completo')
    ax1.semilogx(res['periods'], res['psa_cut'], 'r-', lw=2, label=f'ASWA (Err: {info["err"]:.2f}%)')
    ax1.set_xlabel('Periodo (s)')
    ax1.set_ylabel('PSA (m/s²)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    st.pyplot(fig1)
    
    st.subheader("Finestre Temporali")
    
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    t_full = np.arange(len(res['acc_full'])) * res['dt']
    ax2.plot(t_full, res['acc_full'], 'k-', lw=0.5, alpha=0.3)
    ax2.axvspan(info['t_min'], info['t_max'], color='red', alpha=0.2, label='Finestra ASWA')
    ax2.set_xlabel('Tempo (s)')
    ax2.set_ylabel('Accelerazione (m/s²)')
    ax2.legend()
    ax2.grid(True, alpha=0.2)
    st.pyplot(fig2)
    
    # Download section
    st.header("4. Download")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Download cut accelerogram
        acc_cut_str = "\n".join([f"{v:.6e}" for v in res['acc_cut']])
        header = f"""# ASWA Output
# Original file: {res['file_name']}
# NDATA: {len(res['acc_cut'])}
# SAMPLING_INTERVAL_S: {res['dt']}
# Duration: {info['dur_cut']:.3f} s
# Time window: [{info['t_min']:.3f}, {info['t_max']:.3f}] s
# Savings: {info['savings']:.1f}%
# Weighted error: {info['err']:.2f}%
"""
        output_asc = header + acc_cut_str
        
        st.download_button(
            "📥 Scarica Accelerogramma Tagliato (.ASC)",
            output_asc,
            file_name=f"{Path(res['file_name']).stem}_ASWA.ASC",
            mime="text/plain"
        )
    
    with col2:
        # Download metadata JSON
        metadata = {
            'file_name': res['file_name'],
            'timestamp': datetime.now().isoformat(),
            'parameters': {
                'tolerance': res['tolerance'],
                'damping': res['damping'],
                'dt': res['dt']
            },
            'results': {
                'dur_original': info['dur_orig'],
                'dur_cut': info['dur_cut'],
                'savings_percent': info['savings'],
                'weighted_error_percent': info['err'],
                't_min': info['t_min'],
                't_max': info['t_max']
            }
        }
        
        st.download_button(
            "📥 Scarica Metadati (.JSON)",
            json.dumps(metadata, indent=2),
            file_name=f"{Path(res['file_name']).stem}_metadata.json",
            mime="application/json"
        )

# Footer
st.divider()
st.markdown("""
**Disclaimer**: Questo strumento fornisce supporto tecnico per l'elaborazione di accelerogrammi. 
L'utente è responsabile della validazione dei risultati e dell'uso appropriato nei contesti progettuali.
Non sostituisce il giudizio professionale del progettista.

**Metodologia**: [ASWA - Adaptive Spectrally Weighted Algorithm]  
**Versione**: 1.0.0 | **Licenza**: Proprietaria
""")
