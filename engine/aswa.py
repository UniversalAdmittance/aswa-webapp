# coding: utf-8
# ASWA - Adaptive Spectrally Weighted Algorithm
# Modulo di calcolo per ottimizzazione taglio accelerometrico

import numpy as np
import math
from scipy import signal

# ----------------------------------------------------------------------
# Setup 
# --- Compatibility patch: numba vs coverage API (some environments ship a newer `coverage` without `coverage.types.Tracer`)
# This patch is harmless if `coverage` is absent or already compatible.
try:
    import typing as _typing
    import coverage as _coverage
    import coverage.types as _coverage_types
    if not hasattr(_coverage_types, "Tracer") and hasattr(_coverage_types, "TracerCore"):
        _coverage_types.Tracer = _coverage_types.TracerCore
    for _name in ("TShouldTraceFn", "TShouldStartContextFn", "TFileDisposition", "TWarnFn", "TTraceFn"):
        if not hasattr(_coverage_types, _name):
            setattr(_coverage_types, _name, _typing.Any)
except Exception:
    pass

# Numba (Fallback sicuro se non installato)
# ----------------------------------------------------------------------
try:
    from numba import njit
    _HAS_NUMBA = True
except Exception:
    _HAS_NUMBA = False
    def njit(*args, **kwargs):
        def _wrap(f): return f
        return _wrap

# ----------------------------------------------------------------------
# Calculation (Kernel Veloce)
# Risolve l'iterazione: x(k+1) = Ad * x(k) + Bd * u(k)
# ----------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _core_response_spectrum(acc, start_idx, end_idx, Ad_list, Bd_list, w2_list):
    """
    Calcola il massimo spostamento spettrale iterando il sistema SDOF.
    Utilizza matrici pre-calcolate per massima efficienza.
    """
    n_periods = len(w2_list)
    psa = np.zeros(n_periods)
    
    # Loop sui periodi
    for i in range(n_periods):
        # Parametri SDOF (srotolati per velocita')
        a11 = Ad_list[i, 0, 0]
        a12 = Ad_list[i, 0, 1]
        a21 = Ad_list[i, 1, 0]
        a22 = Ad_list[i, 1, 1]
        
        b1 = Bd_list[i, 0]
        b2 = Bd_list[i, 1]
        
        w2 = w2_list[i]
        
        # Stato iniziale
        x0 = 0.0
        x1 = 0.0
        max_abs_disp = 0.0
        
        # Integrazione passo-passo (senza slicing array)
        for k in range(start_idx, end_idx):
            u = -acc[k] # Input accelerazione
            
            # Aggiornamento stato
            nx0 = a11 * x0 + a12 * x1 + b1 * u
            nx1 = a21 * x0 + a22 * x1 + b2 * u
            
            x0 = nx0
            x1 = nx1
            
            # Check picco assoluto
            val = x0 if x0 >= 0 else -x0
            if val > max_abs_disp:
                max_abs_disp = val
        
        # Pseudo-Accelerazione = SD * w^2
        psa[i] = max_abs_disp * w2
        
    return psa

# ----------------------------------------------------------------------
# Pre-calculation (Fisica Scipy Standard)
# ----------------------------------------------------------------------
def _precalc_sdof_matrices(dt, periods, damping):
    """
    Calcola le matrici di transizione (Ad, Bd) usando la discretizzazione
    ZOH (Zero-Order Hold) di Scipy.
    """
    n = len(periods)
    Ad_list = np.zeros((n, 2, 2))
    Bd_list = np.zeros((n, 2))
    w2_list = np.zeros(n)
    
    for i, T in enumerate(periods):
        w = 2 * np.pi / T
        w2_list[i] = w**2
        
        # Sistema continuo: u'' + 2zw u' + w^2 u = -ag
        sys_c = signal.StateSpace([[0, 1], [-w**2, -2*damping*w]], [[0], [-1]], [[1, 0]], [[0]])
        
        # Discretizzazione esatta
        sys_d = sys_c.to_discrete(dt, method='zoh')
        
        Ad_list[i] = sys_d.A
        Bd_list[i] = sys_d.B.flatten()
        
    return Ad_list, Bd_list, w2_list

# ----------------------------------------------------------------------
# Main Algorithm
# ----------------------------------------------------------------------
def adaptive_asymmetric_cut(acc, dt, periods, damping, tolerance=1.0):
    """
    Taglio adattivo asimmetrico.
    Minimizza la durata mantenendo l'errore spettrale pesato sotto soglia.
    """
    acc = np.asarray(acc, dtype=np.float64)
    N = len(acc)
    dur_orig = N * dt
    
    # 1. Pesi Log-Uniformi (Metrica di riferimento)
    log_T = np.log(periods)
    d_log = np.zeros_like(log_T)
    d_log[1:-1] = (log_T[2:] - log_T[:-2]) / 2
    d_log[0] = log_T[1] - log_T[0]
    d_log[-1] = log_T[-1] - log_T[-2]
    
    w_sum = d_log.sum()
    if w_sum > 0:
        weights = d_log / w_sum
    else:
        weights = np.ones_like(d_log) / len(d_log)

    # 2. Setup Fisica
    Ad_list, Bd_list, w2_list = _precalc_sdof_matrices(dt, periods, damping)
    
    # 3. Ground Truth (Full Record)
    psa_full = _core_response_spectrum(acc, 0, N, Ad_list, Bd_list, w2_list)
    
    # 4. Analisi Energia (Husid)
    E = np.cumsum(acc**2) * dt
    if E[-1] == 0: 
        # Segnale nullo o corrotto
        return acc, {'dur_orig': dur_orig, 'dur_cut': dur_orig, 'err': 0.0, 
                     'savings': 0.0, 't_min': 0.0, 't_max': dur_orig}
        
    Husid = E / E[-1]
    _memo = {}

    def get_err(i0, i1):
        if i0 >= i1 - 5: return 999.0
        
        # Check esplicito full record
        if i0 == 0 and i1 == N: return 0.0
        
        key = (i0, i1)
        if key in _memo: return _memo[key]
        
        # Calcolo PSA taglio
        psa_cut = _core_response_spectrum(acc, i0, i1, Ad_list, Bd_list, w2_list)
        
        # Errore relativo pesato
        denom = np.maximum(psa_full, 1e-6)
        rel_err = np.abs(psa_cut - psa_full) / denom * 100.0
        val = np.sum(rel_err * weights)
        
        _memo[key] = val
        return val

    # 5. Inizializzazione (Standard 5-75%)
    i0 = int(np.searchsorted(Husid, 0.05))
    i1 = int(np.searchsorted(Husid, 0.75))
    
    # Clamp indici per robustezza
    i0 = max(0, min(N - 1, i0))
    i1 = max(i0 + 1, min(N, i1))
    
    err = get_err(i0, i1)

    # 6. Fase A: Recovery (Espansione)
    step_coarse = max(1, int(0.01/dt)) 
    max_iter = 500
    it = 0
    
    while err > tolerance and it < max_iter:
        it += 1
        if i0 == 0 and i1 == N: break
        
        jump = (err / tolerance)**0.5 * 2
        delta = int(step_coarse * max(1, jump))
        delta = min(delta, 64 * step_coarse) 
        
        loss_L = float(Husid[i0]) if i0 < N else 1.0
        loss_R = float(1.0 - Husid[i1]) if i1 < N else 0.0
        
        if loss_R > loss_L: i1 = min(N, i1 + delta)
        elif loss_L > loss_R: i0 = max(0, i0 - delta)
        else:
            if it % 2 == 0: i1 = min(N, i1 + delta)
            else:           i0 = max(0, i0 - delta)
            
        err = get_err(i0, i1)

    # Fallback esplicito (se tolleranza non raggiunta)
    if err > tolerance:
        i0, i1 = 0, N
        err = get_err(0, N)

    # 7. Fase B: Squeeze (Compressione)
    if err <= tolerance:
        current_step = step_coarse * 2 
        min_step = 1                   
        
        while current_step >= min_step:
            moved = False
            # Tentativo Sinistra
            while i0 + current_step < i1:
                e_test = get_err(i0 + current_step, i1)
                if e_test <= tolerance:
                    i0 += current_step
                    err = e_test
                    moved = True
                else: break 
            
            # Tentativo Destra
            while i1 - current_step > i0:
                e_test = get_err(i0, i1 - current_step)
                if e_test <= tolerance:
                    i1 -= current_step
                    err = e_test
                    moved = True
                else: break

            if not moved: current_step //= 2

    # Output
    t_min = float(i0 * dt)
    t_max = float(i1 * dt)
    dur_cut = float(t_max - t_min)
    savings = (1.0 - dur_cut / dur_orig) * 100.0
    
    return acc[i0:i1], {
        'dur_orig': dur_orig,
        'dur_cut': dur_cut,
        'err': err,
        'savings': savings,
        't_min': t_min,
        't_max': t_max
    }
