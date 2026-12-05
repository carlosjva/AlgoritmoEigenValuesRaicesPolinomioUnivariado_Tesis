# -*- coding: utf-8 -*-
import mpmath as mp

def _to_mpmath_scalar(z):
    """Return mp.mpf for real-like, mp.mpc for complex-like, preserving precision."""
    # Already mpmath types
    if isinstance(z, (mp.mpf, mp.mpc)):
        return z
    # Python complex
    if isinstance(z, complex):
        return mp.mpc(z.real, z.imag)
    # Objects with .real/.imag (e.g., numpy)
    real = getattr(z, "real", None)
    imag = getattr(z, "imag", None)
    if imag is not None and abs(imag) != 0:
        return mp.mpc(_to_mpmath_scalar(real), _to_mpmath_scalar(imag))
    # Fallback: real
    return mp.mpf(str(z))

def _to_mpmath_vector(arr, complex_ok=True):
    out = []
    for v in arr:
        mv = _to_mpmath_scalar(v)
        if complex_ok and not isinstance(mv, mp.mpc):
            # ensure complex container for uniform ops
            mv = mp.mpc(mv, mp.mpf('0'))
        out.append(mv)
    return out

def newton_condition(S, R, m, d=50):
    """
    Condición tipo Newton/Gershgorin en alta precisión y COMPLEX-SAFE.

    Parámetros
    ----------
    S : lista de centros (posibles raíces), reales o complejos
    R : lista de radios (no negativos), usualmente reales
    m : grado del polinomio (entero >= 1) [se conserva para compatibilidad]
    d : dígitos de precisión en mpmath

    Retorna
    -------
    Sk : lista de centros que satisfacen la condición (convergentes)
    Sn : lista de centros que NO la satisfacen (no convergentes)

    Criterio implementado
    ---------------------
    Para cada i:
        theta1_i = sum_{j != i} R[i] / |S[i] - S[j]|
    Acepta si: 0 <= theta1_i <= 1/3

    Nota
    ----
    El archivo original proporcionado estaba truncado. Este reemplazo mantiene
    el umbral 1/3 que se observaba en su código y hace el cálculo de manera
    robusta para entradas complejas.
    """
    if d is not None:
        mp.mp.dps = int(d)

    if len(S) != len(R):
        raise ValueError("S y R deben tener la misma longitud.")

    # Convertir entradas con alta precisión y permitir complejos
    S_mp = _to_mpmath_vector(S, complex_ok=True)
    R_mp = [mp.mpf(str(r)) for r in R]  # radios se asumen reales/no negativos

    n = len(S_mp)
    Sk, Sn = [], []

    # Verificación básica de radios
    for i, ri in enumerate(R_mp):
        if ri < 0:
            raise ValueError(f"R[{i}] es negativo: {ri}")

    # Cálculo del theta1 para cada centro
    for i in range(n):
        si = S_mp[i]
        ri = R_mp[i]
        theta1 = mp.mpf('0')
        for j in range(n):
            if j == i: 
                continue
            sj = S_mp[j]
            denom = mp.fabs(si - sj)  # |si - sj| maneja complejos
            if denom == 0:
                # Centros coincidentes: condición falla por degeneración
                theta1 = mp.inf
                break
            theta1 += ri / denom

        # Criterio 0 <= theta1 <= 1/3
        if (theta1 >= mp.mpf('0')) and (theta1 <= mp.mpf('1')/3):
            Sk.append(si)
        else:
            Sn.append(si)

    return Sk, Sn
