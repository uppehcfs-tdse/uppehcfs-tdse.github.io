#!/usr/bin/env python3
"""
@file    luna_ionisation.py
@brief   Python port of the PPT and ADK ionisation rates of Luna (Travers group, Luna.jl, src/Ionisation.jl and PhysData.jl):
         ionrate_fun_PPT (Bergé et al. 2007, eq. (B14); Ilkov et al. 1992) and ionrate_fun!_ADK, line by line, with the
         Luna defaults of the material-level functions: l and Z of quantum_numbers, ionisation potentials of
         ionisation_potential, Stark shift (polarisability_difference, He, Ne, Ar), sum over m (msum = true), occupancy 2,
         series truncated by Maths.converge_series (rtol = sum_tol = 1e-6).
         Rates in 1/s; fields in V/m (peak field of the cycle); cycle-averaged rates by default.
@author  Amadou DIALLO (PhD, CELIA)
@supervisors Fabrice CATOIRE and Dominique DESCAMPS
@date    2026
@copyright Copyright (c) 2026 Amadou DIALLO and Fabrice CATOIRE, CELIA (CEntre Lasers Intenses et Applications). All rights reserved.
"""
import math
import numpy as np
from scipy import special, integrate

# constants (CODATA, as in Luna.PhysData)
c = 299792458.0
electron = 1.602176634e-19
m_e = 9.1093837015e-31
hbar = 1.054571817e-34
eps_0 = 8.8541878128e-12
au_energy = 4.3597447222071e-18
au_time = 2.4188843265857e-17
au_Efield = 5.14220674763e11
au_polarisability = 1.64877727436e-41

def quantum_numbers(gas):                       # n, l, Z
    return {"He": (1, 0, 1), "Ne": (2, 1, 1), "Ar": (3, 1, 1), "Kr": (4, 1, 1), "Xe": (5, 1, 1)}[gas]

def ionisation_potential(gas):                  # J
    return {"He": 0.9036, "Ne": 0.7925, "Ar": 0.5792, "Kr": 0.5142, "Xe": 0.4458}[gas] * au_energy

def polarisability_difference(gas):             # SI; missing -> 0
    d = {"He": 1.3207 - 0.2811, "Ne": 2.376 - 1.2417, "Ar": 10.762 - 6.807}.get(gas)
    return 0.0 if d is None else d * au_polarisability

def phi(m, x):
    """phi_m(x) of the PPT rate (Luna: Dawson integral for m = 0, hypergeometric form otherwise, quadrature for large x)."""
    if m == 0:
        return special.dawsn(x)
    ma = abs(m)
    if x <= 12:
        return (math.exp(-x * x) * math.sqrt(math.pi) * x ** (2 * ma + 1) * math.gamma(ma + 1)
                * special.hyp1f1(0.5, 1.5 + ma, x * x) / (2 * math.gamma(1.5 + ma)))
    # e^{-x^2} int_0^x (x^2 - y^2)^|m| e^{y^2} dy, written without overflow
    return integrate.quad(lambda y: (x * x - y * y) ** ma * math.exp(y * y - x * x), 0.0, x, limit=200)[0]

def converge_series(f, x0, n0=0, rtol=1e-6, maxiter=10 ** 7):
    """Luna.Maths.converge_series: x_{n+1} = f(x_n, n) until 2|x1 - x0|/|x1 + x0| < rtol."""
    n, x1 = n0, x0
    while n < maxiter:
        x1 = f(x0, n)
        if 2 * abs(x1 - x0) / abs(x1 + x0) < rtol:
            break
        n += 1; x0 = x1
    return x1

def ppt_rate(gas, E, lam0=800e-9, sum_tol=1e-6, cycle_average=True, msum=True, occupancy=2, stark_shift=True):
    """Luna ionrate_fun_PPT(ionpot, λ0, Z, l; ...) evaluated at the peak field E (V/m), 1/s."""
    _, l, Z = quantum_numbers(gas); ionpot = ionisation_potential(gas)
    da = polarisability_difference(gas) if stark_shift else 0.0
    out = []
    for Ev in np.atleast_1d(E):
        Ip_au = (ionpot + da / 2 * Ev ** 2) / au_energy
        ns = Z / math.sqrt(2 * Ip_au); ls = ns - 1
        Cnl2 = 2 ** (2 * ns) / (ns * math.gamma(ns + ls + 1) * math.gamma(ns - ls))
        w0_au = au_time * 2 * math.pi * c / lam0
        E0_au = (2 * Ip_au) ** 1.5
        E_au = abs(Ev) / au_Efield
        g = w0_au * math.sqrt(2 * Ip_au) / E_au; g2 = g * g
        beta = 2 * g / math.sqrt(1 + g2)
        alpha = 2 * (math.asinh(g) - g / math.sqrt(1 + g2))
        v = (Ip_au + E_au ** 2 / (4 * w0_au ** 2)) / w0_au
        ret = 0.0
        for m in (range(-l, l + 1) if msum else (0,)):
            ma = abs(m)
            flm = (2 * l + 1) * math.factorial(l + ma) / (2 ** ma * math.factorial(ma) * math.factorial(l - ma))
            lret = 4 * math.sqrt(2) / math.pi * Cnl2
            lret *= (2 * E0_au / (E_au * math.sqrt(1 + g2))) ** (2 * ns - ma - 1.5)
            lret *= flm / math.factorial(ma)
            lret *= math.exp(-2 * v * (math.asinh(g) - g * math.sqrt(1 + g2) / (1 + 2 * g2)))
            lret *= Ip_au * g2 / (1 + g2)
            if not cycle_average:
                lret *= math.sqrt(math.pi * E0_au / (3 * E_au))
            n0 = math.ceil(v)
            s = converge_series(lambda x, n: x + math.exp(-alpha * (n - v)) * phi(m, math.sqrt(beta * (n - v))), 0.0, n0=n0, rtol=sum_tol)
            ret += occupancy * lret * s
        out.append(ret / au_time)
    return np.array(out)

def adk_rate(gas, E, cycle_average=True):
    """Luna ionrate_fun!_ADK(ionpot; cycle_average) at the peak field E (V/m), 1/s."""
    ionpot = ionisation_potential(gas)
    ns = math.sqrt(0.5 / (ionpot / au_energy))
    cn_sq = 2 ** (2 * ns) / (ns * math.gamma(ns + 1) * math.gamma(ns))
    w_p = ionpot / hbar
    w_t_prefac = electron / math.sqrt(2 * m_e * ionpot)
    F0 = (2 * ionpot / au_energy) ** 1.5 * au_Efield
    E = np.abs(np.atleast_1d(E))
    r = w_p * cn_sq * (4 * w_p / (w_t_prefac * E)) ** (2 * ns - 1) * np.exp(-4 / 3 * w_p / (w_t_prefac * E))
    if cycle_average:
        r = r * np.sqrt(3 / (math.pi * F0)) * np.sqrt(E)
    return r

def field_from_intensity(I_Wm2):
    """Peak field of the cycle (V/m) from the cycle-averaged intensity (W/m^2)."""
    return np.sqrt(2 * np.asarray(I_Wm2) / (eps_0 * c))
