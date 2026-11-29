#!/usr/bin/env python3
"""
@file    user_ppt_adk.py
@brief   PPT and ADK rates of the author's class (methods PPT and ADK given as such), with the helper attributes and methods the
         class needs: Ea, wa, Eh (atomic units), Ui, n_star = 1/sqrt(2 Ui/Eh), l_star = n_star - 1,
         C_nl2 = 2^(2n*)/(n* Gamma(n*+l*+1) Gamma(n*-l*)), flm = (2l+1)(l+|m|)!/(2^|m| |m|! (l-|m|)!), m = 0,
         gamma = omega sqrt(2 Ui)/E, nu = (Ui/omega)(1 + 1/(2 gamma^2)), alpha = 2(asinh g - g/sqrt(1+g^2)),
         beta = 2 g/sqrt(1+g^2), g(gamma) = 3/(2 gamma) [(1 + 1/(2 gamma^2)) asinh gamma - sqrt(1+gamma^2)/(2 gamma)] (atomic units).
@author  Amadou DIALLO (PhD, CELIA)
@date    2026
@copyright Copyright (c) 2026 Amadou DIALLO and Fabrice CATOIRE, CELIA (CEntre Lasers Intenses et Applications). All rights reserved.
"""
import numpy as np
from numpy import pi
from scipy import special
from math import factorial

class Rates:
    def __init__(self, Ui_au, l, m=0, lam0=800e-9):
        self.Eh = 4.3597447222071e-18; self.Ea = 5.14220674763e11; self.wa = 1 / 2.4188843265857e-17
        self.Ui = Ui_au * self.Eh; self.l = l; self.m = m
        self.n_star = 1 / np.sqrt(2 * self.Ui / self.Eh); ls = self.n_star - 1
        self.C_nl2 = 2 ** (2 * self.n_star) / (self.n_star * special.gamma(self.n_star + ls + 1) * special.gamma(self.n_star - ls))
        self.flm = (2 * l + 1) * factorial(l + abs(m)) / (2 ** abs(m) * factorial(abs(m)) * factorial(l - abs(m)))
        self.w = 2 * pi * 299792458.0 / lam0 / self.wa                     # omega in a.u.
    def gammaAU(self, E): return self.w * np.sqrt(2 * self.Ui / self.Eh) / E
    def _nu(self, E): g = self.gammaAU(E); return (self.Ui / self.Eh) / self.w * (1 + 1 / (2 * g ** 2))
    def alpha(self, g): return 2 * (np.arcsinh(g) - g / np.sqrt(1 + g ** 2))
    def beta(self, g): return 2 * g / np.sqrt(1 + g ** 2)
    def _g(self, g): return 3 / (2 * g) * ((1 + 1 / (2 * g ** 2)) * np.arcsinh(g) - np.sqrt(1 + g ** 2) / (2 * g))

    # ---- methods as given ----------------------------------------------------------------------------------------------
    def ADK(self, E):  # E en V/m taux en s-1
        E = (E + 1) / self.Ea
        return self.wa * self.C_nl2 * self.flm * np.sqrt(6 / pi) * (self.Ui / self.Eh) * (2 * (2 * self.Ui / self.Eh) ** (3 / 2) / E) ** (2 * self.n_star - abs(self.m) - 3 / 2) * np.exp(-2 * (2 * self.Ui / self.Eh) ** (3 / 2) / (3 * E))

    def PPT(self, E):  # E en V/m, taux en s-1
        E = (E + 1) / self.Ea
        gamma = self.gammaAU(E); nu = self._nu(E); n0 = np.ceil(nu).astype(int)
        pre_exp = np.exp(-2 * (2 * self.Ui / self.Eh) ** (3 / 2) * self._g(gamma) / (3 * E))
        C = (2 * (2 * self.Ui / self.Eh) ** (3 / 2) / (E * np.sqrt(1 + gamma ** 2))) ** (2 * self.n_star - 1.5 - abs(self.m))
        front = (self.wa * pre_exp * (self.flm / special.gamma(abs(self.m) + 1)) * gamma ** 2 / (1 + gamma ** 2) * (self.Ui / self.Eh) * C * self.C_nl2 * 4 * np.sqrt(2) / pi)
        res = np.zeros_like(E); Nmax = 50000; tol = 1e-4
        for i in range(len(E)):
            n_vals = np.arange(n0[i], n0[i] + Nmax); dn = n_vals - nu[i]
            terms = np.exp(-self.alpha(gamma[i]) * dn) * special.dawsn(np.sqrt(self.beta(gamma[i]) * dn))
            res[i] = np.sum(terms[terms > tol])
        return front * res
