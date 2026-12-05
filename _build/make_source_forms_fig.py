#!/usr/bin/env python3
"""
@file    make_source_forms_fig.py
@brief   FE-DVR source term: the three definitions (quadrature of dV/dx, commutators, exact d<p>/dt of the grid Hamiltonian)
against d<p>/dt of the stored <p>, without and with exterior complex scaling; prints the agreement metrics.
Usage: python3 make_source_forms_fig.py out.(png|webp) DIR
         DIR holds {noecs,ecs}_{quad,comm,exact}.h5 (same input, the source written with each definition).
@author  Amadou DIALLO (PhD, CELIA)
@supervisors Fabrice CATOIRE and Dominique DESCAMPS
@date    2026
@copyright Copyright (c) 2026 Amadou DIALLO and Fabrice CATOIRE, CELIA (CEntre Lasers Intenses et Applications). All rights reserved.
"""
import sys, os
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out, d = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 10, "font.family": "serif"})
forms = [("quad", r"quadrature $-\sum_j|c_j|^2V'(x_j)-E\langle\psi|\psi\rangle$", "#b3541e"),
         ("comm", r"commutators $\langle i[V,P]\rangle+E\langle i[X,P]\rangle$", "#7a5cc4"),
         ("exact", r"exact $\mathrm{Re}\langle\psi|i(H^\dagger P-PH)|\psi\rangle$", "#1f6fb2")]
cases = [("noecs", "no ECS (Hermitian H)"), ("ecs", r"ECS $x_{ecs}=100$, $\theta=0.7$")]
fig, axs = plt.subplots(2, 2, figsize=(15, 11))
rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
for r, (c, title) in enumerate(cases):
    a1, a2 = axs[r]
    for k, (fm, lab, col) in enumerate(forms):
        with h5py.File(os.path.join(d, f"{c}_{fm}.h5")) as f:
            t = f["TDSE_inputs/tgrid"][:]; S = np.real(f["TDSE_outputs/Sourceterm"][:]); P = np.real(f["TDSE_outputs/Momentum"][:])
        dt = t[1] - t[0]; dP = np.gradient(P, dt); s = slice(3, -3)
        if k == 0:
            a1.plot(t[s], dP[s], "k", lw=2.4, alpha=.35, label=r"$d\langle p\rangle/dt$ (stored $\langle p\rangle$)")
        a1.plot(t[s], S[s], color=col, lw=1.0, ls=("-" if fm == "exact" else "--"), label=lab)
        w = max(1, len(t) // 400)                                    # residual, smoothed over ~1/400 of the window
        res = np.convolve(np.abs(S - dP)[s], np.ones(w) / w, mode="same")
        a2.semilogy(t[s], res, color=col, lw=1.1, label=f"{fm}: rel. L2 {rel(dP[s], S[s]):.1e}")
        print(f"{c} {fm}: S vs d<p>/dt {rel(dP[s], S[s]):.2e}")
    tm = 0.5 * (t[0] + t[-1])
    a1.set(xlim=(tm - 60, tm + 60), xlabel="Time (a.u.)", ylabel="a.u.", title=f"{title} · centre of the pulse")
    a1.grid(alpha=.3); a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=9.5)
    a2.set(xlabel="Time (a.u.)", ylabel=r"$|S-d\langle p\rangle/dt|$", title=f"{title} · residual"); a2.grid(alpha=.3); a2.legend(loc="lower right")
fig.tight_layout()
if out.endswith(".webp"):
    import io; from PIL import Image
    buf = io.BytesIO(); fig.savefig(buf, dpi=100, facecolor="white"); Image.open(buf).convert("RGB").save(out, "WEBP", quality=88, method=6)
else:
    fig.savefig(out, dpi=100, facecolor="white")
print("written", out)
