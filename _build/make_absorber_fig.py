#!/usr/bin/env python3
"""
@file    make_absorber_fig.py
@brief   FE-DVR, strong ionization with and without exterior complex scaling: ionization probability and norm, the position
carried away by the absorber (AbsorptionX), the Ehrenfest forms in time and frequency (length form raw and with the absorber
removed), and the harmonic spectra of the two runs; prints the agreement metrics.
Usage: python3 make_absorber_fig.py out.(png|webp) ecs.h5 noecs.h5
@author  Amadou DIALLO (PhD, CELIA)
@supervisors Fabrice CATOIRE and Dominique DESCAMPS
@date    2026
@copyright Copyright (c) 2026 Amadou DIALLO and Fabrice CATOIRE, CELIA (CEntre Lasers Intenses et Applications). All rights reserved.
"""
import sys
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out, f_ecs, f_noecs = sys.argv[1:4]
AU_FS = 0.02418884326585747
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 9.5, "font.family": "serif"})


def load(path):
    with h5py.File(path) as f:
        O, I = f["TDSE_outputs"], f["TDSE_inputs"]
        d = {k: np.real(O[k][:]) for k in ("Sourceterm", "Momentum", "Position", "Poptot", "Ionproba", "AbsorptionX")}
        d["t"] = I["tgrid"][:]; d["w0"] = float(I["omega"][()]); d["xecs"] = float(I["x_ecs"][()])
    d["Poptot"][0] = d["Poptot"][1]
    dt = d["t"][1] - d["t"][0]
    v = np.gradient(d["Position"], dt)
    d["dP"] = np.gradient(d["Momentum"], dt)
    d["d2x"] = np.gradient(v, dt)
    d["d2x_c"] = np.gradient(v - d["AbsorptionX"], dt)
    d["gap_v"] = v - d["Momentum"]
    d["dN"] = np.gradient(d["Poptot"], dt)
    d["dt"] = dt
    return d


def spec(d, y):
    n = len(y); w = np.hanning(n)
    Y = np.abs(np.fft.rfft(y * w)) * d["dt"]
    H = 2 * np.pi * np.fft.rfftfreq(n, d["dt"]) / d["w0"]
    return H, Y


E, N = load(f_ecs), load(f_noecs)
rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
s = slice(3, -3)
fig, axs = plt.subplots(3, 2, figsize=(15, 15))
tE, tN = E["t"] * AU_FS, N["t"] * AU_FS

a = axs[0, 0]
a.plot(tE, E["Ionproba"], color="#1f6fb2", lw=1.6, label="ionization, ECS (1 − Σ bound |⟨n|ψ⟩|²)")
a.plot(tN, N["Ionproba"], color="#b3541e", lw=1.2, ls="--", label="ionization, no ECS (walls)")
a.plot(tE, E["Poptot"], color="#2a9d5c", lw=1.6, label="norm ⟨ψ|ψ⟩, ECS")
a.plot(tN, N["Poptot"], color="#7a5cc4", lw=1.2, ls=":", label="norm ⟨ψ|ψ⟩, no ECS")
a.set(xlabel="t (fs)", ylabel="probability", title="(a) Ionization probability and norm", ylim=(-0.03, 1.05)); a.grid(alpha=.3); a.legend(loc="center left")

a = axs[0, 1]
a.plot(tE, E["gap_v"], color="#1f6fb2", lw=1.3, label=r"$d\langle x\rangle/dt-\langle p\rangle$")
a.plot(tE, E["AbsorptionX"], color="#e08a00", lw=1.0, ls="--", label=r"AbsorptionX $=\langle\{H_a,X\}\rangle$")
a.set(xlabel="t (fs)", ylabel="a.u.", title="(b) ECS: position carried away by the absorber"); a.grid(alpha=.3); a.legend(loc="lower left")

for k, (d, tt, ttl) in enumerate(((E, tE, "(c) ECS: the three forms in time"), (N, tN, "(d) No ECS: the three forms in time"))):
    a = axs[1, k]
    lim = 1.25 * np.abs(d["Sourceterm"]).max()
    if d is E:
        a.plot(tt[s], d["d2x"][s], color="#b3541e", lw=0.6, alpha=.3, label=r"$d^2\langle x\rangle/dt^2$ raw (clipped)")
    a.plot(tt[s], d["Sourceterm"][s], color="#1f6fb2", lw=1.5, label=r"source term $-\langle\nabla V+E\rangle$")
    a.plot(tt[s], d["dP"][s], color="#e08a00", lw=1.0, ls="--", label=r"$d\langle p\rangle/dt$")
    if d is E:
        pass
        a.plot(tt[s], d["d2x_c"][s], color="#2a9d5c", lw=1.0, ls=":", label=r"$\frac{d}{dt}(d\langle x\rangle/dt-\langle\{H_a,X\}\rangle)$")
    else:
        a.plot(tt[s], d["d2x"][s], color="#2a9d5c", lw=1.0, ls=":", label=r"$d^2\langle x\rangle/dt^2$")
    a.set(xlabel="t (fs)", ylabel="a.u.", title=ttl, ylim=(-lim, lim)); a.grid(alpha=.3); a.legend(loc="lower left")

a = axs[2, 0]
H, YS = spec(E, E["Sourceterm"]); m = H <= 40; top = YS[m].max()
for y, lab, col, ls, lw in ((E["Sourceterm"], r"$|S(\omega)|$", "#1f6fb2", "-", 1.5), (E["dP"], r"$|d\langle p\rangle/dt\,(\omega)|$", "#e08a00", "--", 1.0),
                            (E["d2x"], r"$|d^2\langle x\rangle/dt^2(\omega)|$ raw", "#b3541e", "-", 0.8),
                            (E["d2x_c"], "length form, absorber removed", "#2a9d5c", ":", 1.2)):
    a.semilogy(H[m], spec(E, y)[1][m] / top, color=col, ls=ls, lw=lw, label=lab)
a.set(xlabel="Harmonic order", ylabel="normalized", title="(e) ECS: spectra of the three forms", xlim=(0, 40), ylim=(1e-4, 30)); a.grid(alpha=.3); a.legend(loc="lower left")

a = axs[2, 1]
for d, lab, col, ls in ((E, "ECS (x_ECS = 100 a.u., θ = 0.7)", "#1f6fb2", "-"), (N, "no ECS (reflections on the walls at ±250 a.u.)", "#b3541e", "--")):
    H, Y = spec(d, d["Sourceterm"]); m = H <= 40
    a.semilogy(H[m], Y[m] / top, color=col, ls=ls, lw=1.2, label=lab)
a.set(xlabel="Harmonic order", ylabel="normalized", title="(f) Harmonic spectrum |S(ω)|: ECS vs no ECS", xlim=(0, 40), ylim=(1e-4, 30)); a.grid(alpha=.3); a.legend(loc="lower left")

fig.tight_layout()
for lab, d in (("ECS", E), ("no ECS", N)):
    print(f"{lab}: norm end {d['Poptot'][-1]:.3f}, ionization end {d['Ionproba'][-1]:.3f} | S vs d<p>/dt {rel(d['dP'][s], d['Sourceterm'][s]):.2e} | "
          f"d2x raw vs S {rel(d['d2x'][s], d['Sourceterm'][s]):.2e} | corrected {rel(d['d2x_c'][s], d['Sourceterm'][s]):.2e} | "
          f"dx/dt vs p raw {rel(d['gap_v'][s] + d['Momentum'][s], d['Momentum'][s]):.2e} corrected {rel(d['gap_v'][s] - d['AbsorptionX'][s] + d['Momentum'][s], d['Momentum'][s]):.2e}")
if out.endswith(".webp"):
    import io; from PIL import Image
    buf = io.BytesIO(); fig.savefig(buf, dpi=95, facecolor="white"); Image.open(buf).convert("RGB").save(out, "WEBP", quality=88, method=6)
else:
    fig.savefig(out, dpi=95, facecolor="white")
print("written", out)
