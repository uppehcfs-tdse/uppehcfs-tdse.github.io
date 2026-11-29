#!/usr/bin/env python3
"""
@file    make_background.py
@brief   Landing image of the website, drawn in the style of the manuscript figures, with a transparent background so
         that the warm backdrop of the page (same as the author's website) shows through:
         - a helium-filled hollow-core capillary of 3 m in 3D (glossy glass, core coloured along z, helium atoms, input and output
           beams with their wave packets), with the input and output spectra of the run and the self-compressed field ionizing helium
           (N = 3, as Fig. 2.1 "soliton maps", RdBu_r), helium atoms;
         - spectrum S(z, lambda) of the soliton run (sech pulse, no third harmonic, EH11, nr 8, ntheta 2, nt 2048) (RdBu_r, 30 dB) with
           the resonant dispersive wave;
         - capillary modes EH, EH^{pi/2}, TE, TM, HE, HE^{pi/2}, one line per Bessel order, each ending with its OAM mode
           (OAM01, OAM11, OAM21), field and orientation arrows as "EH_modes", "TETM_modes", "HE_modes";
         - an OAM beam (helical wavefront, as "lg_vortex_beams");
         - the coupling of "MPI_TDSE": one TDSE per point of the fiber section, dipole response and its spectrum.
         No equations in the labels; the two approaches (ad hoc, ab initio) are highlighted.
@author  Amadou DIALLO (PhD, CELIA)
@supervisors Fabrice CATOIRE and Dominique DESCAMPS
@date    2026
@copyright Copyright (c) 2026 Amadou DIALLO and Fabrice CATOIRE, CELIA (CEntre Lasers Intenses et Applications). All rights reserved.

Usage: python3 make_background.py <data_*.h5 of runUPPE or ImperiumX> <NewTDSE tdse_*.h5> [out.webp] [tiles dir]
       used for the site: the five-mode helium run of the benchmarks (EH11..EH15, nr 15, ntheta 2, nt 2048) and the TDSE
       reference configuration of the manuscript (argon, soft-core, Gaussian pulse at 800 nm, E0 = 0.025 a.u., Numerov, eps_abs 1e-3)
       tiles: mode tiles of make_mode_tiles.py (default tiles/).
"""
import sys, json
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse, Circle, FancyArrowPatch
from scipy.special import jv, jn_zeros
from PIL import Image

imx, tdse = sys.argv[1], sys.argv[2]
Z_FISSION = 1.82                                                        # soliton fission of the 5-mode run (m)
out = sys.argv[3] if len(sys.argv) > 3 else "../assets/img/hero.webp"
W, H, DPI = 2560, 1440, 100
TEXT, MUTED, OLIVE, GOLD = "#1b1b1b", "#555555", "#2563eb", "#0ea5e9"     # palette of the website (monochrome + blue)
GOLD_UI, OLIVE_UI = "#0ea5e9", "#4f46e5"                                  # ad hoc: sky, ab initio: indigo (accents of the website)
MODE_COLORS = ["#0000FF", "#008000", "#FF0000"]                           # manuscript colors of the modes
plt.rcParams["font.family"] = ["Noto Sans", "DejaVu Sans"]                 # fonts of the author's website (Noto Sans, Ubuntu)
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["axes.unicode_minus"] = False

def cmap(stops, name):
    return LinearSegmentedColormap.from_list(name, list(stops))
RDBU = cmap([(0, "#053061"), (.1, "#2166ac"), (.2, "#4393c3"), (.3, "#92c5de"), (.4, "#d1e5f0"), (.5, "#f7f7f7"),
             (.6, "#fddbc7"), (.7, "#f4a582"), (.8, "#d6604d"), (.9, "#b2182b"), (1, "#67001f")], "RdBu_r")
BWR = cmap([(0, "#0000c8"), (.5, "#ffffff"), (1, "#d00000")], "bwr_fig")

# ---------------------------------------------------------------- data and models
with h5py.File(imx) as f:
    U = np.asarray(f["UPPE_outputs/Uzmt"]); dt = float(f["UPPE_inputs/dt"][()]); lam0 = float(f["UPPE_inputs/lambda0"][()])
    ZGRID = np.asarray(f["UPPE_outputs/z"])                               # recorded positions (m)
    gi = f["UPPE_inputs"]; NEH = int(gi["nmode"][()]) // 2                # EH modes (two orientations each)
    GRID = tuple(int(gi[k][()]) for k in ("nr", "ntheta", "nt")); GAS = gi["gas"][()].decode(); PRESS = float(gi["pressure"][()])
c0 = 299792458.0
S = (np.abs(np.fft.fftshift(np.fft.fft(U, axis=-1), axes=-1)) ** 2).sum(axis=1)
om = 2 * np.pi * (c0 / lam0 + np.fft.fftshift(np.fft.fftfreq(S.shape[1], dt)))      # omega = omega0 + domega
lam = np.linspace(100e-9, 1200e-9, 1000)                               # range of Fig. 2.21 of the manuscript
S_l = np.array([np.interp(2 * np.pi * c0 / lam, om, row, left=0, right=0) for row in S]) / lam ** 2   # per wavelength
S_dB = np.clip(10 * np.log10(S_l / S_l.max() + 1e-30), -30, 0)

def soliton_map(N=3, nt=1024, nz=600, zmax=2.0):                # NLSE, u0 = N sech(t)
    t = np.linspace(-8, 8, nt, endpoint=False); w = 2 * np.pi * np.fft.fftfreq(nt, t[1] - t[0])
    dz = zmax * np.pi / 2 / nz / 8; u = N / np.cosh(t).astype(complex); rows = []
    lin = np.exp(-0.5j * w ** 2 * dz / 2)
    for k in range(nz * 8):
        u = np.fft.ifft(lin * np.fft.fft(u)); u *= np.exp(1j * np.abs(u) ** 2 * dz); u = np.fft.ifft(lin * np.fft.fft(u))
        if k % 8 == 0: rows.append(np.abs(u) ** 2)
    m = np.array(rows); return m[:, nt // 4: 3 * nt // 4] / m.max()

with h5py.File(tdse) as f:
    t = np.asarray(f["TDSE_inputs/tgrid"]); src = np.asarray(f["TDSE_outputs/Sourceterm"]); w0 = float(f["TDSE_inputs/omega"][()])
    TDSE_GAS = f["TDSE_inputs/gas"][()].decode(); TDSE_I = 3.50945e16 * float(f["TDSE_inputs/F0"][()]) ** 2   # W/cm^2
if np.ptp(np.diff(t)) > 1e-9 * np.min(np.diff(t)):                    # adaptive time steps: uniform resampling
    tu = np.arange(t[0], t[-1], np.min(np.diff(t))); src = np.interp(tu, t, src); t = tu
spec = np.abs(np.fft.rfft(src * np.hanning(len(src)))) ** 2
oh = 2 * np.pi * np.fft.rfftfreq(len(src), t[1] - t[0]) / w0
keep = (oh > 0.3) & (oh < 25); hh, hs = oh[keep], np.log10(spec[keep] / spec[keep].max() + 1e-14)
GAS_NAME = {"He": "helium", "Ne": "neon", "Ar": "argon", "Kr": "krypton", "Xe": "xenon", "H": "hydrogen"}.get(TDSE_GAS, TDSE_GAS)
_e = int(np.floor(np.log10(TDSE_I))); I_LABEL = f"{TDSE_I / 10 ** _e:.1f}×10" + str(_e).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")) + " W/cm²"


# ---------------------------------------------------------------- canvas helpers (transparent figure)
fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
fig.patch.set_alpha(0)
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
def pow10(v, _):                                                    # log ticks as 10⁻² (the website font has no math minus)
    return "10" + str(int(round(np.log10(v)))).translate(SUP) if v > 0 else ""
def ax_at(x, y, w, h, **kw):
    a = fig.add_axes([x, y, w, h], **kw); a.set_axis_off(); a.patch.set_alpha(0); return a
def label(x, y, s, size=15, color=MUTED, ha="center", **kw):
    fig.text(x, y, s, color=color, fontsize=size, ha=ha, va="center", **kw)
def soft_line(a, x, y, color, lw=2.0):
    a.plot(x, y, color=color, lw=lw * 3.2, alpha=.12, solid_capstyle="round"); a.plot(x, y, color=color, lw=lw, alpha=.95)
def feather(ny, nx, fy=.08, fx=.07):
    gy = np.clip(np.minimum(np.arange(ny), ny - 1 - np.arange(ny)) / (fy * ny), 0, 1)
    gx = np.clip(np.minimum(np.arange(nx), nx - 1 - np.arange(nx)) / (fx * nx), 0, 1)
    return np.outer(gy, gx)
r1 = np.linspace(-1, 1, 321); X, Y = np.meshgrid(r1, -r1); RR = np.hypot(X, Y); TH = np.arctan2(Y, X)
def disk(a, img, cm, vmin, vmax):
    a.imshow(np.where(RR <= 1, img, np.nan), cmap=cm, vmin=vmin, vmax=vmax, interpolation="bilinear", extent=[-1, 1, -1, 1])
    a.add_patch(Circle((0, 0), 1, fill=False, ec=MUTED, lw=1.2, alpha=.8)); a.set_xlim(-1.05, 1.05); a.set_ylim(-1.05, 1.05)
def mini(x, y, w, h, title):
    a = fig.add_axes([x, y, w, h]); a.patch.set_alpha(0)
    for s in ("top", "right"): a.spines[s].set_visible(False)
    for s in ("left", "bottom"): a.spines[s].set_color(MUTED); a.spines[s].set_alpha(.6)
    a.tick_params(colors=MUTED, labelsize=9, length=3); a.set_xlabel("wavelength (nm)", color=MUTED, fontsize=9, labelpad=1)
    label(x + w / 2, y + h + .014, title, 12.5, TEXT)
    return a

# ---------------------------------------------------------------- 1. spectrum S(z, lambda): drawn on the screen of section 3

# ---------------------------------------------------------------- 3. hollow-core capillary in 3D, its output projected on the spectrum
# glossy glass tube, core coloured along z (800 nm at the entrance on the right -> broadband with the UV dispersive wave at the exit
# on the left), helium atoms, input and output beams with their wave packets; the output beam hits a screen showing the spectrum
# S(z, lambda) of the run (spatially integrated, 30 dB, RdBu_r); insets: input and output spectra, self-compressed field ionizing a helium atom
from matplotlib.transforms import Affine2D
from matplotlib.patches import Polygon
from matplotlib.collections import LineCollection
def wl_rgb(nm):                                                       # colour of a wavelength (UV: violet, IR: dark red)
    nm = np.clip(nm, 360, 760); kx = [360, 440, 490, 510, 580, 645, 760]
    return np.stack([np.interp(nm, kx, [.45, 0, 0, 0, 1, 1, .6]), np.interp(nm, kx, [0, 0, 1, 1, 1, 0, 0]),
                     np.interp(nm, kx, [.8, 1, 1, 0, 0, 0, 0])], -1)
T = ax_at(0, 0, 1, .5); T.set_xlim(0, W); T.set_ylim(0, .5 * H)      # pixel coordinates of the lower half
px_ = lambda x, y: np.array([x * W, y * H])
# screen (parallelogram turned towards the beam) with the two maps of Fig. 2.21 (c, d) of the manuscript: temporal intensity
# I(z, t) (linear) and spectrum S(z, lambda) (30 dB), both spatially integrated (sum of the modes), L_fis dotted
BL, BR, TL = px_(.238, .062), px_(.49, .095), px_(.238, .27); TR = BR + TL - BL
scr = Affine2D(np.array([[BR[0] - BL[0], TL[0] - BL[0], BL[0]], [BR[1] - BL[1], TL[1] - BL[1], BL[1]], [0, 0, 1]])) + T.transData
P = lambda u, v: BL + u * (BR - BL) + v * (TL - BL)                  # screen coordinates (u, v) in [0, 1] -> pixels
T.add_patch(Polygon([BL + (10, -10), BR + (10, -10), TR + (10, -10), TL + (10, -10)], fc="black", alpha=.10, ec="none", zorder=1))
T.add_patch(Polygon([BL, BL - (14, 3), TL - (14, 3), TL], fc="#cbd5e1", ec="#334155", lw=1, zorder=1.2))
T.add_patch(Polygon([BL, BR, TR, TL], fc="#f8fafc", ec="none", zorder=1.25))
U1, U2 = .46, .52                                                     # temporal map on [0, U1], spectrum on [U2, 1]
tt_m = (np.arange(U.shape[-1]) - U.shape[-1] // 2) * dt * 1e15; tw_ = (tt_m >= -10) & (tt_m <= 10)
Itz = (np.abs(U) ** 2).sum(1)[:, tw_]; Itz = Itz / Itz.max()
tmap = RDBU(Itz); tmap[..., 3] = 1
T.imshow(tmap, extent=(0, U1, 0, 1), origin="lower", interpolation="bicubic", transform=scr, zorder=1.3, aspect="auto")
spec = RDBU((S_dB + 30) / 30); spec[..., 3] = 1
T.imshow(spec, extent=(U2, 1, 0, 1), origin="lower", interpolation="bicubic", transform=scr, zorder=1.3, aspect="auto")
for u0, u1 in ((0, U1), (U2, 1)):
    T.add_patch(Polygon([P(u0, 0), P(u1, 0), P(u1, 1), P(u0, 1)], fill=False, ec="#1e293b", lw=2, zorder=1.4))
rot_ = np.degrees(np.arctan2(*(BR - BL)[::-1]))
for tv in (-10, -5, 0, 5, 10):                                        # time ticks
    T.text(*(P((tv + 10) / 20 * U1, 0) - (0, 18)), f"{tv}", color=MUTED, fontsize=9.5, ha="center", va="top", rotation=rot_)
T.text(*(P(U1 / 2, 0) - (0, 40)), "time (fs)", color=MUTED, fontsize=10, ha="center", va="top", rotation=rot_)
for wl_ in (200, 600, 1000):                                          # wavelength ticks
    T.text(*(P(U2 + (wl_ - 100) / 1100 * (1 - U2), 0) - (0, 18)), f"{wl_}", color=MUTED, fontsize=9.5, ha="center", va="top", rotation=rot_)
T.text(*(P((U2 + 1) / 2, 0) - (0, 40)), "wavelength (nm)", color=MUTED, fontsize=10, ha="center", va="top", rotation=rot_)
fz = Z_FISSION / 3                                                    # soliton fission, green dotted line of the manuscript
for u0, u1, um in ((0, U1, .34), (U2, 1, U2 + .6 * (1 - U2))):
    q0, q1 = P(u0, fz), P(u1, fz); T.plot([q0[0], q1[0]], [q0[1], q1[1]], color="#7CFC00", ls=":", lw=2, zorder=1.45)
    qm = P(um, fz); T.text(qm[0], qm[1] + 5, r"$L_{fis}$", color="#1e1b4b", fontsize=12, ha="center", va="bottom", rotation=rot_, zorder=1.5)
for u_, txt in ((.02, "(c)"), (U2 + .02, "(d)")):
    q = P(u_, .9); T.text(*q, txt, color="white", fontsize=11, fontweight="bold", ha="left", va="center", rotation=rot_, zorder=1.5)
T.text(*(BL - (22, -10)), "z = 0", color=MUTED, fontsize=10, ha="right", va="bottom"); T.text(*(TL - (22, 10)), "z = 3 m", color=MUTED, fontsize=10, ha="right", va="top")
label(.364, .318, f"temporal and spectral evolution, spatially integrated · {NEH} EH modes · {GRID}", 12.5, MUTED)
# tube: entrance P0 (right), exit P1 (left)
P0, P1 = px_(.80, .265), px_(.565, .195)
dv = P1 - P0; L = np.hypot(*dv); th_ = np.degrees(np.arctan2(dv[1], dv[0])); RC, RG = 30, 39
up = -1                                                               # local +v points down on the page (tube drawn leftwards)
loc = Affine2D().rotate_deg(th_).translate(*P0) + T.transData
def to_xy(s_, v_):
    c_, s2 = np.cos(np.radians(th_)), np.sin(np.radians(th_)); return P0[0] + s_ * c_ - v_ * s2, P0[1] + s_ * s2 + v_ * c_
T.add_patch(Polygon([(0, -RG), (L, -RG), (L, RG), (0, RG)], closed=True, fc="#111827", ec="none", alpha=.82, transform=loc, zorder=2))
ns, nv = 700, 80; sg = np.linspace(0, 1, ns); vg = np.linspace(-1, 1, nv)
core_cols = LinearSegmentedColormap.from_list("core", ["#ff3b1f", "#ff8c1a", "#ffd23f", "#6ee07a", "#38bdf8", "#7c3aed"])
img = np.zeros((nv, ns, 4)); img[..., :3] = core_cols(sg)[None, :, :3]
cen = np.exp(-(vg[:, None] / .55) ** 2); img[..., :3] = np.clip(img[..., :3] * (.78 + .22 * cen[..., None]) + .22 * cen[..., None], 0, 1)
img[..., 3] = .93
T.imshow(img, extent=(0, L, -RC, RC), origin="lower", interpolation="bilinear", transform=loc, zorder=3, aspect="auto")
hl = np.zeros((40, 2, 4)); hl[..., :3] = 1; hl[..., 3] = (np.linspace(1, 0, 40) ** 2 * .45)[:, None]     # reflection on the upper side
T.imshow(hl, extent=(0, L, -RG * .92, -RC * .45), origin="lower", interpolation="bilinear", transform=loc, zorder=5, aspect="auto")
sh = np.zeros((40, 2, 4)); sh[..., 3] = (np.linspace(0, 1, 40) ** 1.5 * .35)[:, None]
T.imshow(sh, extent=(0, L, RC * .5, RG), origin="lower", interpolation="bilinear", transform=loc, zorder=5, aspect="auto")
for v_ in (-RG, RG):
    T.plot([0, L], [v_, v_], color="#0b0f19", lw=1.3, transform=loc, zorder=6)
for s_, fc_ in ((0, "#ff3b1f"), (L, "#7c3aed")):                       # end faces
    T.add_patch(Ellipse(to_xy(s_, 0), 14, 2 * RG, angle=th_, fc="#1f2937", ec="#0b0f19", lw=1.2, zorder=6.5))
    T.add_patch(Ellipse(to_xy(s_, 0), 10, 2 * RC, angle=th_, fc=fc_, ec="none", alpha=.85, zorder=6.6))
rng = np.random.default_rng(11); n = 170                               # helium atoms
sa, va = 12 + (L - 24) * rng.random(n), (rng.random(n) * 2 - 1) * RC * .85
xa, ya = to_xy(sa, va); T.scatter(xa, ya, s=4 + 12 * rng.random(n), color="#111827", alpha=.6, lw=0, zorder=4)
def cone(s0, s1, h0, h1, rgb, fade_out):
    m, k = 160, 60; S_ = np.linspace(0, 1, m); V_ = np.linspace(-1, 1, k)[:, None]
    hw = h0 + (h1 - h0) * S_; im = np.zeros((k, m, 4)); im[..., :3] = rgb
    prof = np.exp(-(V_ * max(h0, h1) / hw) ** 2 * 2.2); fade = (1 - S_) if fade_out else S_
    im[..., 3] = np.clip(prof * fade ** 1.2 * .75, 0, 1) * (np.abs(V_ * max(h0, h1)) <= hw)
    T.imshow(im, extent=(s0, s1, -max(h0, h1), max(h0, h1)), origin="lower", interpolation="bilinear", transform=loc, zorder=2.5, aspect="auto")
cone(-150, 0, 2.0 * RC, RC, np.array([1, .25, .15]), fade_out=False)                    # input beam, 800 nm
D = (P1[0] - BR[0] - 6) / -np.cos(np.radians(th_))                                     # output beam up to the screen
cone(L, L + D, RC, 2.6 * RC, np.array([.62, .45, 1]), fade_out=True)
sw = np.linspace(-140, -20, 700); T.plot(sw, .8 * RC / np.cosh((sw + 80) / 22) * np.cos(2 * np.pi * sw / 13), color="#dc2626", lw=1.4, transform=loc, zorder=7)
sw = np.linspace(L + 20, L + D - 20, 600); env = .95 * RC / np.cosh((sw - L - D / 2) / 10)
pts = np.stack([sw, env * np.cos(2 * np.pi * (sw - L) / 8.5)], -1); seg = np.stack([pts[:-1], pts[1:]], 1)
T.add_collection(LineCollection(seg, colors=core_cols(np.linspace(.15, 1, len(seg))), lw=1.5, transform=loc, zorder=7))
mid = to_xy(L / 2, RG + 14)
T.text(*mid, f"gas-filled HCF · helium · 3 m · {PRESS:g} bar · {NEH} EH modes", color=MUTED, fontsize=12, ha="center", va="top", rotation=th_ - 180)
# insets
def spec_inset(x, y, w, h, vals, title, mark, mark_lbl):
    a = mini(x, y, w, h, title); lm = lam * 1e9; m = (lm > 100) & (lm < 1000); cols = wl_rgb(lm[m]); v = vals[m]
    for k_ in range(len(v) - 1):
        a.fill_between(lm[m][k_:k_ + 2], 0, v[k_:k_ + 2], color=cols[k_], lw=0, alpha=.9)
    a.plot(lm[m], v, color=TEXT, lw=.8, alpha=.6); a.axvline(mark, color=MUTED, ls="--", lw=.9)
    a.text(mark, 1.06, mark_lbl, color=TEXT, fontsize=10.5, ha="center"); a.set_ylim(0, 1.15); a.set_yticks([]); a.set_xlim(100, 1000)
    a.set_xlabel("wavelength (nm)", color=MUTED, fontsize=9.5, labelpad=1); return a
s0 = S_l[0] / S_l[0].max(); sN = S_l[-1] / S_l[-1].max()
lam_dw = 150.0                                                          # resonant dispersive wave of the run (nm)
spec_inset(.80, .095, .16, .1, s0, "input spectrum (z = 0), spatially integrated", 800, "λ₀ = 800 nm")
ao = spec_inset(.035, .095, .155, .1, sN, "output spectrum (z = 3 m), spatially integrated", lam_dw, "")
ao.annotate("", xy=(lam_dw - 45, 1.0), xytext=(lam_dw + 45, 1.0), arrowprops=dict(arrowstyle="<->", color="#4338ca", lw=1.1))
ao.text(lam_dw + 55, 1.0, f"tunable VUV pulses (λ_DW = {lam_dw:.0f} nm)", color="#4338ca", fontsize=10.5, va="center")
ao.text(560, .62, "multi-octave supercontinuum", color=TEXT, fontsize=11, ha="center")
# resonant dispersive wave at the soliton fission (z = 1.82 m): spectrally filtered between 100 and 200 nm, spatially integrated
# temporal intensity of each EH1m mode and their sum, FWHM from the data (as Fig. 2.25 of the manuscript)
izc = int(np.argmin(np.abs(ZGRID - Z_FISSION))); zc = ZGRID[izc]; nt_ = U.shape[-1]; tt_ = (np.arange(nt_) - nt_ // 2) * dt
om_ = 2 * np.pi * (c0 / lam0 + np.fft.fftfreq(nt_, dt)); lam_ = 2 * np.pi * c0 / np.where(om_ > 0, om_, np.inf)
band = (lam_ > 100e-9) & (lam_ < 200e-9)
Idw = np.abs(np.fft.ifft(np.fft.fft(U[izc], axis=-1) * band, axis=-1)) ** 2          # (modes, t)
Isum = Idw.sum(0); nrm = Isum.max(); Isum = Isum / nrm; Imodes = Idw[::2] / nrm      # x-polarized EH1m (0 orientation)
above = np.where(Isum >= .5)[0]; l_, r_ = above[0], above[-1]
t_fs = tt_ * 1e15
tl = t_fs[l_ - 1] + (t_fs[l_] - t_fs[l_ - 1]) * (.5 - Isum[l_ - 1]) / (Isum[l_] - Isum[l_ - 1])
tr = t_fs[r_] + (t_fs[r_ + 1] - t_fs[r_]) * (.5 - Isum[r_]) / (Isum[r_ + 1] - Isum[r_]); fwhm = tr - tl
a = mini(.508, .24, .068, .058, ""); a.set_xlabel("time (fs)", color=MUTED, fontsize=9, labelpad=1)
win = (t_fs > -1.5) & (t_fs < 12.5)
for k_, col in enumerate(["green", "#FF2200", "#40BFBF", "#BF00BF", "#BFBF00"]):
    a.plot(t_fs[win], Imodes[k_][win], color=col, lw=1.1)
a.plot(t_fs[win], Isum[win], color="#4433FF", lw=1.5); a.set_xlim(-1.5, 12.5); a.set_ylim(0, 1.08); a.set_yticks([])
a.annotate("", xy=(tl, .5), xytext=(tr, .5), arrowprops=dict(arrowstyle="<->", color="#DD2200", lw=1.1))
a.text(tr + .6, .5, f"{fwhm:.1f} fs", color="#DD2200", fontsize=10.5, fontweight="bold", va="center")
fig.text(.505, .318, f"dispersive wave (100–200 nm) at the fission, z = {zc:.2f} m\nsum and EH₁₁ … EH₁₅, spatially integrated",
         color=TEXT, fontsize=10, ha="left", va="bottom")
# transmission of each mode and nonlinear phases per unit length (as Fig. 2.22 of the manuscript), fission dashed
with h5py.File(imx) as f:
    EMODE = np.asarray(f["UPPE_outputs/Emode"]); E_IN = float(f["UPPE_inputs/energy"][()])
    PK_, PI_ = np.asarray(f["UPPE_outputs/IntB_Kerr"]), np.abs(np.asarray(f["UPPE_outputs/IntB_Ion"]))
act = np.where(EMODE.max(axis=0) > 1e-6 * EMODE.max())[0]
a = mini(.285, .365, .085, .055, "transmission (%) per mode"); a.set_xlabel("z (m)", color=MUTED, fontsize=9, labelpad=1)
a.plot(ZGRID, 100 * EMODE.sum(1) / E_IN, color="black", lw=1.6)
for i, (m, col) in enumerate(zip(act, ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"])):
    a.plot(ZGRID, 100 * EMODE[:, m] / E_IN, color=col, lw=1.1)
a.axvline(Z_FISSION, color="green", ls="--", lw=.9); a.set_ylim(0, 105); a.set_xlim(0, 3)
from mpl_toolkits.axes_grid1.inset_locator import mark_inset           # zoom on the higher-order modes (as the manuscript inset)
zi_ = a.inset_axes([.05, .06, .62, .66]); zi_.patch.set_alpha(.85); zi_.patch.set_facecolor("white")
for i, (m, col) in enumerate(zip(act[1:], ["#ff7f0e", "#2ca02c", "#d62728", "#9467bd"])):
    zi_.plot(ZGRID, 100 * EMODE[:, m] / E_IN, color=col, lw=.9)
zi_.set_xlim(0, 3); zi_.set_ylim(0, 1.1 * 100 * EMODE[:, act[1:]].max() / E_IN); zi_.tick_params(labelsize=7, length=2, colors=MUTED, pad=1)
zi_.set_xticks([]); zi_.set_yticks([0, .3, .6])
for sp in zi_.spines.values(): sp.set_color(MUTED); sp.set_linewidth(.7)
mark_inset(a, zi_, loc1=2, loc2=1, fc="none", ec="0.55", lw=.6)
a = mini(.405, .365, .085, .055, "nonlinear phase (rad/mm)"); a.set_xlabel("z (m)", color=MUTED, fontsize=9, labelpad=1)
a.plot(ZGRID, PK_, color="blue", lw=1.3, label=r"Kerr ($\beta_K$)"); a.plot(ZGRID, PI_, color="red", lw=1.3, label=r"ionization ($|\beta_I|$)")
a.axvline(Z_FISSION, color="green", ls="--", lw=.9); a.set_xlim(0, 3); a.set_ylim(0, 1.05 * max(PK_.max(), PI_.max())); a.set_yticks([])
a.legend(frameon=False, fontsize=7.8, loc="upper left", bbox_to_anchor=(-.02, 1.04), labelcolor="linecolor", handlelength=.8, handletextpad=.4, labelspacing=.25)
# nonlinearity + dispersion (wave packets, as in the soliton picture)
a = ax_at(.585, .36, .19, .058); a.set_xlim(-2.2, 2.2); a.set_ylim(-1.2, 1.2)
tp = np.linspace(-1, 1, 600); envp = 1 / np.cosh(tp / .28)
a.plot(tp - 1.15, envp * np.cos(2 * np.pi * (9 * tp + 6 * tp ** 2)), color="#3730a3", lw=1.3)      # spectral broadening (chirp)
a.plot(tp + 1.15, envp * np.cos(2 * np.pi * (9 * tp - 6 * tp ** 2)), color="#16a34a", lw=1.3)      # anomalous dispersion
a.text(0, 0, "+", fontsize=20, ha="center", va="center", color=TEXT)
label(.585 + .19 * (1.15 / 4.4 * -1 + .5), .352, "nonlinearity (Kerr, ionization)", 11, TEXT)
label(.585 + .19 * (1.15 / 4.4 + .5), .352, "anomalous dispersion", 11, TEXT)

# ---------------------------------------------------------------- badges: ad hoc (left) and ab initio (right)
def badge(x, y, text, fc, sub):
    fig.text(x, y, text, color="#ffffff", fontsize=18, fontweight="bold", family="Ubuntu", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.55,rounding_size=0.9", fc=fc, ec="none", alpha=.95))
    label(x, y - .04, sub, 12.5, TEXT)
badge(.105, .93, "AD HOC  ·  ImperiumX & runUPPE", GOLD_UI, "Kerr · third harmonic · ionization")
badge(.895, .93, "AB INITIO  ·  UPPE_TDSE", OLIVE_UI, "one TDSE per transverse cell · MPI")

# ---------------------------------------------------------------- 4. capillary modes and their OAM combinations, ad hoc side
# Tiles drawn by make_mode_tiles.py in the style of the manuscript (EH_modes.png, OAM_modes.png), from FiberModes.Modes.
# One line per Bessel order: EH11 -> OAM01, EH12 -> OAM02, ... | EH21, EH21^{pi/2}, TE01, TM01 -> OAM11, ... |
# EH31, EH31^{pi/2}, HE31, HE31^{pi/2} -> OAM21, ...
TILES = sys.argv[4] if len(sys.argv) > 4 else "tiles"
tw = .048; th = tw * W / H * 720 / 600                             # tile 600 x 720 px
def tile(x, y, name):
    im = Image.open(f"{TILES}/{name}.png").convert("RGBA").resize((round(tw * W), round(th * H)), Image.LANCZOS)   # premultiplied: no halo
    a = ax_at(x, y, tw, th); a.imshow(np.asarray(im), interpolation="none")
def arrow(x, y):
    label(x, y + th * .4, "→", 20, OLIVE)
def dots(x, y):
    label(x, y + th * .4, r"$\cdots$", 22, "black", fontweight="bold", ha="left")
lines = [[("l0_0",), "l0_oam", ("l0_2",), "l0_oam2"], [("l1_0", "l1_1", "l1_2", "l1_3"), "l1_oam"],
         [("l2_0", "l2_1", "l2_2", "l2_3"), "l2_oam"]]
for r, line in enumerate(lines):
    y0 = .705 - r * (th + .008); x = .006
    for group, oam in zip(line[::2], line[1::2]):
        for n in group: tile(x, y0, n); x += tw
        arrow(x + .007, y0); x += .014; tile(x, y0, oam); x += tw + .006
    dots(x - .002, y0)
    if r == 1: x_oam = x - .006 - tw                             # OAM column (lines 2 and 3)
label(.006 + tw / 2, y0 - .03, r"$\vdots$", 22, "black", fontweight="bold")   # more Bessel orders below
label(x_oam + tw / 2, y0 - .03, r"$\vdots$", 22, "black", fontweight="bold")
label(.135, .845, "capillary modes → OAM modes, one line per Bessel order", 14)

# ---------------------------------------------------------------- 5. OAM beam (lg_vortex_beams style), ad hoc side
ax3 = fig.add_axes([.035, .27, .1, .12], projection="3d"); ax3.set_axis_off(); ax3.patch.set_alpha(0)
ax3.set_facecolor((0, 0, 0, 0))
rr, pp = np.meshgrid(np.linspace(.35, 1, 18), np.linspace(0, 2 * np.pi, 160))
for turn in range(3):
    ax3.plot_surface(rr * np.cos(pp), pp / (2 * np.pi) + turn, rr * np.sin(pp), facecolors=BWR(.5 + .5 * np.cos(2 * np.pi * rr)),
                     shade=False, rstride=2, cstride=1, linewidth=0, antialiased=True, alpha=.95)
ax3.view_init(elev=14, azim=-62); ax3.set_box_aspect((1, 2.4, 1))
label(.16, .335, "OAM beam ·\nhelical wavefront", 12.5, ha="left")

# ---------------------------------------------------------------- 6. MPI_TDSE style, ab initio side
a = ax_at(.835, .64, .11, .19); a.set_xlim(-1.25, 1.25); a.set_ylim(-1.25, 1.25)
a.add_patch(Circle((0, 0), 1.12, fill=False, ec=TEXT, lw=2.0, alpha=.5))
for rk in (.33, .66, .99):
    a.add_patch(Circle((0, 0), rk, fill=False, ec=MUTED, lw=.8, alpha=.5))
for th in np.arange(8) * np.pi / 4:
    a.plot([0, np.cos(th)], [0, np.sin(th)], color=MUTED, lw=.7, alpha=.45)
    for rk in (.33, .66, .99):
        a.scatter([rk * np.cos(th)], [rk * np.sin(th)], s=110, color="#3b3bd6", alpha=.18, lw=0)
        a.scatter([rk * np.cos(th)], [rk * np.sin(th)], s=24, color="#3b3bd6", alpha=.95, lw=0)
a.scatter([0], [0], s=24, color="#3b3bd6")
label(.89, .625, "each point of the fiber section solves its own TDSE", 12.5)
fig.patches.append(FancyArrowPatch((.89, .605), (.89, .555), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=16,
                                   color=OLIVE, lw=1.6, alpha=.85))
a = ax_at(.795, .45, .19, .095); sel = slice(int(len(t) * .3), int(len(t) * .75))
soft_line(a, t[sel], src[sel] / np.abs(src[sel]).max(), OLIVE, 1.3)
label(.89, .438, "dipole acceleration ⟨−∂ₓV − E⟩ of the atom", 12.5)
a = ax_at(.795, .31, .19, .1); soft_line(a, hh, hs, GOLD, 1.6); a.set_ylim(-6.5, .3)
label(.89, .298, f"dipole spectrum ({GAS_NAME}, {I_LABEL})", 12.5)

fig.savefig("/tmp/_hero_raw.png", dpi=DPI, transparent=True); plt.close(fig)

# ---------------------------------------------------------------- the center fades out for the title and the buttons
im = Image.open("/tmp/_hero_raw.png").convert("RGBA").resize((W, H))
arr = np.asarray(im, dtype=float)
yy, xx = np.mgrid[0:H, 0:W]
clear = 1 - .78 * np.exp(-((xx - .54 * W) ** 2 / (.25 * W) ** 2 + (yy - .3 * H) ** 2 / (.2 * H) ** 2))   # behind the title and the card
arr[..., 3] *= clear
Image.fromarray(arr.clip(0, 255).astype(np.uint8)).save(out, "WEBP", quality=88, method=6)
print("written", out)
