#!/usr/bin/env python3
"""
@file    make_background.py
@brief   Landing image of the website, drawn in the style of the manuscript figures, with a transparent background so
         that the warm backdrop of the page (same as the author's website) shows through:
         - a helium-filled hollow-core capillary of 3 m in perspective, a higher-order soliton breathing inside
           (N = 3, as Fig. 2.1 "soliton maps", RdBu_r), helium atoms;
         - spectrum S(z, lambda) of the soliton run (sech pulse, no third harmonic, EH11, nr 8, ntheta 2, nt 2048) (RdBu_r, 30 dB) with
           the resonant dispersive wave;
         - capillary modes EH, EH^{pi/2}, TE, TM, HE, HE^{pi/2}, one line per Bessel order, each ending with its OAM mode
           (OAM01, OAM11, OAM21), field and orientation arrows as "EH_modes", "TETM_modes", "HE_modes";
         - an OAM beam (helical wavefront, as "lg_vortex_beams");
         - the coupling of "MPI_TDSE": one TDSE per point of the fiber section, dipole response and harmonic spectrum.
         No equations in the labels; the two approaches (ad hoc, ab initio) are highlighted.
@author  Amadou DIALLO (PhD, CELIA)
@supervisors Fabrice CATOIRE and Dominique DESCAMPS
@date    2026
@copyright Copyright (c) 2026 Amadou DIALLO and Fabrice CATOIRE, CELIA (CEntre Lasers Intenses et Applications). All rights reserved.

Usage: python3 make_background.py <data_*.h5 of runUPPE or ImperiumX> <NewTDSE tdse_*.h5> [out.webp]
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
out = sys.argv[3] if len(sys.argv) > 3 else "../assets/img/hero.webp"
W, H, DPI = 2560, 1440, 100
TEXT, MUTED, OLIVE, GOLD = "#2a2822", "#5d5a4f", "#4e5f26", "#a0701a"     # light theme of the website
GOLD_UI, OLIVE_UI = "#c99a2e", "#6f7d35"                                  # --gold and --olive of the website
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
c0 = 299792458.0
S = (np.abs(np.fft.fftshift(np.fft.fft(U, axis=-1), axes=-1)) ** 2).sum(axis=1)
om = 2 * np.pi * (c0 / lam0 + np.fft.fftshift(np.fft.fftfreq(S.shape[1], dt)))      # omega = omega0 + domega
lam = np.linspace(80e-9, 1300e-9, 1000)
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
SOL = soliton_map()

with h5py.File(tdse) as f:
    t = np.asarray(f["TDSE_inputs/tgrid"]); src = np.asarray(f["TDSE_outputs/Sourceterm"]); w0 = float(f["TDSE_inputs/omega"][()])
spec = np.abs(np.fft.rfft(src * np.hanning(len(src)))) ** 2
oh = 2 * np.pi * np.fft.rfftfreq(len(src), t[1] - t[0]) / w0
keep = (oh > 0.3) & (oh < 40); hh, hs = oh[keep], np.log10(spec[keep] / spec[keep].max() + 1e-14)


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

# ---------------------------------------------------------------- 1. spectrum S(z, lambda) (default Interface result)
rgba = RDBU((S_dB + 30) / 30); rgba[..., 3] = 0.62 * feather(*S_dB.shape)
a = ax_at(0.27, 0.625, 0.46, 0.32)
a.imshow(rgba, origin="lower", aspect="auto", interpolation="bicubic")
label(0.5, 0.965, "spectral broadening and dispersive-wave emission of a sech soliton in helium, without third harmonic", 14)

# ---------------------------------------------------------------- 3. hollow-core capillary with a breathing soliton
X0, X1, YC, H0, H1 = 0.045, 0.955, 0.17, 0.09, 0.028
nx, ny = 1500, 420; xs = np.linspace(0, 1, nx); ys = np.linspace(-1, 1, ny); hx = (H0 + (H1 - H0) * xs) / H0
zi = np.clip((xs ** 1.2) * (SOL.shape[0] - 1), 0, SOL.shape[0] - 1).astype(int)
img = np.zeros((ny, nx, 4))
for j in range(nx):
    u = ys / hx[j]; inside = np.abs(u) <= 1
    ti = np.clip(((u + 1) / 2 * (SOL.shape[1] - 1)).astype(int), 0, SOL.shape[1] - 1)
    col = RDBU(np.sqrt(SOL[zi[j], ti])); col[:, 3] = np.where(inside, .95 - .2 * xs[j], 0) * np.clip((1 - np.abs(u)) * 14, 0, 1)
    img[:, j] = col
a = ax_at(X0, YC - H0, X1 - X0, 2 * H0); a.set_xlim(0, 1); a.set_ylim(-1, 1)
a.imshow(img, extent=[0, 1, -1, 1], aspect="auto", interpolation="bilinear", zorder=1)
for sgn in (1, -1):
    a.plot(xs, sgn * hx, color=TEXT, lw=1.8, alpha=.55, zorder=3)
    a.plot(xs, sgn * hx * 1.14, color=GOLD, lw=1.1, alpha=.45, zorder=3)
a.fill_between(xs, hx * .6, hx * .9, color="white", alpha=.18, zorder=2)
for x, hh_ in ((0.0, hx[0]), (1.0, hx[-1])):
    a.add_patch(Ellipse((x, 0), .018 * hh_, 2.28 * hh_, fill=False, ec=TEXT, lw=1.5, alpha=.55, zorder=4))
rng = np.random.default_rng(3); n = 380
px = rng.random(n) ** .8; py = (rng.random(n) * 2 - 1) * (H0 + (H1 - H0) * px) / H0 * .9; sz = 30 * (1 - .7 * px)
a.scatter(px, py, s=sz * 3, color="#f6e6a8", alpha=.35, lw=0, zorder=5); a.scatter(px, py, s=sz * .45, color="#fffaf0", alpha=.9, lw=0, zorder=6)
label(X0 + .008, YC - H0 - .028, "z = 0", 15, TEXT, ha="left"); label(X1 - .004, YC - H1 - .026, "z = 3 m", 15, TEXT, ha="right")
label(.5, YC - H0 - .028, "helium-filled hollow-core capillary · 3 m · a higher-order soliton breathing inside", 14)

# ---------------------------------------------------------------- badges: ad hoc (left) and ab initio (right)
def badge(x, y, text, fc, sub):
    fig.text(x, y, text, color="#ffffff", fontsize=18, fontweight="bold", family="Ubuntu", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.55,rounding_size=0.9", fc=fc, ec="none", alpha=.95))
    label(x, y - .04, sub, 12.5, TEXT)
badge(.105, .93, "AD HOC  ·  ImperiumX & runUPPE", GOLD_UI, "Kerr · third harmonic · ionization")
badge(.895, .93, "AB INITIO  ·  UPPE_TDSE", OLIVE_UI, "one TDSE per transverse cell · MPI")

# ---------------------------------------------------------------- 4. capillary modes and their OAM combinations, ad hoc side
# transverse field (Marcatili), n = l - 1: EH_lm ~ J_n(u r)(cos nt, -sin nt), EH_lm^{pi/2} ~ J_n(u r)(sin nt, cos nt),
# HE_lm ~ J_n(u r)(cos nt, sin nt), HE_lm^{pi/2} ~ J_n(u r)(-sin nt, cos nt), TE_0m ~ J_1 azimuthal, TM_0m ~ J_1 radial.
# One line per Bessel order J_n (degenerate modes, same u), ending with the OAM mode of charge n, J_n(u r) exp(i n t).
# Colour: E_x (E_y for the pi/2 orientation), bwr; cyan arrows: orientation of the field; OAM: phase (hue) and intensity.
def mode_field(kind, l, m, rot=False):
    if kind in ("TE", "TM"):
        u = jn_zeros(1, m)[-1]; J = jv(1, u * RR)
        return (-J * np.sin(TH), J * np.cos(TH)) if kind == "TE" else (J * np.cos(TH), J * np.sin(TH))
    n = l - 1; u = jn_zeros(n, m)[-1]; J = jv(n, u * RR); c, s_ = np.cos(n * TH), np.sin(n * TH)
    if kind == "EH": return (J * s_, J * c) if rot else (J * c, -J * s_)
    return (-J * s_, J * c) if rot else (J * c, J * s_)
qx = np.linspace(-.75, .75, 6); QX, QY = np.meshgrid(qx, qx); QR, QT = np.hypot(QX, QY), np.arctan2(QY, QX); qin = QR <= .86
mw, mh, px = .034, .034 * W / H, .04
def draw_mode(x0, y0, kind, l, m, rot=False):
    Ex, Ey = mode_field(kind, l, m, rot); nrm = np.sqrt(Ex ** 2 + Ey ** 2)[RR <= 1].max()
    a = ax_at(x0, y0, mw, mh); disk(a, (Ey if rot else Ex) / nrm, BWR, -1, 1)
    RR_, TH_ = RR, TH                                            # arrows: field evaluated at the arrow positions
    globals().update(RR=QR, TH=QT); qx_, qy_ = mode_field(kind, l, m, rot); globals().update(RR=RR_, TH=TH_)
    qn = np.hypot(qx_, qy_) + 1e-12; big = qin & (qn > .25 * qn[qin].max())
    a.quiver(QX[big], QY[big], (qx_ / qn)[big], (qy_ / qn)[big], color="#00b8d4", scale=9, width=.026, headwidth=3, alpha=.9)
    sub = f"{l}{m}" if kind in ("EH", "HE") else f"0{m}"
    label(x0 + mw / 2, y0 - .013, f"{kind}$_{{{sub}}}" + (r"^{\pi/2}$" if rot else "$"), 11, TEXT)
def draw_oam(x0, y0, n, m):
    u = jn_zeros(n, m)[-1]; F = jv(n, u * RR) * np.exp(1j * n * TH); I = np.abs(F) ** 2; I /= I[RR <= 1].max()
    hue = matplotlib.colormaps["hsv"](np.mod(np.angle(F), 2 * np.pi) / (2 * np.pi))[..., :3]
    rgb = 1 - I[..., None] * (1 - hue); img = np.dstack([rgb, np.where(RR <= 1, 1, 0)])
    a = ax_at(x0, y0, mw, mh); a.imshow(img, extent=[-1, 1, -1, 1], interpolation="bilinear")
    a.add_patch(Circle((0, 0), 1, fill=False, ec=MUTED, lw=1.2, alpha=.8)); a.set_xlim(-1.05, 1.05); a.set_ylim(-1.05, 1.05)
    label(x0 + mw / 2, y0 - .014, f"OAM$_{{{n}{m}}}$", 13, TEXT)
def arrow(x, y):
    label(x, y + mh / 2, "→", 17, OLIVE)
rows = [([("EH", 1, 1, False), ("EH", 1, 1, True)], 0, [("EH", 1, 2, False)]),
        ([("EH", 2, 1, False), ("EH", 2, 1, True), ("TE", 0, 1, False), ("TM", 0, 1, False)], 1, []),
        ([("EH", 3, 1, False), ("EH", 3, 1, True), ("HE", 3, 1, False), ("HE", 3, 1, True)], 2, [])]
for r, (group, n_oam, after) in enumerate(rows):
    y0 = .735 - r * .125; x = .01
    for md in group: draw_mode(x, y0, *md); x += px
    arrow(x + .006, y0); x += .026; draw_oam(x, y0, n_oam, 1); x += px + .012
    for md in after: draw_mode(x, y0, *md); x += px
label(.115, .845, "capillary modes → OAM modes (one line per Bessel order)", 14)

# ---------------------------------------------------------------- 5. OAM beam (lg_vortex_beams style), ad hoc side
ax3 = fig.add_axes([.03, .27, .12, .15], projection="3d"); ax3.set_axis_off(); ax3.patch.set_alpha(0)
ax3.set_facecolor((0, 0, 0, 0))
rr, pp = np.meshgrid(np.linspace(.35, 1, 18), np.linspace(0, 2 * np.pi, 160))
for turn in range(3):
    ax3.plot_surface(rr * np.cos(pp), pp / (2 * np.pi) + turn, rr * np.sin(pp), facecolors=BWR(.5 + .5 * np.cos(2 * np.pi * rr)),
                     shade=False, rstride=2, cstride=1, linewidth=0, antialiased=True, alpha=.95)
ax3.view_init(elev=14, azim=-62); ax3.set_box_aspect((1, 2.4, 1))
label(.09, .435, "OAM beam · helical wavefront", 12.5)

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
a = ax_at(.795, .45, .19, .095); sel = slice(len(t) // 6, 5 * len(t) // 6)
soft_line(a, t[sel], src[sel] / np.abs(src[sel]).max(), OLIVE, 1.3)
label(.89, .438, "dipole response of the atoms", 12.5)
a = ax_at(.795, .31, .19, .1); soft_line(a, hh, hs, GOLD, 1.6); a.set_ylim(-9.5, .3)
label(.89, .298, "high-harmonic spectrum (argon)", 12.5)

fig.savefig("/tmp/_hero_raw.png", dpi=DPI, transparent=True); plt.close(fig)

# ---------------------------------------------------------------- the center fades out for the title and the buttons
im = Image.open("/tmp/_hero_raw.png").convert("RGBA").resize((W, H))
arr = np.asarray(im, dtype=float)
yy, xx = np.mgrid[0:H, 0:W]
clear = 1 - .78 * np.exp(-((xx - W / 2) ** 2 / (.25 * W) ** 2 + (yy - .40 * H) ** 2 / (.19 * H) ** 2))
arr[..., 3] *= clear
Image.fromarray(arr.clip(0, 255).astype(np.uint8)).save(out, "WEBP", quality=88, method=6)
print("written", out)
