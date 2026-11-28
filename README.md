# UPPEHCFs-TDSE — website

Website of **UPPEHCFs-TDSE**: multimode unidirectional pulse propagation in gas-filled hollow-core fibers, with ad hoc
nonlinear models (ImperiumX, runUPPE) or an ab initio coupling with the time-dependent Schrödinger equation
(UPPE_TDSE, NewTDSE), and the desktop Interface of these codes.

This repository contains **only the website** (documentation, tutorials). The codes and the Interface are available
upon request.

## Structure

```text
index.html            landing page
docs/, tutorials/     generated pages (do not edit: edit _src/ and rebuild)
source.html           source code (upon request)
_src/                 page contents (HTML fragments with a metadata line)
_build/build.py       generator: layout, navigation, code highlighting (Python 3 + Pygments)
_build/make_background.py   landing image, made from results of the codes
_build/make_physics_fig.py  dispersion figure of the "Physical model" page (Interface kernel data)
_build/make_evol_fig.py     temporal and spectral evolution (five-mode run), as Fig. 2.21 (c, d) of the manuscript
_build/make_transm_fig.py   transmission per mode and nonlinear phases (five-mode run), as Fig. 2.22 of the manuscript
_build/make_rates_fig.py    ionization rates (PPT, ADK, ADK-type), as Fig. 1.12 of the manuscript
_build/make_mode_tiles.py   mode tiles of the landing image (FiberModes of ImperiumX, manuscript style)
assets/               style sheet, scripts, images, screenshots, manuscript figures (assets/img/manuscript)
```

## Rebuild

```sh
cd _build
python3 build.py                     # regenerates docs/, tutorials/ and source.html
python3 make_physics_fig.py          # assets/img/physics_dispersion.webp
python3 make_rates_fig.py <Manuscript_ConfigsandData/Tools/chapter1_formulation>
python3 make_mode_tiles.py <ImperiumX/src>                         # tiles/ (not versioned)
python3 make_background.py <runUPPE data_*.h5> <NewTDSE tdse_*.h5>   # assets/img/hero.webp
```

## Author

Amadou DIALLO (PhD, CELIA — CEntre Lasers Intenses et Applications, University of Bordeaux – CNRS – CEA).
Supervisors: Fabrice CATOIRE and Dominique DESCAMPS.

© 2026 Amadou DIALLO and Fabrice CATOIRE, CELIA (CEntre Lasers Intenses et Applications). All rights reserved.
