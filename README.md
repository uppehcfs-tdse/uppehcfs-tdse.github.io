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
assets/               style sheet, scripts, images and screenshots
```

## Rebuild

```sh
cd _build
python3 build.py                     # regenerates docs/, tutorials/ and source.html
```

## Author

Amadou DIALLO (PhD, CELIA — CEntre Lasers Intenses et Applications, University of Bordeaux – CNRS – CEA).
Supervisors: Fabrice CATOIRE and Dominique DESCAMPS.

© 2026 Amadou DIALLO, CELIA (CEntre Lasers Intenses et Applications). All rights reserved.
