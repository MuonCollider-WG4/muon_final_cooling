# Final Cooling (FC) Lattice — G4beamline simulation

Tracks a Gaussian μ⁺ bunch through the 10-cell final-cooling lattice with
G4beamline and computes the beam parameters (emittances, Twiss, transmission)
at every z-plane with `ecalc9`.

```
ParticleCreator.py ──► BeamInput_Cell0.txt ──► g4bl FC_Lattice_v1.g4bl ──► FC_Lattice.txt
                                                                                │
                                         ecalc9 ◄── for009.dat (link) ◄─────────┘
                                            │
                                            ▼
                                      ecalc9.out   (beam parameters vs z)
```

---

## 1. Requirements

| Tool | Version used | Notes |
|---|---|---|
| G4beamline | **3.08** (Geant4 inside the G4beamline distribution) | physics list `QGSP_BERT` |
| Python 3 | 3.10 (any ≥ 3.8 works) | only `numpy` needed |
| gfortran | any recent | to compile `ecalc9` |

Check:
```bash
g4bl 2>&1 | head -3        # prints the G4beamline banner
python3 -c "import numpy; print(numpy.__version__)"
gfortran --version
```

## 2. Files

| File | Purpose |
|---|---|
| `ParticleCreator.py` | creates the initial muon bunch |
| `FC_Lattice_v1.g4bl` | final cooling lattice version 1.0: solenoids, LH₂ absorbers, RF, beam, output |
| `ecalc9.for` | `ecalc9` source: emittance / Twiss statistics (see below) |
| `*_C.dat` | coil field maps (not included, created on the first run and reused afterwards) |

Everything is run **from this folder**.

**About `ecalc9.for`:** ECALC9 (version 2) was written by G. Penn (LBL) as an
emittance postprocessor for ICOOL `for009.dat` files and distributed with the ICOOL
utilities by R. C. Fernow (BNL): <https://www.cap.bnl.gov/ICOOL/fernow/readme.html>.
The copy here is modified: parameters are fixed in the code (no keyboard input), and
the `COMMON/CONTROL/` lines were re-split to fit the 72-column fixed-form limit.

## 3. Step by step

### Step 1 — Create the muon bunch

```bash
python3 ParticleCreator.py
```

* Output: `BeamInput_Cell0.txt` (G4beamline BLTrackFile, units mm, MeV/c, ns).
* All beam settings are at the top of the script:

| Parameter | Value | Meaning |
|---|---|---|
| `N` | 10000 | number of macro particles |
| `Pref` | 0.145897 GeV/c | reference momentum |
| `norm_emi_T` | 140 µm | transverse normalized emittance |
| `norm_emi_L` | 1.5 mm | longitudinal normalized emittance |
| `sigE` | 2.0 MeV | energy spread |
| `Bz` | 4.0 T | field at the start (for matching) |
| `Lcan` | 0.0 | canonical angular momentum |

The bunch is random: each run gives a new sample.

### Step 2 — Run G4beamline

```bash
g4bl FC_Lattice_v1.g4bl > g4bl.out 2>&1
```
Some Mac users have issues with the installation from source. As an alternative the G4Beamline App can be downloaded from https://www.muonsinc.com/Website1/G4beamline .
* Reads `BeamInput_Cell0.txt`.
* Writes `FC_Lattice.txt`: all particles at every z-plane from 0 to 61.5 m in 50 mm steps
  (ICOOL `for009` format). This file is ~1.4 GB for 10k particles.
* The first run also computes the coil field maps `*_C.dat` (slow). Later runs reuse them.
  **If you change a coil geometry (radius, length), delete its `*_C.dat`.** Changing only a
  current is fine.
* Run time for 10k particles: ~10–15 min on an Apple-silicon Mac.
* Check the end of `g4bl.out`: it should say `simulation complete` and `0 Fatal`.

### Step 3 — Compile `ecalc9` (once)

```bash
# Linux
gfortran -O2 -w -ffixed-line-length-none -o ecalc9 ecalc9.for
# macOS
SDKROOT=$(xcrun --show-sdk-path) gfortran -O2 -w -ffixed-line-length-none -o ecalc9 ecalc9.for
```

### Step 4 — Compute the beam statistics

`ecalc9` always reads a file called **`for009.dat`**. That name is hard-coded,
and G4beamline writes `FC_Lattice.txt`. A symbolic link is enough, since the
format is already correct:

```bash
ln -sf FC_Lattice.txt for009.dat
./ecalc9
```

* Output: **`ecalc9.out`**

## 4. Reading the result — `ecalc9.out`

One line per z-plane, columns:

| # | Column | Meaning | Unit |
|---|---|---|---|
| 1 | `regn` | z-plane index | – |
| 2 | `Z` | position | m |
| 3 | `Bz` | on-axis field (reference particle) | T |
| 4 | `eperp` | transverse normalized emittance | m |
| 5 | `elong` | longitudinal normalized emittance | m |
| 6 | `e6D` | 6D emittance | m³ |
| 7 | `Ldim` | dimensionless canonical angular momentum | – |
| 8 | `Pzavg` | mean Pz | GeV/c |
| 9, 10 | `beta`, `alpha` | transverse Twiss | m, – |
| 11, 12 | `betaL`, `alphaL` | longitudinal Twiss | m, – |
| 13 | `n0` | particles used (after cuts) | – |
| 14, 15 | `n1`, `n2` | particles inside emittance cuts | – |
| 16 | `Lcan` | canonical angular momentum | eV·s |
| 17, 18 | `sigmaE`, `sigmaT` | energy and time spread | GeV, ns |
| 19, 20 | `corrE`, `corrT` | energy/time – amplitude correlation | – |
| 21 | `sigmaE_c` | energy spread, amplitude correlation removed | GeV |
| 22, 23 | `xavg`, `yavg` | beam centroid | m |
| 24–27 | `Dx`, `Dy`, `Dr`, `Dr2` | dispersion | m |

Built-in settings of `ecalc9` (no input asked, changed by the author of this README):
μ⁺ only, 4σ transverse / 3σ longitudinal amplitude cuts (changed by the author as well),
energy-amplitude correlation subtracted, no RF time folding.
