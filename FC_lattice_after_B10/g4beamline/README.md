# Final cooling lattice after B10 (G4beamline)

Bernd Stechauner, CERN, Nov 2026

How to run it:

1. Make the muon bunch (10k particles, settings at the top of the script):
   python3 ParticleCreator.py

2. Run G4beamline (I used v3.08), takes ~15 min on my Mac:
   g4bl FC_Lattice_v1.g4bl
   The first run also builds the coil field maps (*_C.dat), later runs reuse them.

3. Compile and run ecalc9 to get the beam parameters:
   gfortran -o ecalc9 ecalc9.for
   ln -sf FC_Lattice.txt for009.dat
   ./ecalc9
   ecalc9 only reads for009.dat, hence the link. Results are in ecalc9.out,
   one line per z-plane (Z [m], eperp [m], elong [m], e6D, beta, ...).

ecalc9.for is G. Penn's (LBL) ICOOL postprocessor, modified by Elena and me.
