# -- Gaussian muon bunch for G4beamline (BLTrackFile).
# Writes BeamInput_Cell0.txt.
import numpy as np

# ---------- constants (values as in coolpy) ----------
c       = 299792458.0         # speed of light [m/s]
m_mu_eV = 105658375.55        # muon mass [eV]
m_mu    = m_mu_eV * 1e-9      # muon mass [GeV]
pi      = np.pi

# ---------- beam parameters ----------
N          = 10000        # particles
PDG        = -13          # mu+ (mu-: PDG=13)
Pref       = 0.145897     # ref momentum [GeV/c]
norm_emi_T = 140.0e-6     # transverse norm. emittance [m]
norm_emi_L = 1.5e-3       # longitudinal norm. emittance [m]
sigE       = 2.0          # energy spread [MeV]
Bz         = 4.0          # start field [T]
Lcan       = 0.0          # canonical ang. momentum
alpha      = 0.0          # transverse alpha
w_RF       = 200e6        # RF frequency [Hz], time transform
outfile    = 'BeamInput_Cell0.txt'

# ---------- longitudinal ----------
beta_rel = Pref / np.sqrt(Pref*Pref + m_mu*m_mu)
sigPZ = sigE / beta_rel                         # momentum spread [MeV/c]
print(Pref - sigPZ*1e-3, Pref + sigPZ*1e-3)     # Pz range [GeV/c]

norm_emi_L_eV = norm_emi_L / c * m_mu_eV
sigT = norm_emi_L_eV / (sigE * 1e6) * 1e9       # sigma t [ns]

# ---------- transverse (solenoid matched) ----------
p     = Pref
beta0 = abs(p * 2 / (0.29979258 * Bz))                        # beta_perp [m]
kappa = (0.29979258 * Bz) / (2 * p)                           # kappa, signed
gamma = (1 + alpha**2 + (beta0 * kappa - Lcan)**2) / beta0    # gamma_perp

sigX  = np.sqrt(norm_emi_T * beta0 * m_mu / p)    # [m]
sigPX = np.sqrt(p * norm_emi_T * m_mu * gamma)    # [GeV/c]

xpx = -m_mu * norm_emi_T * alpha                  # <x Px> = <y Py>
xpy = -m_mu * norm_emi_T * (beta0 * kappa - Lcan) # <x Py>
ypx =  m_mu * norm_emi_T * (beta0 * kappa - Lcan) # <y Px>

# ---------- covariance: x, Px, y, Py, t, Pz ----------
mean = np.array([0, 0, 0, 0, 0, Pref*1e3])
cov_matrix = np.array([
    [sigX**2, xpx,      0.,       xpy,      0,       0       ],
    [xpx,     sigPX**2, ypx,      0.,       0,       0       ],
    [0.,      ypx,      sigX**2,  xpx,      0,       0       ],
    [xpy,     0.,       xpx,      sigPX**2, 0,       0       ],
    [0.,      0.,       0.,       0.,       sigT**2, 0       ],
    [0.,      0.,       0.,       0.,       0,       sigPZ**2],
])
print(cov_matrix[:4, :4])

# ---------- sample ----------
macro = np.random.multivariate_normal(mean, cov_matrix, N)
x  = macro[:, 0] * 1e3    # [mm]
px = macro[:, 1] * 1e3    # [MeV/c]
y  = macro[:, 2] * 1e3    # [mm]
py = macro[:, 3] * 1e3    # [MeV/c]
t  = macro[:, 4]          # [ns]
pz = macro[:, 5]          # [MeV/c]
z  = 0

# ---------- write BLTrackFile ----------
with open(outfile, 'w') as f:
    f.write('#BLTrackFile NTuple\n')
    f.write('#x y z Px Py Pz t PDGid EventID TrackID ParentID Weight\n')
    f.write('#mm mm mm MeV/c MeV/c MeV/c ns - - - - -\n')
    for i in range(len(x)):
        f.write(' '.join(str(v) for v in
                (x[i], y[i], z, px[i], py[i], pz[i], t[i], PDG, i, 1, 0, 1)) + '\n')
