#!/usr/bin/env python3
"""
Neutrino reconstruction using Gram Matrix method with 2D mass scanning
Scans m1 and m2 independently from 0 to max limit, selects best based on likelihood
Enforces kinematic limits based on parent tau and visible lepton mass.

Based on mmc_leplep_gram_matrix.py but with independent 2D mass scan capability
"""

import numpy as np
import vector
import h5py
import pickle
import argparse
import awkward as ak
from pathlib import Path
from tqdm import tqdm
import time
import itertools
from MMC_util import mixture_pdf, get_ptau_bin_id

vector.register_awkward()

# Physical Constants
M_TAU = 1.77686
SQRT_S = 91.2


def _det3(a11, a12, a13, a21, a22, a23, a31, a32, a33):
    """Calculate 3x3 determinant"""
    return (
        a11 * (a22 * a33 - a23 * a32)
        - a12 * (a21 * a33 - a23 * a31)
        + a13 * (a21 * a32 - a22 * a31)
    )


def _eps_normal(v1, v2, v3):
    """
    Build n_raw^mu = epsilon^{mu nu rho sigma} v1_nu v2_rho v3_sigma
    Returns a vector orthogonal to (v1, v2, v3) with n·n = -1 (spacelike)
    """
    t1, x1, y1, z1 = v1.E, v1.px, v1.py, v1.pz
    t2, x2, y2, z2 = v2.E, v2.px, v2.py, v2.pz
    t3, x3, y3, z3 = v3.E, v3.px, v3.py, v3.pz

    n0 = _det3(x1, y1, z1, x2, y2, z2, x3, y3, z3)
    n1 = -_det3(t1, y1, z1, t2, y2, z2, t3, y3, z3)
    n2 = _det3(t1, x1, z1, t2, x2, z2, t3, x3, z3)
    n3 = -_det3(t1, x1, y1, t2, x2, y2, t3, x3, y3)

    return vector.zip({
        "px": n1,
        "py": n2,
        "pz": n3,
        "E": n0,
    })


class LikelihoodCalculator:
    """Calculate likelihood using dR and p_tau"""
    def __init__(self, hist_array: dict):
        self.hist_array = hist_array
    
    def P_deltaR(self, delta_R: np.ndarray, p_tau: np.ndarray):
        """Calculate P(dR | p_tau) from PDF"""
        bin_indices = get_ptau_bin_id(p_tau)
        max_idx = len(self.hist_array["w"]) - 1
        bin_indices = np.clip(bin_indices, 0, max_idx)
        
        w = self.hist_array["w"][bin_indices]
        mu = self.hist_array["mu"][bin_indices]
        sigma = self.hist_array["sigma"][bin_indices]
        h = self.hist_array["h"][bin_indices]
        A = self.hist_array["A"][bin_indices]
        B = self.hist_array["B"][bin_indices]
        
        return mixture_pdf(delta_R, w, mu, sigma, h, A, B)
    
    def event_likelihood(self, dR_1: np.ndarray, p_tau_1: np.ndarray, 
                         dR_2: np.ndarray, p_tau_2: np.ndarray):
        """Calculate total likelihood from two tau legs"""
        P_1 = self.P_deltaR(dR_1, p_tau_1)
        P_2 = self.P_deltaR(dR_2, p_tau_2)
        return P_1 * P_2


def compute_neutrino_momenta_gram_with_mass_scan(
        vis1_p4: vector.Array,      # (num_events,)
        vis2_p4: vector.Array,      # (num_events,)
        m_mass_scan: np.ndarray,    # 1D array of mass values to scan (will be turned into 2D grid)
        likelihood_calc: LikelihoodCalculator = None,
):
    """
    Reconstruct neutrino 4-momenta using Gram matrix approach with a 2D mass scan.
    
    Returns:
        k1_p4_all: (num_events, num_mass_points) array of neutrino 4-momenta
        k2_p4_all: (num_events, num_mass_points) array of neutrino 4-momenta
        flag_valid_all: (num_events, num_mass_points) validity flags
        nll_all: (num_events, num_mass_points) negative log likelihoods
    """
    
    num_events = len(vis1_p4)
    
    # Create 2D grid of mass combinations
    mass_pairs = list(itertools.product(m_mass_scan, m_mass_scan))
    num_mass_points = len(mass_pairs)
    
    # Initial state
    P = vector.zip({
        "px": np.zeros(num_events),
        "py": np.zeros(num_events),
        "pz": np.zeros(num_events),
        "E":  np.full(num_events, SQRT_S),
    })
    
    v1 = vis1_p4
    v2 = vis2_p4
    Q = P - v1 - v2  # Total neutrino momentum
    
    # Precompute dot products and visible masses (event-level)
    v1_sq = np.asarray(v1.dot(v1))      
    v2_sq = np.asarray(v2.dot(v2))      
    Q_sq  = np.asarray(Q.dot(Q))        
    v2_dot_Q = np.asarray(v2.dot(Q))    
    
    vis1_mass = np.asarray(v1.mass)
    vis2_mass = np.asarray(v2.mass)
    
    m_tau_sq = M_TAU**2
    
    # Build Gram matrix for each event: G_ij = v_i · v_j
    v1v1 = np.asarray(v1.dot(v1))
    v1v2 = np.asarray(v1.dot(v2))
    v1Q  = np.asarray(v1.dot(Q))
    v2v2 = np.asarray(v2.dot(v2))
    v2Q  = np.asarray(v2.dot(Q))
    QQ   = np.asarray(Q.dot(Q))
    
    G = np.zeros((num_events, 3, 3))
    G[:, 0, 0] = v1v1
    G[:, 0, 1] = v1v2
    G[:, 0, 2] = v1Q
    G[:, 1, 0] = v1v2
    G[:, 1, 1] = v2v2
    G[:, 1, 2] = v2Q
    G[:, 2, 0] = v1Q
    G[:, 2, 1] = v2Q
    G[:, 2, 2] = QQ
    
    # Invert Gram matrix
    detG = np.linalg.det(G)
    invertible = np.abs(detG) > 1e-12
    
    Ginv = np.full_like(G, np.nan)
    Ginv[invertible] = np.linalg.inv(G[invertible])
    
    # Build normal n orthogonal to (v1, v2, Q)
    n_raw = _eps_normal(v1, v2, Q)  
    n_raw_sq = np.asarray(n_raw.dot(n_raw))
    good_normal = n_raw_sq < -1e-12
    
    norm = np.full(num_events, np.nan)
    norm[good_normal] = np.sqrt(-n_raw_sq[good_normal])
    
    # Normalize n to n·n = -1 (spacelike)
    nx = np.asarray(n_raw.px) / norm
    ny = np.asarray(n_raw.py) / norm
    nz = np.asarray(n_raw.pz) / norm
    nE = np.asarray(n_raw.E ) / norm
    
    # Initialize output arrays 
    k1_px_all = np.full((num_events, num_mass_points), np.nan, dtype=np.float32)
    k1_py_all = np.full((num_events, num_mass_points), np.nan, dtype=np.float32)
    k1_pz_all = np.full((num_events, num_mass_points), np.nan, dtype=np.float32)
    k1_E_all = np.full((num_events, num_mass_points), np.nan, dtype=np.float32)
    
    k2_px_all = np.full((num_events, num_mass_points), np.nan, dtype=np.float32)
    k2_py_all = np.full((num_events, num_mass_points), np.nan, dtype=np.float32)
    k2_pz_all = np.full((num_events, num_mass_points), np.nan, dtype=np.float32)
    k2_E_all = np.full((num_events, num_mass_points), np.nan, dtype=np.float32)
    
    flag_valid_all = np.zeros((num_events, num_mass_points), dtype=np.int8)
    nll_all = np.full((num_events, num_mass_points), np.inf, dtype=np.float32)
    
    # Scan over 2D grid of mass points
    for m_idx, (m1_miss, m2_miss) in enumerate(mass_pairs):
        m1_sq = m1_miss**2
        m2_sq = m2_miss**2
        
        # Enforce physical mass bounds (di-neutrino mass < tau mass - visible mass)
        physically_allowed = (m1_miss < (M_TAU - vis1_mass)) & (m2_miss < (M_TAU - vis2_mass))
        
        # Compute a, b, c for this mass hypothesis
        a = 0.5 * (m_tau_sq - v1_sq - m1_sq)           
        a2 = 0.5 * (m_tau_sq - v2_sq - m2_sq)          
        b = v2_dot_Q - a2                              
        c = 0.5 * (Q_sq + m1_sq - m2_sq)               
        
        # Solve for α: α = G^-1 · d
        d = np.stack([a, b, c], axis=-1)  
        alpha = np.einsum("eij,ej->ei", Ginv, d)  
        
        # Build k0 = α1*v1 + α2*v2 + α3*Q
        a1 = alpha[:, 0]
        a2_alpha = alpha[:, 1]
        a3 = alpha[:, 2]
        
        k0_px = a1 * np.asarray(v1.px) + a2_alpha * np.asarray(v2.px) + a3 * np.asarray(Q.px)
        k0_py = a1 * np.asarray(v1.py) + a2_alpha * np.asarray(v2.py) + a3 * np.asarray(Q.py)
        k0_pz = a1 * np.asarray(v1.pz) + a2_alpha * np.asarray(v2.pz) + a3 * np.asarray(Q.pz)
        k0_E  = a1 * np.asarray(v1.E ) + a2_alpha * np.asarray(v2.E ) + a3 * np.asarray(Q.E )
        
        # k0^2 = k0·k0
        k0_sq = k0_E**2 - k0_px**2 - k0_py**2 - k0_pz**2
        
        # β^2 = k0^2 - m1^2 
        beta2 = k0_sq - m1_sq
        
        # Real solutions require β^2 ≥ 0
        tol = 1e-10
        beta2_clipped = np.where(beta2 > 0.0, beta2, 0.0)
        beta = np.sqrt(beta2_clipped)
        
        real_solution = beta2 >= -tol
        good_event_basis = invertible & good_normal
        
        # Two candidate solutions
        k1p_px = k0_px + beta * nx
        k1p_py = k0_py + beta * ny
        k1p_pz = k0_pz + beta * nz
        k1p_E  = k0_E  + beta * nE
        
        k1m_px = k0_px - beta * nx
        k1m_py = k0_py - beta * ny
        k1m_pz = k0_pz - beta * nz
        k1m_E  = k0_E  - beta * nE
        
        Qpx = np.asarray(Q.px)
        Qpy = np.asarray(Q.py)
        Qpz = np.asarray(Q.pz)
        QE  = np.asarray(Q.E)
        
        k2p_px = Qpx - k1p_px
        k2p_py = Qpy - k1p_py
        k2p_pz = Qpz - k1p_pz
        k2p_E  = QE  - k1p_E
        
        k2m_px = Qpx - k1m_px
        k2m_py = Qpy - k1m_py
        k2m_pz = Qpz - k1m_pz
        k2m_E  = QE  - k1m_E
        
        # Check mass shells
        k1p_sq = k1p_E**2 - k1p_px**2 - k1p_py**2 - k1p_pz**2
        k2p_sq = k2p_E**2 - k2p_px**2 - k2p_py**2 - k2p_pz**2
        k1m_sq = k1m_E**2 - k1m_px**2 - k1m_py**2 - k1m_pz**2
        k2m_sq = k2m_E**2 - k2m_px**2 - k2m_py**2 - k2m_pz**2
        
        mass_tol = 1e-6
        
        valid_plus = (
            good_event_basis
            & real_solution
            & physically_allowed
            & (k1p_E > 0.0)
            & (k2p_E > 0.0)
            & (np.abs(k1p_sq - m1_sq) < mass_tol)
            & (np.abs(k2p_sq - m2_sq) < mass_tol)
        )
        
        valid_minus = (
            good_event_basis
            & real_solution
            & physically_allowed
            & (k1m_E > 0.0)
            & (k2m_E > 0.0)
            & (np.abs(k1m_sq - m1_sq) < mass_tol)
            & (np.abs(k2m_sq - m2_sq) < mass_tol)
        )
        
        # Determine flag
        n_valid = valid_plus.astype(int) + valid_minus.astype(int)
        flag = np.where(n_valid == 0, 0, np.where(n_valid == 1, 1, 2))
        
        # Choose solution when both exist: pick the one with larger k1_E
        choose_plus = (
            (valid_plus & ~valid_minus)
            | (valid_plus & valid_minus & (k1p_E >= k1m_E))
        )
        
        # Fill chosen solution
        k1_px = np.full_like(k0_px, np.nan)
        k1_py = np.full_like(k0_py, np.nan)
        k1_pz = np.full_like(k0_pz, np.nan)
        k1_E  = np.full_like(k0_E, np.nan)
        
        k2_px = np.full_like(k0_px, np.nan)
        k2_py = np.full_like(k0_py, np.nan)
        k2_pz = np.full_like(k0_pz, np.nan)
        k2_E  = np.full_like(k0_E, np.nan)
        
        k1_px[choose_plus] = k1p_px[choose_plus]
        k1_py[choose_plus] = k1p_py[choose_plus]
        k1_pz[choose_plus] = k1p_pz[choose_plus]
        k1_E[choose_plus]  = k1p_E[choose_plus]
        
        k2_px[choose_plus] = k2p_px[choose_plus]
        k2_py[choose_plus] = k2p_py[choose_plus]
        k2_pz[choose_plus] = k2p_pz[choose_plus]
        k2_E[choose_plus]  = k2p_E[choose_plus]
        
        choose_minus = ~choose_plus & (valid_minus | valid_plus)
        k1_px[choose_minus] = k1m_px[choose_minus]
        k1_py[choose_minus] = k1m_py[choose_minus]
        k1_pz[choose_minus] = k1m_pz[choose_minus]
        k1_E[choose_minus]  = k1m_E[choose_minus]
        
        k2_px[choose_minus] = k2m_px[choose_minus]
        k2_py[choose_minus] = k2m_py[choose_minus]
        k2_pz[choose_minus] = k2m_pz[choose_minus]
        k2_E[choose_minus]  = k2m_E[choose_minus]
        
        # Calculate likelihood-based NLL
        if likelihood_calc is not None:
            # Build tau 4-vectors: tau = vis + neutrino
            tau1_px = np.asarray(v1.px) + k1_px
            tau1_py = np.asarray(v1.py) + k1_py
            tau1_pz = np.asarray(v1.pz) + k1_pz
            tau1_E = np.asarray(v1.E) + k1_E
            
            tau2_px = np.asarray(v2.px) + k2_px
            tau2_py = np.asarray(v2.py) + k2_py
            tau2_pz = np.asarray(v2.pz) + k2_pz
            tau2_E = np.asarray(v2.E) + k2_E
            
            tau1 = vector.zip({
                "px": tau1_px,
                "py": tau1_py,
                "pz": tau1_pz,
                "E": tau1_E,
            })
            tau2 = vector.zip({
                "px": tau2_px,
                "py": tau2_py,
                "pz": tau2_pz,
                "E": tau2_E,
            })
            
            # Build neutrino vectors for likelihood calculation
            nu1_calc = vector.zip({
                "px": k1_px,
                "py": k1_py,
                "pz": k1_pz,
                "E": k1_E,
            })
            nu2_calc = vector.zip({
                "px": k2_px,
                "py": k2_py,
                "pz": k2_pz,
                "E": k2_E,
            })
            
            # Calculate dR and p_tau
            dR_1 = v1.deltaR(nu1_calc)
            dR_2 = v2.deltaR(nu2_calc)
            p_tau_1 = tau1.p
            p_tau_2 = tau2.p
            
            # Calculate likelihood
            L = likelihood_calc.event_likelihood(dR_1, p_tau_1, dR_2, p_tau_2)
            
            # Convert to NLL: -log(L), but handle L=0 and invalid solutions
            nll = np.where(flag > 0, -np.log(np.maximum(L, 1e-10)), 100.0)
        else:
            # Fallback: prefer solutions with valid flag, penalize higher masses slightly
            nll = np.where(flag > 0, 1.0, 100.0 + m1_miss**2 + m2_miss**2)
        
        # Store components directly
        k1_px_all[:, m_idx] = k1_px
        k1_py_all[:, m_idx] = k1_py
        k1_pz_all[:, m_idx] = k1_pz
        k1_E_all[:, m_idx] = k1_E
        
        k2_px_all[:, m_idx] = k2_px
        k2_py_all[:, m_idx] = k2_py
        k2_pz_all[:, m_idx] = k2_pz
        k2_E_all[:, m_idx] = k2_E
        
        flag_valid_all[:, m_idx] = flag.astype(np.int8)
        nll_all[:, m_idx] = nll
    
    return k1_px_all, k1_py_all, k1_pz_all, k1_E_all, k2_px_all, k2_py_all, k2_pz_all, k2_E_all, flag_valid_all, nll_all


def main():
    parser = argparse.ArgumentParser(description="Neutrino reconstruction with 2D mass scanning (Gram Matrix)")
    parser.add_argument("--raw_file_path", type=str, 
                       default="/eos/user/c/chenhua/lep_tree_ana/output/tau_v3_condor_new_event_category/Ztautau/filtered___tautau_inclusive_preselection_with_mumu_prad0p9_iso_170_loose_cuts_only_final_cut.parquet",
                       help="Path to parquet data")
    parser.add_argument("--max_events", type=int, default=-1, help="Max events to process")
    parser.add_argument("--output", type=str, default="mmc_leplep_gram_matrix_mass_independently_scan.pkl", help="Output pkl file")
    parser.add_argument("--mass_min", type=float, default=0.0, help="Minimum mass to scan (GeV)")
    parser.add_argument("--mass_max", type=float, default=1.6, help="Maximum mass to scan (GeV)") # Adjusted default to be safer kinematically
    parser.add_argument("--mass_points", type=int, default=160, help="Number of mass scan points (1D)")
    
    args = parser.parse_args()
    
    # Create mass scan grid
    m_mass_scan = np.linspace(args.mass_min, args.mass_max, args.mass_points)
    mass_pairs = list(itertools.product(m_mass_scan, m_mass_scan))
    mass_pairs_array = np.array(mass_pairs)
    
    print(f"[INFO] 1D Mass points ({len(m_mass_scan)}): {m_mass_scan}")
    print(f"[INFO] Total 2D scan combinations: {len(mass_pairs)}")
    
    print(f"[INFO] Loading data from {args.raw_file_path}...")
    data = ak.from_parquet(args.raw_file_path)
    
    # Filter event_category == 44
    if "event_category" in data.fields:
        data = data[data["event_category"] == 44]
        print(f"[INFO] Filtered to event_category == 44: {len(data)} events")
    
    if args.max_events > 0:
        data = data[:args.max_events]
    
    total_events = len(data)
    print(f"[INFO] Processing {total_events} events...")
    
    # Extract visible momenta
    vis1_np = vector.arr({
        "px": ak.to_numpy(data["LeadA_px"]),
        "py": ak.to_numpy(data["LeadA_py"]),
        "pz": ak.to_numpy(data["LeadA_pz"]),
        "E":  ak.to_numpy(data["LeadA_E"])
    })
    
    vis2_np = vector.arr({
        "px": ak.to_numpy(data["LeadB_px"]),
        "py": ak.to_numpy(data["LeadB_py"]),
        "pz": ak.to_numpy(data["LeadB_pz"]),
        "E":  ak.to_numpy(data["LeadB_E"])
    })
    
    charge_a = ak.to_numpy(data["LeadA_charge"])
    eventID = ak.to_numpy(data["evtNumber"])
    
    # Load PDF parameters and create likelihood calculator
    print("[INFO] Loading PDF parameters from h5 file...")
    pdf_file_path = Path(__file__).parent / "mmc_lep_lep_parameters_from_raw_new1.h5"
    
    hist_array_lep = {}
    with h5py.File(pdf_file_path, "r") as f:
        lep_group = f["lep"]
        for key in lep_group.keys():
            hist_array_lep[key] = lep_group[key][:]
    
    likelihood_calc = LikelihoodCalculator(hist_array_lep)
    
    # Reconstruct neutrinos with mass scanning
    print("[INFO] Reconstructing neutrinos with 2D mass scanning...")
    start_time = time.time()
    
    k1_px_all, k1_py_all, k1_pz_all, k1_E_all, k2_px_all, k2_py_all, k2_pz_all, k2_E_all, flag_valid_all, nll_all = compute_neutrino_momenta_gram_with_mass_scan(vis1_np, vis2_np, m_mass_scan, likelihood_calc)
    
    elapsed = time.time() - start_time
    print(f"[INFO] Reconstruction completed in {elapsed:.2f}s")
    
    # Select best mass hypothesis for each event based on NLL
    best_mass_idx = np.argmin(nll_all, axis=1)
    
    # Extract best solutions
    best_nu1_px = np.array([k1_px_all[i, best_mass_idx[i]] for i in range(total_events)])
    best_nu1_py = np.array([k1_py_all[i, best_mass_idx[i]] for i in range(total_events)])
    best_nu1_pz = np.array([k1_pz_all[i, best_mass_idx[i]] for i in range(total_events)])
    best_nu1_E = np.array([k1_E_all[i, best_mass_idx[i]] for i in range(total_events)])
    
    best_nu2_px = np.array([k2_px_all[i, best_mass_idx[i]] for i in range(total_events)])
    best_nu2_py = np.array([k2_py_all[i, best_mass_idx[i]] for i in range(total_events)])
    best_nu2_pz = np.array([k2_pz_all[i, best_mass_idx[i]] for i in range(total_events)])
    best_nu2_E = np.array([k2_E_all[i, best_mass_idx[i]] for i in range(total_events)])
    
    best_flag = np.array([flag_valid_all[i, best_mass_idx[i]] for i in range(total_events)])
    best_nll = np.array([nll_all[i, best_mass_idx[i]] for i in range(total_events)])
    
    # Extract independent m1 and m2 used for the best hypothesis
    best_m1_used = mass_pairs_array[best_mass_idx, 0]
    best_m2_used = mass_pairs_array[best_mass_idx, 1]
    
    # Statistics
    print(f"\n=== Reconstruction Statistics ===")
    print(f"Total events: {total_events}")
    print(f"No solution (flag=0): {np.sum(best_flag == 0)}")
    print(f"One solution (flag=1): {np.sum(best_flag == 1)}")
    print(f"Two solutions (flag=2): {np.sum(best_flag == 2)}")
    print(f"Valid events (flag>0): {np.sum(best_flag > 0)}")
    
    # Sort by charge
    nu_p_px = np.where(charge_a > 0, best_nu1_px, best_nu2_px)
    nu_p_py = np.where(charge_a > 0, best_nu1_py, best_nu2_py)
    nu_p_pz = np.where(charge_a > 0, best_nu1_pz, best_nu2_pz)
    nu_p_E  = np.where(charge_a > 0, best_nu1_E, best_nu2_E)
    nu_p = vector.array({"px": nu_p_px, "py": nu_p_py, "pz": nu_p_pz, "E": nu_p_E})
    
    nu_m_px = np.where(charge_a < 0, best_nu1_px, best_nu2_px)
    nu_m_py = np.where(charge_a < 0, best_nu1_py, best_nu2_py)
    nu_m_pz = np.where(charge_a < 0, best_nu1_pz, best_nu2_pz)
    nu_m_E  = np.where(charge_a < 0, best_nu1_E, best_nu2_E)
    nu_m = vector.array({"px": nu_m_px, "py": nu_m_py, "pz": nu_m_pz, "E": nu_m_E})
    
    # Save results
    output_path = Path(args.output)
    print(f"\n[INFO] Saving results to {output_path}...")
    with open(output_path, "wb") as f:
        pickle.dump({
            "nu_p": nu_p,
            "nu_m": nu_m,
            "flag_valid": best_flag,
            "EventID": eventID,
            "m1_used": best_m1_used,
            "m2_used": best_m2_used,
            "nll": best_nll,
        }, f)
    
    print(f"[✓] Done!")


if __name__ == "__main__":
    main()