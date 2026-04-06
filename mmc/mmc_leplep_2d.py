import numpy as np
import vector
import time
from pathlib import Path
import argparse
import h5py
import pickle
import awkward as ak

from MMC_func import MissingMassCalculator
from MMC_util import mixture_pdf, get_ptau_bin_id, parallel_calculation

vector.register_awkward()

class MMCLepLepLEP2D(MissingMassCalculator):
    def __init__(
            self,
            hist_array: dict,
            sqrt_s: float = 91.2,        
            phi_grid_points: int = 50,   
            theta_grid_points: int = 50, 
            phi_search_range: float = 0.3,
            theta_search_range: float = 0.3,
            sigma_MET: float = 1.0, 
    ):
        super().__init__(hist_array, phi_grid_points, phi_search_range, sigma_MET)

        self.sqrt_s = sqrt_s
        self.theta_search_range = theta_search_range * np.pi
        self.theta_grid_points = theta_grid_points
        self.E_tau = self.sqrt_s / 2.0
        self.P_tau_mag = np.sqrt(self.E_tau**2 - self.M_tau**2)

    def P_deltaR(self, delta_R: np.ndarray, p_tau: np.ndarray, is_tau_1: bool):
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

    def calculation(
            self,
            Etx: np.ndarray, Ety: np.ndarray,
            vis_1: vector.MomentumNumpy4D,
            vis_2: vector.MomentumNumpy4D,
            eventID: np.ndarray,
    ):
        num_events = len(vis_1.phi)

        phi_vals = np.linspace(vis_1.phi - self.phi_search_range, vis_1.phi + self.phi_search_range, self.phi_grid_points, axis=1)
        theta_vals = np.linspace(vis_1.theta - self.theta_search_range, vis_1.theta + self.theta_search_range, self.theta_grid_points, axis=1)

        phi_tau = phi_vals[:, :, None]
        theta_tau = theta_vals[:, None, :]
        phi_tau, theta_tau = np.broadcast_arrays(phi_tau, theta_tau)

        phi_tau = phi_tau.reshape(num_events, -1)     
        theta_tau = theta_tau.reshape(num_events, -1) 

        tau1_px = self.P_tau_mag * np.sin(theta_tau) * np.cos(phi_tau)
        tau1_py = self.P_tau_mag * np.sin(theta_tau) * np.sin(phi_tau)
        tau1_pz = self.P_tau_mag * np.cos(theta_tau)
        
        tau2_px = -tau1_px
        tau2_py = -tau1_py
        tau2_pz = -tau1_pz

        num_candidates = phi_tau.shape[1]
        vis_1_rep = vis_1.reshape(num_events, 1).repeat(num_candidates, axis=1)
        vis_2_rep = vis_2.reshape(num_events, 1).repeat(num_candidates, axis=1)

        nu1_px = tau1_px - vis_1_rep.px
        nu1_py = tau1_py - vis_1_rep.py
        nu1_pz = tau1_pz - vis_1_rep.pz
        nu1_E  = self.E_tau - vis_1_rep.E

        nu2_px = tau2_px - vis_2_rep.px
        nu2_py = tau2_py - vis_2_rep.py
        nu2_pz = tau2_pz - vis_2_rep.pz
        nu2_E  = self.E_tau - vis_2_rep.E

        nu1 = vector.arr({"px": nu1_px, "py": nu1_py, "pz": nu1_pz, "E": nu1_E})
        nu2 = vector.arr({"px": nu2_px, "py": nu2_py, "pz": nu2_pz, "E": nu2_E})

        m_mis1_sq = nu1.E**2 - nu1.p**2
        m_mis2_sq = nu2.E**2 - nu2.p**2
        valid_mass_mask = (m_mis1_sq >= 0) & (m_mis2_sq >= 0)

        tau1 = vector.arr({"px": tau1_px, "py": tau1_py, "pz": tau1_pz, "E": np.full_like(tau1_px, self.E_tau)})
        tau2 = vector.arr({"px": tau2_px, "py": tau2_py, "pz": tau2_pz, "E": np.full_like(tau2_px, self.E_tau)})

        L_kinematics = self.event_likelihood(vis_1_rep.deltaR(nu1), tau1.p, vis_2_rep.deltaR(nu2), tau2.p)

        L_ET_x = np.exp(-0.5 * ((np.repeat(Etx[:, None], num_candidates, axis=1) - nu1.px - nu2.px) ** 2) / self.sigma_ET ** 2)
        L_ET_y = np.exp(-0.5 * ((np.repeat(Ety[:, None], num_candidates, axis=1) - nu1.py - nu2.py) ** 2) / self.sigma_ET ** 2)

        L_phase_space_1 = np.where(m_mis1_sq > 0, m_mis1_sq * (self.M_tau**2 - m_mis1_sq)**2, 0)
        L_phase_space_2 = np.where(m_mis2_sq > 0, m_mis2_sq * (self.M_tau**2 - m_mis2_sq)**2, 0)
        L_ps_total = L_phase_space_1 * L_phase_space_2
        L_ps_total = L_ps_total / (np.max(L_ps_total, axis=1, keepdims=True) + 1e-10) 

        L_total_prob = np.where(valid_mass_mask, L_kinematics * L_ET_x * L_ET_y * L_ps_total, 0)
        L_total = np.where(L_total_prob > 0, L_total_prob, np.inf)
        L_events = np.where(np.isfinite(L_total), -np.log(L_total), np.inf)

        best_indices = np.argmin(L_events, axis=1)

        best_nu1 = np.take_along_axis(nu1, best_indices[:, None], axis=1).squeeze(1)
        best_nu2 = np.take_along_axis(nu2, best_indices[:, None], axis=1).squeeze(1)
        best_weight = np.take_along_axis(L_events, best_indices[:, None], axis=1).squeeze(1)
        
        best_weight_exp = np.where(np.isfinite(best_weight), best_weight, np.inf)
        best_weight_exp = np.exp(-best_weight_exp)

        return best_nu1, best_nu2, best_weight_exp, eventID

def get_safe_p4(p4_arr):
    return vector.zip({
        "px": ak.fill_none(p4_arr.px, 0.0), "py": ak.fill_none(p4_arr.py, 0.0),
        "pz": ak.fill_none(p4_arr.pz, 0.0), "E":  ak.fill_none(p4_arr.E,  0.0),
    })

def parse_args():
    parser = argparse.ArgumentParser(description="Run Quantum Information Analysis - LepLep (2D LEP Scan)")
    parser.add_argument("--sqrt_s", type=float, default=91.2, help="Center of Mass Energy in GeV")
    parser.add_argument("--phi_grid_points", type=int, default=50, help="Number of phi grid points")
    parser.add_argument("--theta_grid_points", type=int, default=50, help="Number of theta grid points")
    parser.add_argument("--phi_search_range", type=float, default=0.3 * np.pi, help="Phi search range")
    parser.add_argument("--theta_search_range", type=float, default=0.3, help="Theta search range")
    parser.add_argument("--num_workers", type=int, default=1, help="Number of parallel workers")
    parser.add_argument("--raw_file_path", type=str, required=True, help="Path to RAW Parquet data")
    parser.add_argument("--pdf_file_path", type=str, default="mmc_lep_rho_parameters.h5", help="Path to PDF HDF5 file")
    parser.add_argument("--output_file_path", type=str, default="./", help="Output directory")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    print(f"Loading RAW dataset from {args.raw_file_path}...")
    data = ak.from_parquet(args.raw_file_path)
    
    # ---------------------------------------------------------
    # 1. RE-DEFINE BASELINE TOPOLOGY FROM RAW ARRAYS
    # ---------------------------------------------------------
    print("Reconstructing kinematics and baseline mask...")
    cme = data["Event_cmEnergy"]
    p_beam = cme / 2.0

    p4 = vector.zip({
        "px": data["Part_fourMomentum_fCoordinates_fX"],
        "py": data["Part_fourMomentum_fCoordinates_fY"],
        "pz": data["Part_fourMomentum_fCoordinates_fZ"],
        "E":  data["Part_fourMomentum_fCoordinates_fT"],
    })
    thrust = vector.zip({"x": data["thrust_x"], "y": data["thrust_y"], "z": data["thrust_z"]})

    abs_costh = np.abs(p4.costheta)
    valid_parts = (data["Part_lock"] == 0) & (data["Part_isGood"] == 1) & (abs_costh < 0.732)
    is_charged = (data["Part_charge"] != 0) & valid_parts
    nprong = ak.sum(is_charged, axis=1)
    hemi = ak.where(p4.like(thrust).dot(thrust) > 0, 1, -1)

    pass_nprong = (nprong >= 2) & (nprong <= 6)
    
    mask_a = is_charged & (hemi == 1)
    mask_b = is_charged & (hemi == -1)
    idx_a = ak.argmax(ak.where(mask_a, p4.p, -1.0), axis=1)
    idx_b = ak.argmax(ak.where(mask_b, p4.p, -1.0), axis=1)
    
    local_idx = ak.local_index(p4)
    is_lead_a = (local_idx == idx_a) & mask_a
    is_lead_b = (local_idx == idx_b) & mask_b
    
    lead_a_p4 = ak.firsts(p4[is_lead_a])
    lead_b_p4 = ak.firsts(p4[is_lead_b])
    lead_a_valid = ak.sum(mask_a, axis=1) > 0
    lead_b_valid = ak.sum(mask_b, axis=1) > 0
    pass_leads = lead_a_valid & lead_b_valid

    safe_lead_a = get_safe_p4(lead_a_p4)
    safe_lead_b = get_safe_p4(lead_b_p4)

    cut_lead_a = (np.abs(safe_lead_a.costheta) > 0.035) & (np.abs(safe_lead_a.costheta) < 0.731)
    cut_lead_b = (np.abs(safe_lead_b.costheta) > 0.035) & (np.abs(safe_lead_b.costheta) < 0.731)
    pass_barrel = cut_lead_a | cut_lead_b

    t_idx = data["Trac_partIdx"]
    lead_a_z0 = ak.fill_none(ak.firsts(data["Trac_impParToVertexZ"][t_idx == idx_a]), 999.0)
    lead_a_d0 = ak.fill_none(ak.firsts(data["Trac_impParToVertexRPhi"][t_idx == idx_a]), 999.0)
    lead_b_z0 = ak.fill_none(ak.firsts(data["Trac_impParToVertexZ"][t_idx == idx_b]), 999.0)
    lead_b_d0 = ak.fill_none(ak.firsts(data["Trac_impParToVertexRPhi"][t_idx == idx_b]), 999.0)
    pass_vtx = (np.abs(lead_a_z0) < 4.5) & (np.abs(lead_b_z0) < 4.5) & ((np.abs(lead_a_d0) < 0.3) | (np.abs(lead_b_d0) < 0.3))

    hpc_E_name = "Part_hpcShowerEnergy"
    charged_E = ak.sum(p4.E * is_charged, axis=-1) + ak.sum(data[hpc_E_name] * (data["Part_charge"] == 0) * valid_parts, axis=-1)
    pass_charged_E = charged_E > (0.0875 * cme)

    missing_px = -ak.sum(p4.px * is_charged, axis=-1)
    missing_py = -ak.sum(p4.py * is_charged, axis=-1)
    missing_pt = np.sqrt(missing_px**2 + missing_py**2)
    pass_miss_pt = ((nprong == 2) & (missing_pt > 0.4)) | (nprong != 2)

    baseline_mask = pass_nprong & pass_leads & pass_barrel & pass_vtx & pass_charged_E & pass_miss_pt

    # ---------------------------------------------------------
    # 2. RE-DEFINE MUMU N-1 CUTS
    # ---------------------------------------------------------
    print("Applying specific mumu kinematics and hardware identification...")
    pass_1_vs_1 = (ak.sum(mask_a, axis=1) == 1) & (ak.sum(mask_b, axis=1) == 1)
    
    all_hpc_E = ak.where(valid_parts, data[hpc_E_name], 0.0)
    def get_cone_hpc_sum(center_p4, cand_p4, cand_E, cone_deg=30.0):
        d_angle = np.abs(ak.unflatten(center_p4, 1).deltaangle(cand_p4)) * (180.0 / np.pi)
        in_cone = d_angle < cone_deg
        return ak.sum(cand_E[in_cone], axis=1)

    e_rad_a = get_cone_hpc_sum(safe_lead_a, p4, all_hpc_E, 30.0)
    e_rad_b = get_cone_hpc_sum(safe_lead_b, p4, all_hpc_E, 30.0)
    val_Erad = np.sqrt(e_rad_a**2 + e_rad_b**2) / p_beam
    val_Prad = np.sqrt(safe_lead_a.p**2 + safe_lead_b.p**2) / p_beam
    pass_cut_erad = val_Erad < 0.8
    pass_cut_prad = val_Prad < 0.9

    muid_idx = data["Muid_partIdx"]
    lead_a_raw_muon_tag = ak.fill_none(ak.firsts(data["Muid_tag"][muid_idx == idx_a]), 0)
    lead_b_raw_muon_tag = ak.fill_none(ak.firsts(data["Muid_tag"][muid_idx == idx_b]), 0)
    pass_muid_strict = (lead_a_raw_muon_tag >= 7) & (lead_b_raw_muon_tag >= 7)
    
    lead_a_raw_muon_hits = ak.fill_none(ak.firsts(data["Muid_hitPattern"][is_lead_a]), 0)
    lead_b_raw_muon_hits = ak.fill_none(ak.firsts(data["Muid_hitPattern"][is_lead_b]), 0)
    pass_muon_hits = (lead_a_raw_muon_hits >= 2) & (lead_b_raw_muon_hits >= 2)
    pass_cut_official_muon = pass_muid_strict & pass_muon_hits

    lead_a_raw_hpc = ak.fill_none(ak.firsts(data[hpc_E_name][is_lead_a]), 0.0)
    lead_b_raw_hpc = ak.fill_none(ak.firsts(data[hpc_E_name][is_lead_b]), 0.0)
    pass_cut_mip = (lead_a_raw_hpc < 2.0) & (lead_b_raw_hpc < 2.0)

    pairs_iso = ak.cartesian({"A": p4[mask_a], "B": p4[mask_b]}, axis=1, nested=True)
    angle_iso = np.abs(pairs_iso.A.deltaangle(pairs_iso.B)) * 180.0 / np.pi
    min_angle_between_charged = ak.fill_none(ak.min(ak.min(angle_iso, axis=2), axis=1), -1.0)
    pass_cut_iso = ((nprong == 2) & (min_angle_between_charged < 179.5)) | (nprong != 2)
    pass_cut_isolation = (min_angle_between_charged > 170.0)

    # Require PDG ID of Muon (13) on both leading tracks
    lead_a_pdgId = ak.fill_none(ak.firsts(data["Part_pdgId"][is_lead_a]), 0)
    lead_b_pdgId = ak.fill_none(ak.firsts(data["Part_pdgId"][is_lead_b]), 0)
    #pass_pdg = (np.abs(lead_a_pdgId) == 13) & (np.abs(lead_b_pdgId) == 13)

    # ---------------------------------------------------------
    # 3. COMBINE EVERYTHING & RUN MMC
    # ---------------------------------------------------------
    final_mask = (
        baseline_mask &
        pass_1_vs_1 &
        pass_cut_official_muon &
        pass_cut_mip &
        pass_cut_iso &
        pass_cut_isolation &
        pass_cut_erad &
        pass_cut_prad 
    )

    vis1 = safe_lead_a[final_mask]
    vis2 = safe_lead_b[final_mask]
    
    met = vector.arr({
        "px": missing_px[final_mask],
        "py": missing_py[final_mask]
    })
    
    eventID = data["Event_evtNumber"][final_mask].to_numpy()

    test_num = min(5000, len(vis1))
    vis1 = vis1[:test_num]
    vis2 = vis2[:test_num]
    met = met[:test_num]
    eventID = eventID[:test_num]
    
    print(f"Total pure mumu events passing cuts: {len(vis1)}.")
    if len(vis1) == 0:
        print("❌ Error: 0 events passed the final mask! Exiting.")
        exit()

    # ---------------------------------------------------------
    # NEW: CONVERT AWKWARD ARRAYS TO PURE NUMPY VECTORS
    # ---------------------------------------------------------
    vis1_np = vector.arr({
        "px": ak.to_numpy(vis1.px),
        "py": ak.to_numpy(vis1.py),
        "pz": ak.to_numpy(vis1.pz),
        "E":  ak.to_numpy(vis1.E)
    })
    
    vis2_np = vector.arr({
        "px": ak.to_numpy(vis2.px),
        "py": ak.to_numpy(vis2.py),
        "pz": ak.to_numpy(vis2.pz),
        "E":  ak.to_numpy(vis2.E)
    })

    func_dict_path = Path(__file__).parent / args.pdf_file_path
    print(f"Loading PDF parameters from {func_dict_path}...")
    
    hist_array_lep = {}
    with h5py.File(func_dict_path, "r") as f:
        lep_group = f["lep"]
        for key in lep_group.keys():
            hist_array_lep[key] = lep_group[key][:]

    mmc = MMCLepLepLEP2D(
        hist_array=hist_array_lep,
        sqrt_s=args.sqrt_s,
        phi_grid_points=args.phi_grid_points,
        theta_grid_points=args.theta_grid_points,
        phi_search_range=args.phi_search_range,
        theta_search_range=args.theta_search_range,
        sigma_MET=1.0 
    )

    print(f"Running highly-optimized 2D neutrino prediction for mumu channel...")
    start_time = time.time()
    
    # Pass the NumPy-converted met vectors directly into the calculation!
    nu1, nu2, weight, event_id = parallel_calculation(
        mmc, ak.to_numpy(met.px), ak.to_numpy(met.py), vis1_np, vis2_np,
        num_workers=args.num_workers, eventID=eventID
    )

    print("✅ Completed parallel processing with time elapsed: {:.2f}s".format(time.time() - start_time))

    output_path = Path(args.output_file_path) / "mmc_mumu_2d.pkl"
    with open(output_path, "wb") as f:
        pickle.dump({
            "nu_p": nu1,
            "nu_m": nu2,
            "NLL": weight,
            "EventID": event_id
        }, f)
    print(f"Results successfully saved to {output_path}")