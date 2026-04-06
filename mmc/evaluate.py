#!/usr/bin/env python3
"""
Evaluate MMC neutrino reconstruction performance
Compares reconstructed neutrino 4-momenta (from .pkl) to Target truth 4-momenta (from .parquet)
Target Truth = Generator Tau - Reconstructed Visible Track
"""
import pickle
import numpy as np
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
import vector
import awkward as ak
import os

vector.register_awkward()

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def plot_y_vs_x(x, y, ax, band='68'):
    """Plot y vs x with percentile bands"""
    sorted_idx = np.argsort(x)
    x_sorted = x[sorted_idx]
    y_sorted = y[sorted_idx]
    
    n_bins = 20
    x_bins = np.linspace(np.min(x), np.max(x), n_bins + 1)
    
    x_centers, y_means, y_lower, y_upper = [], [], [], []
    
    for i in range(len(x_bins) - 1):
        mask = (x_sorted >= x_bins[i]) & (x_sorted < x_bins[i+1])
        if np.sum(mask) > 0:
            x_centers.append((x_bins[i] + x_bins[i+1]) / 2)
            y_vals = y_sorted[mask]
            y_means.append(np.mean(y_vals))
            
            if band == '68':
                y_lower.append(np.percentile(y_vals, 16))
                y_upper.append(np.percentile(y_vals, 84))
            elif band == '95':
                y_lower.append(np.percentile(y_vals, 2.5))
                y_upper.append(np.percentile(y_vals, 97.5))
    
    x_centers, y_means = np.array(x_centers), np.array(y_means)
    y_lower, y_upper = np.array(y_lower), np.array(y_upper)
    
    ax.plot(x_centers, y_means, 'b-', linewidth=2, label='Mean')
    ax.fill_between(x_centers, y_lower, y_upper, alpha=0.3, label=f'{band}% band')
    ax.axhline(0, color='r', linestyle='--', linewidth=1)
    ax.grid(True, alpha=0.3)
    ax.legend()

# ==============================================================================
# EVALUATION CLASS
# ==============================================================================

class MMCReconstruction:
    def __init__(self, pkl_file, parquet_file, dl_name="mumu"):
        self.dl_name = dl_name
        self.pkl_file = Path(pkl_file)
        self.parquet_file = Path(parquet_file)
        self.cme = 91.2
        
        print(f"Loading MMC pkl from {self.pkl_file}...")
        with open(pkl_file, 'rb') as f:
            mmc = pickle.load(f)
        
        # Handle both 'EventID' and 'evtNumber' keys (updated to use evtNumber)
        self.event_ids = mmc.get('evtNumber') if 'evtNumber' in mmc else mmc.get('EventID')
        self.nu_p_reco = mmc['nu_p']  # positive tau neutrino
        self.nu_m_reco = mmc['nu_m']  # negative tau neutrino
        
        print(f"Loading parquet from {self.parquet_file}...")
        self.data = ak.from_parquet(parquet_file)
        
        self._match_events()
        self._extract_kinematics()
    
    def _match_events(self):
        """Match MMC events with parquet events by evtNumber (globally unique identifier)"""
        parquet_ids = self.data['evtNumber'].to_numpy()
        
        # Create a list of (parquet_idx, event_id) for fast lookup
        # Since evtNumber should be globally unique, we can use a dictionary
        id_to_pq_indices = {}
        for idx, event_id in enumerate(parquet_ids):
            if event_id not in id_to_pq_indices:
                id_to_pq_indices[event_id] = []
            id_to_pq_indices[event_id].append(idx)
        
        # Match MMC events to parquet using evtNumber
        # If an event_id has multiple occurrences in parquet, use all of them in order
        matched_pairs = []
        for mmc_idx, mmc_id in enumerate(self.event_ids):
            if mmc_id in id_to_pq_indices:
                # Get all parquet indices for this event_id
                pq_idx_list = id_to_pq_indices[mmc_id]
                # For now, use the first occurrence
                # (This assumes pkl and parquet have events in compatible order)
                pq_idx = pq_idx_list[0]
                matched_pairs.append((mmc_idx, pq_idx))
                
        print(f"✅ Matched {len(matched_pairs)}/{len(self.event_ids)} events")
        
        # Store indices and matched data - maintain order by mmc_idx
        self.mmc_indices = np.array([x[0] for x in matched_pairs])
        pq_indices = np.array([x[1] for x in matched_pairs])
        
        # Reorder both arrays to be in the same order
        sort_order = np.argsort(self.mmc_indices)
        self.mmc_indices = self.mmc_indices[sort_order]
        pq_indices = pq_indices[sort_order]
        
        self.matched_data = self.data[pq_indices]

    def _extract_kinematics(self):
        """Extract kinematics using the Mixed Truth definition: GenTau - RecoVis"""
        
        # 1. RECO VISIBLE (Sort Lead A/B by charge to match tau+/-)
        lead_a = vector.zip({
            "px": self.matched_data["LeadA_px"], "py": self.matched_data["LeadA_py"],
            "pz": self.matched_data["LeadA_pz"], "E": self.matched_data["LeadA_E"]
        })
        lead_b = vector.zip({
            "px": self.matched_data["LeadB_px"], "py": self.matched_data["LeadB_py"],
            "pz": self.matched_data["LeadB_pz"], "E": self.matched_data["LeadB_E"]
        })
        charge_a = self.matched_data["LeadA_charge"]

        self.reco_vis_plus = ak.where(charge_a > 0, lead_a, lead_b)
        self.reco_vis_minus = ak.where(charge_a < 0, lead_a, lead_b)

        # 2. MIXED TARGET NEUTRINOS (GenTau - RecoMuon)
        self.truth_nu_minus = vector.zip({
            "px": self.matched_data["GenTauMinus_px"] - self.reco_vis_minus.px,
            "py": self.matched_data["GenTauMinus_py"] - self.reco_vis_minus.py,
            "pz": self.matched_data["GenTauMinus_pz"] - self.reco_vis_minus.pz,
            "E":  self.matched_data["GenTauMinus_E"]  - self.reco_vis_minus.E,
        })
        
        self.truth_nu_plus = vector.zip({
            "px": self.matched_data["GenTauPlus_px"] - self.reco_vis_plus.px,
            "py": self.matched_data["GenTauPlus_py"] - self.reco_vis_plus.py,
            "pz": self.matched_data["GenTauPlus_pz"] - self.reco_vis_plus.pz,
            "E":  self.matched_data["GenTauPlus_E"]  - self.reco_vis_plus.E,
        })

        # 3. RECO NEUTRINO KINEMATICS (From MMC Pickle)
        self.reco_nu_plus = vector.zip({
            "px": np.array([self.nu_p_reco[i].px for i in self.mmc_indices]),
            "py": np.array([self.nu_p_reco[i].py for i in self.mmc_indices]),
            "pz": np.array([self.nu_p_reco[i].pz for i in self.mmc_indices]),
            "E":  np.array([self.nu_p_reco[i].E  for i in self.mmc_indices])
        })
        self.reco_nu_minus = vector.zip({
            "px": np.array([self.nu_m_reco[i].px for i in self.mmc_indices]),
            "py": np.array([self.nu_m_reco[i].py for i in self.mmc_indices]),
            "pz": np.array([self.nu_m_reco[i].pz for i in self.mmc_indices]),
            "E":  np.array([self.nu_m_reco[i].E  for i in self.mmc_indices])
        })


    def compute_statistics(self, tolerance=0.1):
        """
        計算有多少事件幾乎在線上，以及有多少事件在圖上
        
        tolerance: 誤差容忍度 (GeV)，用於判斷是否"在線上"
        """
        print("\n" + "="*70)
        print("RECONSTRUCTION QUALITY STATISTICS")
        print("="*70)
        
        # 總事件數
        total_events = len(self.mmc_indices)
        print(f"\n📊 Total events loaded: {total_events}")
        
        # 對於所有四個動能變量
        variables = ['px', 'py', 'pz', 'E']
        stats = {}
        
        for var in variables:
            truth_nu_minus = ak.to_numpy(getattr(self.truth_nu_minus, var))
            reco_nu_minus = ak.to_numpy(getattr(self.reco_nu_minus, var))
            delta_nu_minus = reco_nu_minus - truth_nu_minus
            
            truth_nu_plus = ak.to_numpy(getattr(self.truth_nu_plus, var))
            reco_nu_plus = ak.to_numpy(getattr(self.reco_nu_plus, var))
            delta_nu_plus = reco_nu_plus - truth_nu_plus
            
            # 判斷是否在線上（誤差 < tolerance）
            on_line_minus = np.abs(delta_nu_minus) < tolerance
            on_line_plus = np.abs(delta_nu_plus) < tolerance
            
            # 同時滿足兩個 tau 的條件
            on_line = on_line_minus & on_line_plus
            
            count_on_line = np.sum(on_line)
            pct_on_line = 100.0 * count_on_line / total_events
            
            stats[var] = {
                'count': count_on_line,
                'percent': pct_on_line,
                'error_minus': delta_nu_minus,
                'error_plus': delta_nu_plus,
                'on_line': on_line
            }
            
            print(f"\n🎯 {var.upper()} variable (tolerance = ±{tolerance} GeV):")
            print(f"   Events nearly on line: {count_on_line:6d} / {total_events:6d} ({pct_on_line:6.2f}%)")
            print(f"   Mean error (Nu-):      {np.mean(delta_nu_minus):+.4f} GeV")
            print(f"   Mean error (Nu+):      {np.mean(delta_nu_plus):+.4f} GeV")
            print(f"   RMS error (Nu-):       {np.std(delta_nu_minus):.4f} GeV")
            print(f"   RMS error (Nu+):       {np.std(delta_nu_plus):.4f} GeV")
        
        # 對於所有變量都在線上的事件
        all_on_line = np.ones(total_events, dtype=bool)
        for var in variables:
            all_on_line &= stats[var]['on_line']
        
        count_all_on_line = np.sum(all_on_line)
        pct_all_on_line = 100.0 * count_all_on_line / total_events
        
        print(f"\n✅ Events with ALL variables on line (±{tolerance} GeV):")
        print(f"   {count_all_on_line:6d} / {total_events:6d} ({pct_all_on_line:6.2f}%)")
        
        # 檢查事件是否在圖上（不是 NaN 或 Inf）
        events_on_plot = np.ones(total_events, dtype=bool)
        for var in variables:
            truth_minus = ak.to_numpy(getattr(self.truth_nu_minus, var))
            reco_minus = ak.to_numpy(getattr(self.reco_nu_minus, var))
            truth_plus = ak.to_numpy(getattr(self.truth_nu_plus, var))
            reco_plus = ak.to_numpy(getattr(self.reco_nu_plus, var))
            
            events_on_plot &= np.isfinite(truth_minus) & np.isfinite(reco_minus)
            events_on_plot &= np.isfinite(truth_plus) & np.isfinite(reco_plus)
        
        count_on_plot = np.sum(events_on_plot)
        pct_on_plot = 100.0 * count_on_plot / total_events
        
        print(f"\n📈 Events on plot (all values finite):")
        print(f"   {count_on_plot:6d} / {total_events:6d} ({pct_on_plot:6.2f}%)")
        
        # 不同容忍度的掃描
        print(f"\n📉 Events on line vs. tolerance threshold:")
        tolerances = [0.05, 0.1, 0.2, 0.5, 1.0]
        for tol in tolerances:
            all_on_line_tol = np.ones(total_events, dtype=bool)
            for var in variables:
                truth_nu_minus = ak.to_numpy(getattr(self.truth_nu_minus, var))
                reco_nu_minus = ak.to_numpy(getattr(self.reco_nu_minus, var))
                delta_nu_minus = reco_nu_minus - truth_nu_minus
                
                truth_nu_plus = ak.to_numpy(getattr(self.truth_nu_plus, var))
                reco_nu_plus = ak.to_numpy(getattr(self.reco_nu_plus, var))
                delta_nu_plus = reco_nu_plus - truth_nu_plus
                
                on_line_minus = np.abs(delta_nu_minus) < tol
                on_line_plus = np.abs(delta_nu_plus) < tol
                all_on_line_tol &= (on_line_minus & on_line_plus)
            
            count_tol = np.sum(all_on_line_tol)
            pct_tol = 100.0 * count_tol / total_events
            print(f"   ±{tol:.2f} GeV: {count_tol:6d} events ({pct_tol:6.2f}%)")
        
        print("\n" + "="*70)
        
        return stats


    def evaluate(self, output_dir="./"):
        """Generate and save all plots requested"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        fig_scatter, axes_scatter = plt.subplots(4, 2, figsize=(12, 20), dpi=300)
        fig_diff, axes_diff = plt.subplots(4, 2, figsize=(12, 20), dpi=300)
        fig_diff_rel, axes_diff_rel = plt.subplots(4, 2, figsize=(12, 20), dpi=300)
        fig_dist, axes_dist = plt.subplots(4, 2, figsize=(12, 20), dpi=300)

        for i, var in enumerate(['px', 'py', 'pz', 'E']):
            plot_range = [-self.cme/2, self.cme/2]
            if var == 'E':
                plot_range = [0, self.cme/2]
            
            # ==========================================
            # COLUMN 0: NEUTRINO (Tau-)
            # ==========================================
            truth_ary = ak.to_numpy(getattr(self.truth_nu_minus, var))
            reco_ary = ak.to_numpy(getattr(self.reco_nu_minus, var))
            delta_ary = reco_ary - truth_ary
            rel_err_ary = delta_ary / (np.where(truth_ary == 0, 1e-6, truth_ary))

            # --- 2D HISTOGRAM ---
            ax_nu = axes_scatter[i, 0]
            h_nu = ax_nu.hist2d(truth_ary, reco_ary, bins=80, range=[plot_range, plot_range], cmap='viridis', cmin=1)
            fig_scatter.colorbar(h_nu[3], ax=ax_nu, label='Number of Events')
            
            # Plot ideal line
            ax_nu.plot(plot_range, plot_range, 'r--', linewidth=2, label='Ideal')
            
            # Add error bands (±1 GeV)
            error_band = 1.0
            upper_band = np.array(plot_range) + error_band
            lower_band = np.array(plot_range) - error_band
            ax_nu.plot(plot_range, upper_band, 'b--', linewidth=1, alpha=0.5, label=f'±{error_band} GeV')
            ax_nu.plot(plot_range, lower_band, 'b--', linewidth=1, alpha=0.5)
            ax_nu.fill_between(plot_range, lower_band, upper_band, alpha=0.1, color='blue')
            
            # Calculate events within error band relative to total events
            within_band_nu = np.sum(np.abs(reco_ary - truth_ary) < error_band)
            total_events = len(truth_ary)
            pct_within_nu = 100.0 * within_band_nu / total_events
            
            ax_nu.set_xlabel(f'Target Nu- {var} (GeV)')
            ax_nu.set_ylabel(f'Reco Nu- {var} (GeV)')
            ax_nu.set_title(f'Nu- {var} Recon. ({self.dl_name})\nEvents within ±{error_band}GeV: {within_band_nu}/{total_events} ({pct_within_nu:.1f}%)')
            ax_nu.legend()

            # Diff
            ax_diff = axes_diff[i, 0]
            plot_y_vs_x(x=truth_ary, y=delta_ary, ax=ax_diff, band='68')
            ax_diff.set_xlabel(f'Target Nu- {var} [GeV]')
            ax_diff.set_ylabel('Reco Error [GeV]')
            ax_diff.set_title(f'Nu- {var} Error ({self.dl_name})')
            ax_diff.set_ylim(-3, 3)

            # Rel Diff
            ax_rel = axes_diff_rel[i, 0]
            plot_y_vs_x(x=truth_ary, y=rel_err_ary, ax=ax_rel, band='68')
            ax_rel.set_xlabel(f'Target Nu- {var} [GeV]')
            ax_rel.set_ylabel('Relative Error')
            ax_rel.set_title(f'Nu- {var} Rel. Error ({self.dl_name})')
            ax_rel.set_ylim(-0.3, 0.3)

            # Dist
            ax_dist = axes_dist[i, 0]
            ax_dist.hist(truth_ary, bins=30, range=plot_range, label='Target (GenTau - RecoVis)', density=True, histtype='step', linewidth=2)
            ax_dist.hist(reco_ary, bins=30, range=plot_range, label='Reco', density=True, histtype='step', linewidth=2)
            ax_dist.set_xlabel(f'Nu- {var} (GeV)')
            ax_dist.set_ylabel('Normalized')
            ax_dist.legend()

            # ==========================================
            # COLUMN 1: ANTI-NEUTRINO (Tau+)
            # ==========================================
            truth_ary_anti = ak.to_numpy(getattr(self.truth_nu_plus, var))
            reco_ary_anti = ak.to_numpy(getattr(self.reco_nu_plus, var))
            delta_ary_anti = reco_ary_anti - truth_ary_anti
            rel_err_ary_anti = delta_ary_anti / (np.where(truth_ary_anti == 0, 1e-6, truth_ary_anti))

            # --- 2D HISTOGRAM ---
            ax_anti = axes_scatter[i, 1]
            h_anti = ax_anti.hist2d(truth_ary_anti, reco_ary_anti, bins=80, range=[plot_range, plot_range], cmap='viridis', cmin=1)
            fig_scatter.colorbar(h_anti[3], ax=ax_anti, label='Number of Events')
            
            # Plot ideal line
            ax_anti.plot(plot_range, plot_range, 'r--', linewidth=2, label='Ideal')
            
            # Add error bands (±1 GeV)
            error_band = 1.0
            upper_band = np.array(plot_range) + error_band
            lower_band = np.array(plot_range) - error_band
            ax_anti.plot(plot_range, upper_band, 'b--', linewidth=1, alpha=0.5, label=f'±{error_band} GeV')
            ax_anti.plot(plot_range, lower_band, 'b--', linewidth=1, alpha=0.5)
            ax_anti.fill_between(plot_range, lower_band, upper_band, alpha=0.1, color='blue')
            
            # Calculate events within error band relative to total events
            within_band_anti = np.sum(np.abs(reco_ary_anti - truth_ary_anti) < error_band)
            total_events_anti = len(truth_ary_anti)
            pct_within_anti = 100.0 * within_band_anti / total_events_anti
            
            ax_anti.set_xlabel(f'Target Anti-Nu+ {var} (GeV)')
            ax_anti.set_ylabel(f'Reco Anti-Nu+ {var} (GeV)')
            ax_anti.set_title(f'Anti-Nu+ {var} Recon. ({self.dl_name})\nEvents within ±{error_band}GeV: {within_band_anti}/{total_events_anti} ({pct_within_anti:.1f}%)')
            ax_anti.legend()

            # Diff
            ax_diff_anti = axes_diff[i, 1]
            plot_y_vs_x(x=truth_ary_anti, y=delta_ary_anti, ax=ax_diff_anti, band='68')
            ax_diff_anti.set_xlabel(f'Target Anti-Nu+ {var} [GeV]')
            ax_diff_anti.set_ylabel('Reco Error [GeV]')
            ax_diff_anti.set_title(f'Anti-Nu+ {var} Error ({self.dl_name})')
            ax_diff_anti.set_ylim(-3, 3)

            # Rel Diff
            ax_rel_anti = axes_diff_rel[i, 1]
            plot_y_vs_x(x=truth_ary_anti, y=rel_err_ary_anti, ax=ax_rel_anti, band='68')
            ax_rel_anti.set_xlabel(f'Target Anti-Nu+ {var} [GeV]')
            ax_rel_anti.set_ylabel('Relative Error')
            ax_rel_anti.set_title(f'Anti-Nu+ {var} Rel. Error ({self.dl_name})')
            ax_rel_anti.set_ylim(-0.3, 0.3)

            # Dist
            ax_dist_anti = axes_dist[i, 1]
            ax_dist_anti.hist(truth_ary_anti, bins=30, range=plot_range, label='Target (GenTau - RecoVis)', density=True, histtype='step', linewidth=2)
            ax_dist_anti.hist(reco_ary_anti, bins=30, range=plot_range, label='Reco', density=True, histtype='step', linewidth=2)
            ax_dist_anti.set_xlabel(f'Anti-Nu+ {var} (GeV)')
            ax_dist_anti.set_ylabel('Normalized')
            ax_dist_anti.legend()

        fig_scatter.tight_layout()
        fig_scatter.savefig(output_dir / f"{self.dl_name}_neutrino_reconstruction_scatter_final1.png")
        plt.close(fig_scatter)
        
        fig_diff.tight_layout()
        fig_diff.savefig(output_dir / f"{self.dl_name}_neutrino_reconstruction_difference_final1.png")
        plt.close(fig_diff)
        
        fig_diff_rel.tight_layout()
        fig_diff_rel.savefig(output_dir / f"{self.dl_name}_neutrino_reconstruction_relative_difference_final1.png")
        plt.close(fig_diff_rel)
        
        fig_dist.tight_layout()
        fig_dist.savefig(output_dir / f"{self.dl_name}_neutrino_reconstruction_distribution_final1.png")
        plt.close(fig_dist)

        # ==========================================
        # DELTA R PLOTS
        # ==========================================
        # 1. dR between reconstructed tau+ and tau-
        tau_plus_reco = self.reco_vis_plus + self.reco_nu_plus
        tau_minus_reco = self.reco_vis_minus + self.reco_nu_minus
        dr_tau_tau = tau_plus_reco.deltaR(tau_minus_reco)
        
        fig, ax = plt.subplots(dpi=300)
        ax.hist(ak.to_numpy(dr_tau_tau), bins=50, range=(0, 5), histtype='step', density=True)
        ax.set_xlabel('Delta R between Reconstructed Tau+ and Tau-')
        ax.set_ylabel('Normalized Counts')
        ax.set_title(f'Delta R Distribution ({self.dl_name})')
        fig.tight_layout()
        fig.savefig(output_dir / f'{self.dl_name}_deltaR_tau_tau_final1.png')
        plt.close(fig)

        # 2. dR between reconstructed neutrino and visible tau
        dr_mis_vis_minus = self.reco_nu_minus.deltaR(self.reco_vis_minus)
        dr_mis_vis_plus = self.reco_nu_plus.deltaR(self.reco_vis_plus)
        
        fig, ax = plt.subplots(dpi=300)
        bins = np.linspace(0, 0.5, 101)
        ax.hist(ak.to_numpy(dr_mis_vis_minus), bins=bins, histtype='step', density=True, label='Nu- vs Vis-')
        ax.hist(ak.to_numpy(dr_mis_vis_plus), bins=bins, histtype='step', density=True, label='Anti-Nu+ vs Vis+')
        ax.set_xlabel('Delta R between Reco Neutrino and Visible Track')
        ax.set_ylabel('Normalized Counts')
        ax.set_title(f'Delta R Distribution ({self.dl_name})')
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f'{self.dl_name}_deltaR_reco_nu_vis_final1.png')
        plt.close(fig)

        print(f"✅ All evaluation plots successfully saved to {output_dir}")

# ==============================================================================
# MAIN
# ==============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate MMC neutrino reconstruction')
    parser.add_argument('--pkl', required=True, help='Path to MMC pickle file')
    parser.add_argument('--parquet', required=True, help='Path to parquet file')
    parser.add_argument('--name', default='mumu', help='Name prefix for plots')
    parser.add_argument('--output', default='./', help='Output directory')
    
    args = parser.parse_args()
    
    evaluator = MMCReconstruction(args.pkl, args.parquet, args.name)
    evaluator.compute_statistics(tolerance=0.1)
    evaluator.evaluate(args.output)