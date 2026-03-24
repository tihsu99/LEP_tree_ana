#!/usr/bin/env python3
"""
Compare MMC predictions with truth level neutrino information
This script:
1. Loads MMC predictions (nu_p and nu_m)
2. Matches them with original parquet data by event ID
3. Collects truth level neutrinos and sums them
4. Compares predictions with truth and creates diagnostic plots
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
import vector
import awkward as ak

vector.register_awkward()

class MMCTruthComparison:
    def __init__(self, pkl_file, parquet_file):
        """
        Initialize comparison object
        
        Args:
            pkl_file: Path to MMC results pkl file
            parquet_file: Path to original parquet file with truth info
        """
        self.pkl_file = pkl_file
        self.parquet_file = parquet_file
        
        # Load MMC results
        with open(pkl_file, 'rb') as f:
            self.mmc_results = pickle.load(f)
        
        self.eventID = self.mmc_results['EventID']
        self.nu_p_pred = self.mmc_results['nu_p']  # 中微子預測
        self.nu_m_pred = self.mmc_results['nu_m']  # 反中微子預測
        self.NLL = self.mmc_results['NLL']         # 負對數似然
        
        print(f"✅ Loaded MMC results with {len(self.eventID)} events")
        
        # Load original data
        self.parquet_data = ak.from_parquet(parquet_file)
        print(f"✅ Loaded parquet data with {len(self.parquet_data)} events")
        
        # Match events
        self.match_events()
    
    def match_events(self):
        """Match MMC results with original parquet data by event ID"""
        
        parquet_evt_ids = self.parquet_data['Event_evtNumber'].to_numpy()
        
        # Create mapping from parquet event ID to index
        parquet_idx_map = {evt_id: idx for idx, evt_id in enumerate(parquet_evt_ids)}
        
        # Find which MMC events have matching parquet entries
        self.matched_mmc_indices = []
        self.matched_parquet_indices = []
        
        for mmc_idx, mmc_evt_id in enumerate(self.eventID):
            if mmc_evt_id in parquet_idx_map:
                parquet_idx = parquet_idx_map[mmc_evt_id]
                self.matched_mmc_indices.append(mmc_idx)
                self.matched_parquet_indices.append(parquet_idx)
        
        print(f"✅ Matched {len(self.matched_mmc_indices)} events between MMC and parquet")
        
        if len(self.matched_mmc_indices) == 0:
            print("❌ Error: No events matched!")
            exit(1)
    
    def collect_truth_neutrinos(self):
        """
        Collect ALL gen-level neutrinos from GenPart
        Sum all neutrinos (pdgId in [12, -12, 14, -14, 16, -16])
        This includes tau-flavor AND mu-flavor neutrinos from leptonic tau decays
        """
        
        # Extract truth information for matched events
        matched_indices = np.array(self.matched_parquet_indices)
        
        # Extract GenPart for matched events
        genpart_pdgid = self.parquet_data['GenPart_pdgId'][matched_indices]
        genpart_E = self.parquet_data['GenPart_vector_fCoordinates_fT'][matched_indices]
        genpart_px = self.parquet_data['GenPart_vector_fCoordinates_fX'][matched_indices]
        genpart_py = self.parquet_data['GenPart_vector_fCoordinates_fY'][matched_indices]
        genpart_pz = self.parquet_data['GenPart_vector_fCoordinates_fZ'][matched_indices]
        
        # Neutrino pdgIds: electron (12), muon (14), tau (16) + antiparticles
        neutrino_pdgids = [12, -12, 14, -14, 16, -16]
        
        # Create mask for neutrinos
        mask_neutrinos = ak.zeros_like(genpart_pdgid, dtype=bool)
        for pid in neutrino_pdgids:
            mask_neutrinos = mask_neutrinos | (genpart_pdgid == pid)
        
        # Filter to get only neutrinos
        neutrino_E = genpart_E[mask_neutrinos]
        neutrino_px = genpart_px[mask_neutrinos]
        neutrino_py = genpart_py[mask_neutrinos]
        neutrino_pz = genpart_pz[mask_neutrinos]
        
        # Sum neutrinos per event
        truth_nu_E = ak.sum(neutrino_E, axis=1).to_numpy()
        truth_nu_px = ak.sum(neutrino_px, axis=1).to_numpy()
        truth_nu_py = ak.sum(neutrino_py, axis=1).to_numpy()
        truth_nu_pz = ak.sum(neutrino_pz, axis=1).to_numpy()
        
        print(f"\n✅ Collected ALL gen-level neutrinos from GenPart")
        print(f"   Total E: mean={np.mean(truth_nu_E):.2f} ± {np.std(truth_nu_E):.2f} GeV")
        print(f"   Total Px: mean={np.mean(truth_nu_px):.2f} ± {np.std(truth_nu_px):.2f} GeV")
        print(f"   Total Py: mean={np.mean(truth_nu_py):.2f} ± {np.std(truth_nu_py):.2f} GeV")
        print(f"   Total Pz: mean={np.mean(truth_nu_pz):.2f} ± {np.std(truth_nu_pz):.2f} GeV")
        
        return {
            'E': truth_nu_E,
            'px': truth_nu_px,
            'py': truth_nu_py,
            'pz': truth_nu_pz,
        }
    
    def extract_mmc_predictions(self):
        """Extract MMC predictions for matched events"""
        
        matched_indices = np.array(self.matched_mmc_indices)
        
        pred_E = np.array([self.nu_p_pred[i].E + self.nu_m_pred[i].E for i in matched_indices])
        pred_px = np.array([self.nu_p_pred[i].px + self.nu_m_pred[i].px for i in matched_indices])
        pred_py = np.array([self.nu_p_pred[i].py + self.nu_m_pred[i].py for i in matched_indices])
        pred_pz = np.array([self.nu_p_pred[i].pz + self.nu_m_pred[i].pz for i in matched_indices])
        
        print(f"\n✅ Extracted MMC predictions for matched events")
        print(f"   Total E: mean={np.mean(pred_E):.2f} ± {np.std(pred_E):.2f} GeV")
        print(f"   Total Px: mean={np.mean(pred_px):.2f} ± {np.std(pred_px):.2f} GeV")
        print(f"   Total Py: mean={np.mean(pred_py):.2f} ± {np.std(pred_py):.2f} GeV")
        print(f"   Total Pz: mean={np.mean(pred_pz):.2f} ± {np.std(pred_pz):.2f} GeV")
        
        return {
            'E': pred_E,
            'px': pred_px,
            'py': pred_py,
            'pz': pred_pz,
        }
    
    def compute_resolution(self, truth, pred):
        """
        Compute resolution metrics
        
        Args:
            truth: Truth values
            pred: Predicted values
        
        Returns:
            Dictionary with resolution metrics
        """
        
        diff = pred - truth
        rel_diff = (pred - truth) / np.where(np.abs(truth) > 0.1, truth, 1)
        
        return {
            'diff': diff,
            'rel_diff': rel_diff,
            'mean_diff': np.mean(diff),
            'std_diff': np.std(diff),
            'mean_rel_diff': np.mean(rel_diff),
            'std_rel_diff': np.std(rel_diff),
            'rms': np.sqrt(np.mean(diff**2)),
        }
    
    def analyze_comparison(self):
        """Perform detailed comparison analysis"""
        
        print("\n" + "=" * 100)
        print("MMC PREDICTION vs ALL GEN-LEVEL NEUTRINOS COMPARISON")
        print("=" * 100)
        
        # Collect truth and predictions
        truth = self.collect_truth_neutrinos()
        pred = self.extract_mmc_predictions()
        
        # Compute resolutions
        print("\n" + "-" * 100)
        print("RESOLUTION ANALYSIS")
        print("-" * 100)
        
        res_E = self.compute_resolution(truth['E'], pred['E'])
        res_px = self.compute_resolution(truth['px'], pred['px'])
        res_py = self.compute_resolution(truth['py'], pred['py'])
        res_pz = self.compute_resolution(truth['pz'], pred['pz'])
        
        print("\n📊 Energy Resolution:")
        print(f"  Mean difference: {res_E['mean_diff']:.2f} ± {res_E['std_diff']:.2f} GeV")
        print(f"  RMS:             {res_E['rms']:.2f} GeV")
        print(f"  Relative:        {res_E['mean_rel_diff']*100:.1f}% ± {res_E['std_rel_diff']*100:.1f}%")
        
        print("\n📊 Px Resolution:")
        print(f"  Mean difference: {res_px['mean_diff']:.2f} ± {res_px['std_diff']:.2f} GeV")
        print(f"  RMS:             {res_px['rms']:.2f} GeV")
        
        print("\n📊 Py Resolution:")
        print(f"  Mean difference: {res_py['mean_diff']:.2f} ± {res_py['std_diff']:.2f} GeV")
        print(f"  RMS:             {res_py['rms']:.2f} GeV")
        
        print("\n📊 Pz Resolution:")
        print(f"  Mean difference: {res_pz['mean_diff']:.2f} ± {res_pz['std_diff']:.2f} GeV")
        print(f"  RMS:             {res_pz['rms']:.2f} GeV")
        
        # Compute Pt
        truth_pt = np.sqrt(truth['px']**2 + truth['py']**2)
        pred_pt = np.sqrt(pred['px']**2 + pred['py']**2)
        res_pt = self.compute_resolution(truth_pt, pred_pt)
        
        print("\n📊 Transverse Momentum (Pt) Resolution:")
        print(f"  Mean difference: {res_pt['mean_diff']:.2f} ± {res_pt['std_diff']:.2f} GeV")
        print(f"  RMS:             {res_pt['rms']:.2f} GeV")
        
        return truth, pred, res_E, res_px, res_py, res_pz, res_pt, truth_pt, pred_pt
    
    def plot_comparison(self, output_dir=None):
        """Create comprehensive comparison plots"""
        
        if output_dir is None:
            output_dir = Path(self.pkl_file).parent
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Get comparison data
        truth, pred, res_E, res_px, res_py, res_pz, res_pt, truth_pt, pred_pt = self.analyze_comparison()
        
        # Create figure with many subplots
        fig = plt.figure(figsize=(18, 14))
        gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)
        
        fig.suptitle('MMC Prediction vs ALL Gen-Level Neutrinos Comparison', fontsize=16, fontweight='bold')
        
        # Row 1: Energy
        ax = fig.add_subplot(gs[0, 0])
        ax.scatter(truth['E'], pred['E'], alpha=0.5, s=5)
        ax.plot([0, max(truth['E'].max(), pred['E'].max())], 
                [0, max(truth['E'].max(), pred['E'].max())], 
                'r--', label='Perfect prediction')
        ax.set_xlabel('Truth E (GeV)')
        ax.set_ylabel('Pred E (GeV)')
        ax.set_title('Energy: Truth vs Prediction')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        ax = fig.add_subplot(gs[0, 1])
        ax.hist(res_E['diff'], bins=50, alpha=0.7, edgecolor='black')
        ax.axvline(res_E['mean_diff'], color='r', linestyle='--', 
                   label=f'Mean={res_E["mean_diff"]:.2f}')
        ax.set_xlabel('E_pred - E_truth (GeV)')
        ax.set_ylabel('Events')
        ax.set_title('Energy Difference Distribution')
        ax.legend()
        
        ax = fig.add_subplot(gs[0, 2])
        ax.hist(res_E['rel_diff'], bins=50, alpha=0.7, edgecolor='black', range=(-2, 2))
        ax.axvline(res_E['mean_rel_diff'], color='r', linestyle='--',
                   label=f'Mean={res_E["mean_rel_diff"]:.3f}')
        ax.set_xlabel('(E_pred - E_truth) / E_truth')
        ax.set_ylabel('Events')
        ax.set_title('Relative Energy Difference')
        ax.legend()
        
        ax = fig.add_subplot(gs[0, 3])
        ax.hist([truth['E'], pred['E']], bins=50, alpha=0.6, label=['Truth', 'Prediction'], edgecolor='black')
        ax.set_xlabel('Energy (GeV)')
        ax.set_ylabel('Events')
        ax.set_title('Energy Distributions')
        ax.legend()
        ax.set_yscale('log')
        
        # Row 2: Px
        ax = fig.add_subplot(gs[1, 0])
        ax.scatter(truth['px'], pred['px'], alpha=0.5, s=5)
        ax.plot([truth['px'].min(), truth['px'].max()], 
                [truth['px'].min(), truth['px'].max()], 
                'r--', label='Perfect prediction')
        ax.set_xlabel('Truth Px (GeV)')
        ax.set_ylabel('Pred Px (GeV)')
        ax.set_title('Px: Truth vs Prediction')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        ax = fig.add_subplot(gs[1, 1])
        ax.hist(res_px['diff'], bins=50, alpha=0.7, edgecolor='black')
        ax.axvline(res_px['mean_diff'], color='r', linestyle='--',
                   label=f'Mean={res_px["mean_diff"]:.2f}')
        ax.set_xlabel('Px_pred - Px_truth (GeV)')
        ax.set_ylabel('Events')
        ax.set_title('Px Difference Distribution')
        ax.legend()
        
        ax = fig.add_subplot(gs[1, 2])
        ax.hist([truth['px'], pred['px']], bins=50, alpha=0.6, label=['Truth', 'Prediction'], edgecolor='black')
        ax.set_xlabel('Px (GeV)')
        ax.set_ylabel('Events')
        ax.set_title('Px Distributions')
        ax.legend()
        
        ax = fig.add_subplot(gs[1, 3])
        ax.scatter(truth_pt, pred_pt, alpha=0.5, s=5, color='purple')
        ax.plot([0, max(truth_pt.max(), pred_pt.max())],
                [0, max(truth_pt.max(), pred_pt.max())],
                'r--', label='Perfect prediction')
        ax.set_xlabel('Truth Pt (GeV)')
        ax.set_ylabel('Pred Pt (GeV)')
        ax.set_title('Pt: Truth vs Prediction')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Row 3: Py
        ax = fig.add_subplot(gs[2, 0])
        ax.scatter(truth['py'], pred['py'], alpha=0.5, s=5)
        ax.plot([truth['py'].min(), truth['py'].max()],
                [truth['py'].min(), truth['py'].max()],
                'r--', label='Perfect prediction')
        ax.set_xlabel('Truth Py (GeV)')
        ax.set_ylabel('Pred Py (GeV)')
        ax.set_title('Py: Truth vs Prediction')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        ax = fig.add_subplot(gs[2, 1])
        ax.hist(res_py['diff'], bins=50, alpha=0.7, edgecolor='black')
        ax.axvline(res_py['mean_diff'], color='r', linestyle='--',
                   label=f'Mean={res_py["mean_diff"]:.2f}')
        ax.set_xlabel('Py_pred - Py_truth (GeV)')
        ax.set_ylabel('Events')
        ax.set_title('Py Difference Distribution')
        ax.legend()
        
        ax = fig.add_subplot(gs[2, 2])
        ax.hist([truth['py'], pred['py']], bins=50, alpha=0.6, label=['Truth', 'Prediction'], edgecolor='black')
        ax.set_xlabel('Py (GeV)')
        ax.set_ylabel('Events')
        ax.set_title('Py Distributions')
        ax.legend()
        
        ax = fig.add_subplot(gs[2, 3])
        ax.hist(res_pt['diff'], bins=50, alpha=0.7, edgecolor='black')
        ax.axvline(res_pt['mean_diff'], color='r', linestyle='--',
                   label=f'Mean={res_pt["mean_diff"]:.2f}')
        ax.set_xlabel('Pt_pred - Pt_truth (GeV)')
        ax.set_ylabel('Events')
        ax.set_title('Pt Difference Distribution')
        ax.legend()
        
        # Row 4: Pz and summary
        ax = fig.add_subplot(gs[3, 0])
        ax.scatter(truth['pz'], pred['pz'], alpha=0.5, s=5)
        ax.plot([truth['pz'].min(), truth['pz'].max()],
                [truth['pz'].min(), truth['pz'].max()],
                'r--', label='Perfect prediction')
        ax.set_xlabel('Truth Pz (GeV)')
        ax.set_ylabel('Pred Pz (GeV)')
        ax.set_title('Pz: Truth vs Prediction')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        ax = fig.add_subplot(gs[3, 1])
        ax.hist(res_pz['diff'], bins=50, alpha=0.7, edgecolor='black')
        ax.axvline(res_pz['mean_diff'], color='r', linestyle='--',
                   label=f'Mean={res_pz["mean_diff"]:.2f}')
        ax.set_xlabel('Pz_pred - Pz_truth (GeV)')
        ax.set_ylabel('Events')
        ax.set_title('Pz Difference Distribution')
        ax.legend()
        
        # Summary table
        ax = fig.add_subplot(gs[3, 2:])
        ax.axis('off')
        
        summary_text = f"""
RESOLUTION SUMMARY
────────────────────────────
Energy (E):
  Mean diff: {res_E['mean_diff']:+.2f} ± {res_E['std_diff']:.2f} GeV
  RMS: {res_E['rms']:.2f} GeV
  Relative: {res_E['mean_rel_diff']*100:+.1f}% ± {res_E['std_rel_diff']*100:.1f}%

Transverse (Pt):
  Mean diff: {res_pt['mean_diff']:+.2f} ± {res_pt['std_diff']:.2f} GeV
  RMS: {res_pt['rms']:.2f} GeV

Longitudinal (Pz):
  Mean diff: {res_pz['mean_diff']:+.2f} ± {res_pz['std_diff']:.2f} GeV
  RMS: {res_pz['rms']:.2f} GeV

Total events matched: {len(self.matched_mmc_indices)}
        """
        
        ax.text(0.05, 0.95, summary_text, transform=ax.transAxes,
                fontfamily='monospace', fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.savefig(output_dir / 'mmc_vs_truth_comparison.png', dpi=300, bbox_inches='tight')
        print(f"\n✅ Saved comparison plot to {output_dir / 'mmc_vs_truth_comparison.png'}")
        plt.close()


def main():
    parser = argparse.ArgumentParser(description="Compare MMC predictions with truth neutrinos")
    parser.add_argument('--pkl-file', type=str, required=True,
                       help='Path to MMC results pkl file')
    parser.add_argument('--parquet-file', type=str, required=True,
                       help='Path to original parquet file with truth info')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Output directory for plots')
    
    args = parser.parse_args()
    
    # Run comparison
    comparison = MMCTruthComparison(args.pkl_file, args.parquet_file)
    comparison.plot_comparison(args.output_dir)


if __name__ == '__main__':
    main()
