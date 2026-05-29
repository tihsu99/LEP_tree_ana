import json
import numpy as np
from BaseProcessor import BaseProcessor
import DataLoader
import matplotlib.pyplot as plt
import os
import awkward as ak
from utils.common_functions import print_and_write_to_opened_file
from utils.plotter import do_control_plot
from utils.tau_decay import get_event_category_from_signal_name
from quantum.observables_builder import get_observable_names, derive_results, shift_SDM_element, Hist, ValueWithUncertainty
import quantum.observables_builder as ob
import quantum.unfold as unfold
from processor.ResponseMatricesManager import ResponseMatricesManager
import ROOT


def plot_quantum_observables(dl_dict, output_dir, region_name="hadhad", log_scale=False, blind=True):
    os.makedirs(output_dir, exist_ok=True)
    observables = get_observable_names()
    for obs in observables:
        assert all([obs in dl_dict[dl_name].data[region_name].fields for dl_name in dl_dict.keys()]), f"Observable {obs} not found in all datasets for region {region_name}"
        def get_obs(events):
            if len(events) == 0:
                return np.array([]), np.array([])
            obs_values = ak.to_numpy(events[obs], allow_missing=False)
            flag_valid = events['flags_valid'] > 0
            obs_values = obs_values[flag_valid]
            weights = events['weight'][flag_valid]
            # weight_sf = events[f'{obs}_reweight_sf'][flag_valid]
            # weights = weights * weight_sf
            return obs_values, weights
        bin_edges = np.linspace(-1, 1, 11)
        fig, ax, ax_ratio = do_control_plot(
            dl_dict,
            region_name=region_name,
            func_get_variable=get_obs,
            bin_edges=bin_edges,
            x_label=f'{obs}',
            title=f'Control Plot: {obs}',
            normalize=False,
            log_scale=log_scale,
            blind=blind,
        )
        plt.tight_layout()
        plt.savefig(f"{output_dir}/control_plot_{obs}.png")


class QIProcessor(BaseProcessor):
    def __init__(self, config, output_dir):
        """
        Processor to make control plots for data/MC comparison.
        """
        super().__init__(config)
        self.config = config
        if 'output_dir_name' in config:
            output_dir = f"{output_dir}/{config['output_dir_name']}"
        else:
            output_dir = f"{output_dir}/QI_results/"
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.dict_region_to_signals = config.get('dict_region_to_signals', {})
        self.verbosity = config.get('verbosity', 0)
        self.asimov_data = config.get('asimov_data', True)

        # under development: unfolding results
        self.num_bins = unfold.get_num_bins()
        self.bin_edges = unfold.get_bin_edges()
        self.response_manager = ResponseMatricesManager(self.config['processed_data_dir'], self.config['default_output_dir'], self.dict_region_to_signals)
        self.unfold_vars = self.response_manager.unfold_vars

        # Unfolding method configuration
        self.unfold_niter = config.get('unfold_niter', 4)
        # "analytic" (default, backward-compatible) or "bootstrap"
        self.uncertainty_method = config.get('uncertainty_method', 'analytic')
        self.n_bootstrap_toys = config.get('n_bootstrap_toys', 500)
        self.bootstrap_seed = config.get('bootstrap_seed', 12345)

        self.initialize()

    def initialize(self):
        self.raw_ztautau_events, _ = DataLoader.DataLoader.load_processed_data(self.config['processed_data_dir'], "Ztautau", region_name='raw')
        self.events_truth_region = self.raw_ztautau_events[(self.raw_ztautau_events['truth_QI_region'] == 1)]

    def get_binned_observable(self, var, events):
        var_values = ak.to_numpy(events[var], allow_missing=False)
        binned_var = unfold.bin_variable(var_values, self.bin_edges)
        return binned_var.astype(float)

    def run(self, dl_dict):
        f_results = open(f"{self.output_dir}/results.txt", 'w')
        f_running_log = open(f"{self.output_dir}/running_log.txt", 'w')
        # for region in self.regions:
        for region in self.dict_region_to_signals.keys():
            print_and_write_to_opened_file(f"Region: {region}", f_results)
            print_and_write_to_opened_file(f"Region: {region}", f_running_log)
            print_and_write_to_opened_file("    Valid Fraction (unweighted):", f_running_log)
            for dl_name, dl in dl_dict.items():
                events = dl.data[region]
                if len(events) == 0:
                    continue
                valid_fraction = ak.sum(events['flags_valid'] > 0) / len(events)
                print_and_write_to_opened_file(f"        {dl_name}: {valid_fraction:.4f}", f_running_log)

            output_dir = f"{self.output_dir}/{region}/"
            os.makedirs(output_dir, exist_ok=True)

            # plot quantum observables
            if self.verbosity >= 2:
                plot_quantum_observables(
                    dl_dict, 
                    f"{output_dir}/plots/",
                    region_name=region,
                    log_scale=False,
                    blind=True
                )


            # unfold (under development)
            for signal_name in self.dict_region_to_signals.get(region, []):
                print_and_write_to_opened_file(f"\n\nUnfolding signal {signal_name} in region {region}:", f_running_log)
                output_dir_unfold = f"{output_dir}/unfolding/{signal_name}/"
                os.makedirs(output_dir_unfold, exist_ok=True)

                event_category = get_event_category_from_signal_name(signal_name)

                signal_events, background_events, data_events = [], [], []
                for dl_name, dl in dl_dict.items():
                    events = dl.data[region]
                    events = events[events['flags_valid'] > 0]  # only unfold valid events
                    events = events[events['theta_cm'] > 0.6] 
                    events = events[events['mtautau'] > 80]
                    # events = events[events['event_category'] == event_category] # only unfold events in the target signal category
                    if len(events) == 0:
                        print(f"No valid events to unfold for {dl_name} in region {region}. Skipping...")
                        continue

                    is_signal = dl_name == signal_name
                    is_mc = not dl.is_data
                    # Categorize MC samples into signal or background
                    if is_signal:
                        signal_events.append(events)
                    elif is_mc:
                        background_events.append(events)
                    # Build data container:
                    # - real data if not using Asimov data
                    # - all MC components if using Asimov data
                    if (dl.is_data and not self.asimov_data) or (self.asimov_data and is_mc):
                        data_events.append(events)

                # weight = ak.to_numpy(events_to_unfold['weight'], allow_missing=False)
                weight_data = np.concatenate([ak.to_numpy(events['weight'], allow_missing=False) for events in data_events])
                weight_bkg = np.concatenate([ak.to_numpy(events['weight'], allow_missing=False) for events in background_events])
                weight_signal = np.concatenate([ak.to_numpy(events['weight'], allow_missing=False) for events in signal_events])

                truth_events = self.events_truth_region[self.events_truth_region['event_category'] == event_category] 
                truth_weight = ak.to_numpy(truth_events['weight'], allow_missing=False)
                # shift SDM if the recon events are shifted
                if dl_dict[signal_name].current_variation[0] != 'nominal':
                    element_name, variation = dl_dict[signal_name].current_variation
                    truth_weight = shift_SDM_element(truth_events, element_name=element_name, variation=variation)

                # ----- Build per-variable caches: data histogram, bkg histogram,
                #       response matrix, truth histogram -----
                var_cache = {}
                truth_histograms = {}
                analyzing_power_a = float(truth_events['analyzing_power_a'][0])
                analyzing_power_b = float(truth_events['analyzing_power_b'][0])

                for var in self.unfold_vars:
                    binned_var_data = np.concatenate([self.get_binned_observable(var, events) for events in data_events])
                    h_measure_data = unfold.build_TH1D(f"h_{var}_data", binned_var_data, num_bins=self.num_bins, weight=weight_data)
                    binned_var_bkg = np.concatenate([self.get_binned_observable(var, events) for events in background_events])
                    h_measure_bkg = unfold.build_TH1D(f"h_{var}_bkg", binned_var_bkg, num_bins=self.num_bins, weight=weight_bkg)

                    if self.asimov_data:
                        for i in range(1, h_measure_data.GetNbinsX() + 1):
                            content = h_measure_data.GetBinContent(i)
                            h_measure_data.SetBinError(i, np.sqrt(content))

                    # Asimov counts (Poisson mean per bin) for bootstrap
                    lambda_var = np.array([h_measure_data.GetBinContent(i) for i in range(1, self.num_bins + 1)])
                    bkg_arr = np.array([h_measure_bkg.GetBinContent(i) for i in range(1, self.num_bins + 1)])

                    response_matrix = self.response_manager.get_response_matrix(region, signal_name, var)

                    var_truth_binned = self.get_binned_observable(f'truth_{var}', truth_events)
                    h_truth = unfold.build_TH1D(f"h_{var}_truth", var_truth_binned, num_bins=self.num_bins, weight=truth_weight)
                    truth_histograms[var] = unfold.build_Hist_from_TH1D(h_truth, bin_edges=self.bin_edges)

                    var_cache[var] = {
                        "h_measure_data": h_measure_data,
                        "h_measure_bkg": h_measure_bkg,
                        "lambda": lambda_var,
                        "bkg_arr": bkg_arr,
                        "response": response_matrix,
                        "h_truth": h_truth,
                    }

                # ----- Helper: unfold all variables and derive results -----
                def _unfold_and_derive(var_cache, toy_counts_dict=None):
                    """Unfold all variables and return (BC_matrices, quantum_results).
                    If toy_counts_dict is None, use the original h_measure_data.
                    Otherwise, use toy_counts_dict[var] as the data histogram contents."""
                    hists = {}
                    for var in self.unfold_vars:
                        c = var_cache[var]
                        if toy_counts_dict is not None:
                            h_data_toy = ROOT.TH1D(f"h_{var}_toy", "", self.num_bins, -0.5, self.num_bins - 0.5)
                            h_data_toy.SetDirectory(0)
                            for i, v in enumerate(toy_counts_dict[var]):
                                h_data_toy.SetBinContent(i + 1, float(v))
                                h_data_toy.SetBinError(i + 1, float(np.sqrt(v)))
                            h_measure = h_data_toy.Clone(f"h_{var}_measure_toy")
                            h_measure.SetDirectory(0)
                            h_measure.Add(c["h_measure_bkg"], -1.0)
                        else:
                            h_measure = c["h_measure_data"].Clone(f"h_{var}_measure")
                            h_measure.Add(c["h_measure_bkg"], -1.0)

                        unfold_result = ROOT.RooUnfoldBayes(c["response"], h_measure, niter=self.unfold_niter, handleFakes=True).Hunfold(2)
                        unfold_result.SetDirectory(0)
                        hists[var] = unfold.build_Hist_from_TH1D(unfold_result, bin_edges=self.bin_edges)
                        del unfold_result, h_measure
                    return derive_results(hists, analyzing_power_a=analyzing_power_a, analyzing_power_b=analyzing_power_b)

                # ----- Single-shot unfold (always done, for central value + plots) -----
                print_and_write_to_opened_file(f"  Single-shot unfold (niter={self.unfold_niter})...", f_running_log)
                unfold_histograms = {}
                for var in self.unfold_vars:
                    c = var_cache[var]
                    h_measure = c["h_measure_data"].Clone(f"h_{var}_measure")
                    h_measure.Add(c["h_measure_bkg"], -1.0)
                    unfold_result = ROOT.RooUnfoldBayes(c["response"], h_measure, niter=self.unfold_niter, handleFakes=True).Hunfold(2)
                    unfold.plot_unfolded_results(unfold_result, save_path=f"{output_dir_unfold}/{var}_unfold.pdf", h_truth=c["h_truth"], h_reco=h_measure, var_name=var)
                    unfold_histograms[var] = unfold.build_Hist_from_TH1D(unfold_result, bin_edges=self.bin_edges)

                unfolded_BC_matrices, unfolded_quantum_results = derive_results(unfold_histograms, analyzing_power_a=analyzing_power_a, analyzing_power_b=analyzing_power_b)
                truth_BC_matrices, truth_quantum_results = derive_results(truth_histograms, analyzing_power_a=analyzing_power_a, analyzing_power_b=analyzing_power_b)

                # ----- Bootstrap (if enabled) -----
                if self.uncertainty_method == 'bootstrap':
                    print_and_write_to_opened_file(
                        f"  Running bootstrap ({self.n_bootstrap_toys} toys, seed={self.bootstrap_seed})...", f_running_log)
                    rng = np.random.default_rng(self.bootstrap_seed)
                    from collections import defaultdict
                    boot_values = defaultdict(list)

                    for itoy in range(self.n_bootstrap_toys):
                        if itoy % max(1, self.n_bootstrap_toys // 10) == 0:
                            print(f"    toy {itoy}/{self.n_bootstrap_toys}")
                        toy_counts = {}
                        for var in self.unfold_vars:
                            lam = var_cache[var]["lambda"]
                            toy_counts[var] = rng.poisson(np.maximum(lam, 0.0))
                        try:
                            bc_toy, q_toy = _unfold_and_derive(var_cache, toy_counts_dict=toy_counts)
                            for k, v in {**bc_toy, **q_toy}.items():
                                boot_values[k].append(v.value)
                        except Exception:
                            pass

                    # Replace the analytic uncertainties with bootstrap σ
                    for k in list(unfolded_BC_matrices.keys()):
                        if k in boot_values and len(boot_values[k]) > 10:
                            arr = np.array(boot_values[k])
                            arr = arr[np.isfinite(arr)]
                            sigma_boot = float(np.std(arr, ddof=1))
                            central = unfolded_BC_matrices[k].value
                            unfolded_BC_matrices[k] = ValueWithUncertainty(value=central, err_up=sigma_boot, err_down=sigma_boot)

                    for k in list(unfolded_quantum_results.keys()):
                        if k in boot_values and len(boot_values[k]) > 10:
                            arr = np.array(boot_values[k])
                            arr = arr[np.isfinite(arr)]
                            sigma_boot = float(np.std(arr, ddof=1))
                            central = unfolded_quantum_results[k].value
                            unfolded_quantum_results[k] = ValueWithUncertainty(value=central, err_up=sigma_boot, err_down=sigma_boot)

                    # Save detailed bootstrap output
                    boot_out = {}
                    for k, vals in boot_values.items():
                        arr = np.array(vals); arr = arr[np.isfinite(arr)]
                        boot_out[k] = {"mean": float(np.mean(arr)), "median": float(np.median(arr)),
                                        "sigma_boot": float(np.std(arr, ddof=1)), "n_valid": len(arr)}
                    boot_path = f"{output_dir_unfold}/bootstrap_results.json"
                    with open(boot_path, 'w') as f_boot:
                        json.dump({"n_toys": self.n_bootstrap_toys, "seed": self.bootstrap_seed,
                                   "niter": self.unfold_niter, "results": boot_out}, f_boot, indent=2)
                    print_and_write_to_opened_file(f"  Bootstrap results saved to {boot_path}", f_running_log)

                # ----- Print results -----
                label_suffix = " (bootstrap σ)" if self.uncertainty_method == 'bootstrap' else " (analytic σ)"
                ob.print_results(f_results, unfolded_BC_matrices)
                ob.print_results(f_results, unfolded_quantum_results)

                for res_type, results in zip([f'Unfolded{label_suffix}', 'Truth'], [unfolded_BC_matrices, truth_BC_matrices]):
                    ob.print_results(f_running_log, results, label=f"{res_type} B and C matrices")

                for res_type, results in zip([f'Unfolded{label_suffix}', 'Truth'], [unfolded_quantum_results, truth_quantum_results]):
                    ob.print_results(f_running_log, results, label=f"{res_type} Quantum results")

        f_results.close()
        f_running_log.close()

    def finalize(self):
        pass
