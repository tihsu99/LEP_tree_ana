import os
import json
from collections import OrderedDict

import awkward as ak
import matplotlib.pyplot as plt
import numpy as np
import ROOT
from BaseProcessor import BaseProcessor

import quantum.unfold as unfold
from processor.forward_folding_fit import NuisanceParameterSpec, SinglePOIFitter
from processor.ResponseMatricesManager import ResponseMatricesManager
import quantum.observables_builder as ob
import utils.common_functions as cf
from utils.tau_decay import (
    NOMINAL_BC_VALUES,
    get_analyzing_powers_from_event_category,
    get_branching_ratio_from_event_category,
    get_event_category_from_signal_name,
)


class ForwardFoldingProcessor(BaseProcessor):
    """
    Fit B and C matrix elements by forward folding truth-level templates into
    signal-region observable distributions.
    """

    def __init__(self, config, output_dir):
        super().__init__(config)
        self.config = config
        self.do_validation_region = config.get("do_validation_region", False)
        self.asimov_data = config.get("asimov_data", not self.do_validation_region)
        # self.asimov_data = True
        # Generate toy data. Higher priority than asimov_data if both are enabled.
        self.toy_data = config.get("toy_data", False)
        self.real_data = not (self.asimov_data or self.toy_data)

        outdir_suffix = '_VR' if self.do_validation_region else ''
        if self.toy_data:
            outdir_suffix += '_toydata'
        elif self.asimov_data:
            outdir_suffix += '_asimovdata'
        if "output_dir_name" in config:
            output_dir = f"{output_dir}/{config['output_dir_name']}{outdir_suffix}/"
        else:
            output_dir = f"{output_dir}/forward_folding{outdir_suffix}/"
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        self.dict_region_to_signals = config.get("dict_region_to_signals", {})
        self.verbosity = config.get("verbosity", 0)
        self.fit_parameter_bounds = config.get("fit_parameter_bounds", (-2.0, 2.0))
        self.nuisance_parameter_specs = self.build_nuisance_parameter_specs(
            config.get("nuisance_parameters")
        )
        self.map_samples_to_nuisance_parameters = self.build_map_samples_to_nuisance_parameters()
        self.include_gamma_nuisance = bool(
            config.get("include_gamma_nuisance", config.get("include_mc_stat_nuisance", True))
        )
        # prune gamma nuisances for bins with relative uncertainty below this threshold
        self.gamma_rel_uncertainty_threshold = float(
            config.get(
                "gamma_rel_uncertainty_threshold",
                config.get("mc_stat_rel_uncertainty_threshold", 0.0),
            )
        )
        self.gamma_constraint_nsigmas = max(
            float(
                config.get(
                    "gamma_constraint_nsigmas",
                    config.get("mc_stat_constraint_nsigmas", 5.0),
                )
            ),
            1.0,
        )
        self.fit_results = OrderedDict()

        self.num_bins = unfold.get_num_bins()
        self.bin_edges = unfold.get_bin_edges()
        self.bin_centers = np.array(0.5 * (self.bin_edges[:-1] + self.bin_edges[1:]))
        self.response_manager = ResponseMatricesManager(
            self.config["processed_data_dir"],
            self.config["default_output_dir"],
            self.dict_region_to_signals,
            do_validation_region=self.do_validation_region
        )
        self.unfold_vars = [
            obs for obs in self.response_manager.unfold_vars
            if ob.get_bc_name_from_variable_name(obs) is not None
        ]

        # Total Ztautau signal yield in truth region
        self.expected_yields_truth_region = 32177.19
        
    def build_nuisance_parameter_specs(self, nuisance_config):
        if nuisance_config is None:
            nuisance_config = {
                "theta_all": {"initial_value": 0.0, "fit": True, "constraint_sigma": 0.2, "samples": ("all",)},
                "theta_Ztautau": {"initial_value": 0.0, "fit": True, "constraint_sigma": 0.2, "samples": ("Ztautau",)},
                "theta_Zll": {"initial_value": 0.0, "fit": True, "constraint_sigma": 0.2, "samples": ("Zll",)},
                "theta_Zqq": {"initial_value": 0.0, "fit": True, "constraint_sigma": 0.2, "samples": ("Zqq",)},
                "theta_Ztautau_pipi": {"initial_value": 0.0, "fit": True, "constraint_sigma": 0.1, "samples": ("Ztautau_pipi",)},
                "theta_Ztautau_pirho": {"initial_value": 0.0, "fit": True, "constraint_sigma": 0.1, "samples": ("Ztautau_pirho", "Ztautau_rhopi")},
                "theta_Ztautau_mumu": {"initial_value": 0.0, "fit": True, "constraint_sigma": 0.1, "samples": ("Ztautau_mumu",)},
            }

        specs = []
        for name, cfgs in nuisance_config.items():
            if cfgs is None:
                cfgs = []
            if type(cfgs) is not list:
                cfgs = [cfgs]
            for cfg in cfgs:
                samples = cfg.get("samples", ())
                if isinstance(samples, str):
                    samples = (samples,)
                else:
                    samples = tuple(samples)

                effect_size = None
                if len(samples) > 0:
                    raw_effect_size = cfg.get("constraint_sigma", 0.0)
                    effect_size = float(raw_effect_size)
                initial_value = float(cfg.get("initial_value", 0.0))

                bounds = cfg.get("bounds")
                if bounds is None:
                    if len(samples) > 0 and effect_size is not None and effect_size != 0:
                        positivity_limit = (1.0 - 1e-6) / abs(effect_size)
                        if effect_size > 0:
                            lower_bound = -positivity_limit
                            upper_bound = max(positivity_limit, 5.0)
                        else:
                            lower_bound = -max(positivity_limit, 5.0)
                            upper_bound = positivity_limit
                        bounds = (lower_bound, upper_bound)
                    elif len(samples) > 0:
                        bounds = (-5.0, 5.0)
                    else:
                        bounds = (0.0, 2.0)
                specs.append(
                    NuisanceParameterSpec(
                        name=name,
                        initial_value=initial_value,
                        bounds=tuple(bounds),
                        fit=bool(cfg.get("fit", False)),
                        constraint_sigma=effect_size,
                        constraint_type=cfg.get("constraint_type", "gaussian"),
                        samples=samples,
                    )
                )
            
        return specs

    def build_map_samples_to_nuisance_parameters(self):
        sample_to_nps = {}
        for spec in self.nuisance_parameter_specs:
            for target_sample in spec.samples:
                resolved_target = str(target_sample)
                sample_to_nps.setdefault(resolved_target, []).append(spec)
        return sample_to_nps

    def get_binned_observable(self, var, events):
        var_values = ak.to_numpy(events[var], allow_missing=False)
        binned_var = unfold.bin_variable(var_values, self.bin_edges)
        return binned_var.astype(float)


    def fold_truth_hist(self, response_matrix, truth_hist, name):
        folded = response_matrix.ApplyToTruth(truth_hist, name)
        folded.SetDirectory(0)
        return folded

    def get_np_specs_for_sample(self, sample_name):
        np_specs = self.map_samples_to_nuisance_parameters.get('all', []) + self.map_samples_to_nuisance_parameters.get(sample_name, [])
        if sample_name.startswith('Ztautau'):
            np_specs += self.map_samples_to_nuisance_parameters.get('Ztautau', [])
        return np_specs

    @staticmethod
    def build_nuisance_parameter_values(nuisance_parameter_specs):
        nuisance_values = OrderedDict()
        for spec in nuisance_parameter_specs:
            if spec.name not in nuisance_values:
                nuisance_values[spec.name] = float(spec.initial_value)
        return nuisance_values

    def get_sample_scale_factor(self, sample_name, nuisance_parameters):
        sf = 1.0
        np_specs = self.get_np_specs_for_sample(sample_name)
        for spec in np_specs:
            nuisance_value = float(nuisance_parameters.get(spec.name, spec.initial_value))
            sf *= 1.0 + nuisance_value * float(spec.constraint_sigma)
        return max(sf, 1e-12)

    def build_expected_bkg_hist(self, h_bkg_dict, nuisance_parameters):
        expected = None
        for sample_name, h_sample in h_bkg_dict.items():
            sample_scale_factor = self.get_sample_scale_factor(
                sample_name,
                nuisance_parameters,
            )
            scaled_hist = h_sample.Clone(
                f"{h_sample.GetName()}_scaled"
            )
            scaled_hist.SetDirectory(0)
            scaled_hist.Scale(sample_scale_factor)
            if expected is None:
                expected = scaled_hist.Clone(f"{h_sample.GetName()}_total")
                expected.SetDirectory(0)
            else:
                expected.Add(scaled_hist)

        if expected is None:
            expected = unfold.build_TH1D(
                "h_expected_background_empty",
                [],
                self.num_bins,
            )
            expected.SetDirectory(0)
        return expected


    def build_expected_signal_hist(self, region, signal_names, branching_ratios, event_categories, var, parameter_value, nuisance_parameters):
        expected = None

        for idx, signal_name in enumerate(signal_names):
            branching_ratio = branching_ratios[idx]
            sample_sf = self.get_sample_scale_factor(signal_name, nuisance_parameters)

            # Build truth template specific to this signal's analyzing power and branching ratio
            truth_hist, _ = ob.get_theoretical_distribution(
                var_name=var,
                signal_category=event_categories[idx],
                norm=self.expected_yields_truth_region * branching_ratio * sample_sf,
                bin_edges=self.bin_edges,
                bc_value=parameter_value,
            )

            truth_hist = unfold.build_TH1D(f"h_truth_{region}_{signal_name}_{var}_{parameter_value:.5f}", var=np.arange(self.num_bins), num_bins=self.num_bins, weight=truth_hist)
            truth_hist.SetDirectory(0)
            
            # Fold through this signal's response matrix
            response_matrix = self.response_manager.get_response_matrix(region, signal_name, var)
            folded = self.fold_truth_hist(
                response_matrix,
                truth_hist,
                f"h_ff_{region}_{signal_name}_{var}_{parameter_value:.5f}",
            )
            h_fake = response_matrix.Hfakes().Clone(f"h_fake_{region}_{signal_name}_{var}_{parameter_value:.5f}")
            h_fake.Scale(sample_sf)
            folded.Add(h_fake)
            # Set folded histogram errors to the fake histogram errors to account for MC stat uncertainty in the folding (TODO: consider other sources of uncertainty in the folding, e.g. response matrix modeling uncertainty)
            for i in range(folded.GetNbinsX()):
                folded.SetBinError(i+1, h_fake.GetBinError(i+1))
            if expected is None:
                expected = folded.Clone(f"h_expected_signal_{region}_{var}_{parameter_value:.5f}")
                expected.SetDirectory(0)
            else:
                expected.Add(folded)
        
        # Return empty histogram if no signals (defensive)
        if expected is None:
            expected = unfold.build_TH1D(
                f"h_expected_signal_empty_{region}_{var}",
                [],
                self.num_bins,
            )
            expected.SetDirectory(0)
        
        return expected

    def build_reco_hist(self, name, events_list, var):
        if len(events_list) == 0:
            return unfold.build_TH1D(name, [], self.num_bins)
        binned_var = np.concatenate([self.get_binned_observable(var, events) for events in events_list])
        weight = np.concatenate([ak.to_numpy(events["weight"], allow_missing=False) for events in events_list])
        # weight = weight * np.concatenate([ak.to_numpy(events[f'{var}_reweight_sf'], allow_missing=False) for events in events_list])
        return unfold.build_TH1D(name, binned_var, self.num_bins, weight)

    def get_region_events(self, dl_dict, region, signal_names):
        signal_events = OrderedDict((signal_name, []) for signal_name in signal_names)
        background_events = {}
        data_events = []

        for dl_name, dl in dl_dict.items():
            events = dl.data[region]
            events = events[events["flags_valid"] > 0]
            mask_analysis_region = (events['theta_cm'] > 0.6) & (events['mtautau'] > 80)
            if self.do_validation_region:
                events = events[~mask_analysis_region]
            else:
                events = events[mask_analysis_region]
            if len(events) == 0:
                continue

            is_signal = dl_name in signal_names
            is_mc = not dl.is_data
            if is_signal:
                signal_events[dl_name].append(events)
            elif is_mc:
                background_events.setdefault(dl_name, []).append(events)

            if (dl.is_data and self.real_data) or ((not self.real_data) and is_mc):
                data_events.append(events)

        if self.toy_data:
            rng = np.random.default_rng(seed=42)

            new_data_events = []
            for events in data_events:
                data_weights = ak.to_numpy(events["weight"], allow_missing=False)
                toy_data_counts = rng.poisson(lam=data_weights)
                toy_events = events[toy_data_counts > 0]
                toy_events['weight'] = ak.from_numpy(toy_data_counts[toy_data_counts > 0].astype(float))
                new_data_events.append(toy_events)
            data_events = new_data_events

        return signal_events, background_events, data_events

    def get_signal_model_inputs(self, signal_names, bc_name):
        # analyzing_powers = []
        branching_ratios = []
        event_categories = []
        for signal_name in signal_names:
            event_category = get_event_category_from_signal_name(signal_name)
            event_categories.append(event_category)

            branching_ratio = get_branching_ratio_from_event_category(event_category)
            branching_ratios.append(branching_ratio)
        # truth_hist_build_func = self.build_truth_hist_Bi if bc_name.startswith("B_") else self.build_truth_hist_Cij
        return branching_ratios, event_categories

    def build_expected_values(self, region, signal_names, var, parameter_value, nuisance_parameters, h_bkg_dict):
        signal_values, _, background_values, _ = self.build_expected_component_arrays(
            region,
            signal_names,
            var,
            parameter_value,
            nuisance_parameters,
            h_bkg_dict,
        )
        return signal_values + background_values

    @staticmethod
    def get_gamma_nuisance_name(region_name, bin_idx):
        return f"gamma_{region_name}_bin_{bin_idx}"

    def apply_gamma_nuisance(self, values, errors, nuisance_parameters, region_name):
        scaled_values = np.asarray(values, dtype=float).copy()
        scaled_errors = None if errors is None else np.asarray(errors, dtype=float).copy()

        for bin_idx in range(len(scaled_values)):
            gamma_name = self.get_gamma_nuisance_name(region_name, bin_idx)
            gamma_value = float(nuisance_parameters.get(gamma_name, 1.0))
            scaled_values[bin_idx] *= gamma_value
            if scaled_errors is not None:
                scaled_errors[bin_idx] *= gamma_value
        return scaled_values, scaled_errors

    def build_expected_component_arrays(
        self,
        region,
        signal_names,
        var,
        parameter_value,
        nuisance_parameters,
        h_bkg_dict,
    ):
        bc_name = ob.get_bc_name_from_variable_name(var)
        branching_ratios, event_categories = self.get_signal_model_inputs(signal_names, bc_name)
        h_signal = self.build_expected_signal_hist(
            region,
            signal_names,
            branching_ratios,
            event_categories,
            var,
            parameter_value,
            nuisance_parameters,
        )
        signal_hist = unfold.build_Hist_from_TH1D(h_signal)
        signal_values, signal_errors = self.apply_gamma_nuisance(
            signal_hist.values,
            signal_hist.errors,
            nuisance_parameters,
            region,
        )

        h_bkg = self.build_expected_bkg_hist(h_bkg_dict, nuisance_parameters)
        bkg_hist = unfold.build_Hist_from_TH1D(h_bkg)
        bkg_values, bkg_errors = self.apply_gamma_nuisance(
            bkg_hist.values,
            bkg_hist.errors,
            nuisance_parameters,
            region,
        )
        return signal_values, signal_errors, bkg_values, bkg_errors

    def build_gamma_nuisance_specs(self, hist, region_name):
        if not self.include_gamma_nuisance:
            return []

        gamma_specs = []
        values = np.asarray(hist.values, dtype=float)
        errors = np.asarray(hist.errors, dtype=float)
        relative_uncertainties = np.divide(
            errors,
            values,
            out=np.zeros_like(errors, dtype=float),
            where=values > 0,
        )
        for bin_idx, (value, rel_unc) in enumerate(
            zip(values, relative_uncertainties)
        ):
            if value <= 0 or rel_unc <= self.gamma_rel_uncertainty_threshold:
                continue
            if not np.isfinite(rel_unc) or rel_unc <= 0:
                continue

            lower_bound = max(1e-6, 1.0 - self.gamma_constraint_nsigmas * rel_unc)
            upper_bound = 1.0 + self.gamma_constraint_nsigmas * rel_unc
            if upper_bound <= lower_bound:
                upper_bound = lower_bound + 1e-6

            gamma_specs.append(
                NuisanceParameterSpec(
                    name=self.get_gamma_nuisance_name(region_name, bin_idx),
                    initial_value=1.0,
                    bounds=(lower_bound, upper_bound),
                    fit=True,
                    constraint_sigma=float(rel_unc),
                    constraint_type="gamma",
                )
            )
        return gamma_specs

    def build_observable_nuisance_parameter_specs(
        self,
        region,
        signal_names,
        var,
        h_bkg_dict,
    ):
        nominal_nuisance_parameters = self.build_nuisance_parameter_values(
            self.nuisance_parameter_specs
        )
        bc_name = ob.get_bc_name_from_variable_name(var)
        branching_ratios, event_categories = self.get_signal_model_inputs(
            signal_names,
            bc_name,
        )
        h_signal = self.build_expected_signal_hist(
            region,
            signal_names,
            branching_ratios,
            event_categories,
            var,
            NOMINAL_BC_VALUES[bc_name],
            nominal_nuisance_parameters,
        )
        h_bkg = self.build_expected_bkg_hist(h_bkg_dict, nominal_nuisance_parameters)
        h_total = h_signal.Clone("h_total")
        h_total.Add(h_bkg)
        sum_hist = unfold.build_Hist_from_TH1D(h_total)
        
        return list(self.nuisance_parameter_specs) + self.build_gamma_nuisance_specs(
            sum_hist, region
        )

    def fit_observable(self, region, signal_names, var, h_data, h_bkg_dict):
        bc_name = ob.get_bc_name_from_variable_name(var)
        data_hist = unfold.build_Hist_from_TH1D(h_data)
        data_values, data_errors = data_hist.values, data_hist.errors

        # Prepare data errors: use Poisson if no error info or Asimov is enabled
        if not self.real_data:
            data_errors = np.sqrt(np.clip(data_values, 0, None))

        observable_nuisance_parameter_specs = self.build_observable_nuisance_parameter_specs(
            region,
            signal_names,
            var,
            h_bkg_dict,
        )
        fitter = SinglePOIFitter(
            poi_name=bc_name,
            nominal_poi_value=NOMINAL_BC_VALUES[bc_name],
            poi_bounds=tuple(self.fit_parameter_bounds),
            nuisance_parameter_specs=observable_nuisance_parameter_specs,
            data_values=data_values,
            data_errors=data_errors,
            build_expected_values=lambda poi_value, nuisance_parameters: self.build_expected_values(
                region, signal_names, var, poi_value, nuisance_parameters, h_bkg_dict
            ),
            uncertainty_method=self.config.get("uncertainty_method", "Likelihood_Scan"),
            likelihood_scan_points=self.config.get("likelihood_scan_points", 101),
            likelihood_scan_thresholds=self.config.get("likelihood_scan_thresholds"),
            likelihood_scan_confidence_levels=self.config.get(
                "likelihood_scan_confidence_levels", [0.95]
            ),
            likelihood_scan_tail=self.config.get("likelihood_scan_tail", "two_sided"),
        )
        fit_result = fitter.fit()
        fit_value = ob.ValueWithUncertainty(
            fit_result.postfit.pois[bc_name],
            fit_result.poi_uncertainty_up,
            fit_result.poi_uncertainty_down,
        )
        return fit_value, fit_result

    def plot_data_mc_comparison(
        self,
        output_dir,
        region,
        signal_names,
        var,
        h_data,
        h_bkg_dict,
        parameter_value,
        nuisance_parameters,
        label,
    ):
        os.makedirs(output_dir, exist_ok=True)
        bc_name = ob.get_bc_name_from_variable_name(var)
        data_hist = unfold.build_Hist_from_TH1D(h_data)
        data_values, data_errors = data_hist.values, data_hist.errors
        signal_values, signal_errors, bkg_values, bkg_errors = (
            self.build_expected_component_arrays(
                region,
                signal_names,
                var,
                parameter_value,
                nuisance_parameters,
                h_bkg_dict,
            )
        )
        mc_values = signal_values + bkg_values
        mc_errors = np.hypot(signal_errors, bkg_errors)

        if not self.real_data:
            data_errors = np.sqrt(np.clip(data_values, 0, None))
        
        # Avoid cases where data error is zero but MC is non-zero
        data_error = np.where(data_values > 0, data_errors, mc_values**0.5)

        # chi2 between data and MC, using data and MC uncertainties added in quadrature
        mask = (data_errors > 0) | (mc_errors > 0)
        chi2 = np.sum(
            np.divide(
                (data_values - mc_values) ** 2,
                data_error**2 + mc_errors**2,
                out=np.full_like(data_values, 0, dtype=float),
                where=mask,
            )
        )
        chi2_ndf = chi2 / np.sum(mask)

        x = np.arange(self.num_bins)
        plot_bin_edges = np.arange(self.num_bins + 1) - 0.5

        fig, (ax, ax_ratio) = plt.subplots(
            2, 1, figsize=(7, 7), gridspec_kw={"height_ratios": [3, 1]}, sharex=True
        )
        ax.bar(x, bkg_values, label="Background", color="tab:gray", alpha=0.65, width=np.diff(plot_bin_edges))
        ax.bar(x, signal_values, bottom=bkg_values, label="Signal", color="tab:blue", alpha=0.65, width=np.diff(plot_bin_edges))
        ax.errorbar(x, data_values, yerr=data_errors, fmt="ko", label="Data")
        # plot mc error as band
        lower = np.concatenate([mc_values - mc_errors, [mc_values[-1] - mc_errors[-1]]])
        upper = np.concatenate([mc_values + mc_errors, [mc_values[-1] + mc_errors[-1]]])
        ax.fill_between(plot_bin_edges, lower, upper, alpha=0.4, color="black", step="post", linewidth=0)
        ax.set_ylabel("Events")
        ax.set_title(f"{region} {label}: {bc_name}={parameter_value:.4f}. chi2/ndf = {chi2_ndf:.2f}")
        ax.legend()
        ax.grid(alpha=0.25)

        ax_ratio.axhline(1.0, color="black", linestyle="--", linewidth=1)
        mc_ratio_err = np.divide(mc_errors, mc_values, out=np.full_like(mc_errors, np.nan, dtype=float), where=mc_values != 0)
        lower = np.concatenate([1.0 - mc_ratio_err, [1.0 - mc_ratio_err[-1]]])
        upper = np.concatenate([1.0 + mc_ratio_err, [1.0 + mc_ratio_err[-1]]])
        ax_ratio.fill_between(plot_bin_edges, lower, upper, alpha=0.4, color="black", step="post", linewidth=0)

        ratio = np.divide(data_values, mc_values, out=np.full_like(data_values, np.nan, dtype=float), where=mc_values != 0)
        ratio_err = np.divide(data_errors, mc_values, out=np.full_like(data_errors, np.nan, dtype=float), where=mc_values != 0)
        ax_ratio.errorbar(x, ratio, yerr=ratio_err, fmt="ko")
        ax_ratio.set_xlabel(var)
        ax_ratio.set_ylabel("Data / MC")
        ax_ratio.set_ylim(0.8, 1.2)
        ax_ratio.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(f"{output_dir}/{var}_{label}_data_mc.png")

        ax.set_yscale("log")
        ax.set_ylim(1e-1, None)
        fig.savefig(f"{output_dir}/log_{var}_{label}_data_mc.png")
        plt.close(fig)

    def plot_likelihood_scan(self, output_dir, var, fit_result):
        scan_result = fit_result.likelihood_scan
        if scan_result is None or len(scan_result.poi_values) == 0:
            return

        os.makedirs(output_dir, exist_ok=True)
        bc_name = ob.get_bc_name_from_variable_name(var)
        poi_values = np.asarray(scan_result.poi_values, dtype=float)
        delta_values = np.asarray(
            scan_result.delta_neg2_log_likelihood_values,
            dtype=float,
        )
        best_fit_value = fit_result.postfit.pois[bc_name]

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(poi_values, delta_values, color="tab:blue", linewidth=2)
        ax.axvline(
            best_fit_value,
            color="black",
            linestyle="--",
            linewidth=1.2,
            label=f"Best fit = {best_fit_value:.4f}",
        )

        # Highlight the 1 sigma band because that is the interval used to define
        # the quoted fit uncertainty.
        if scan_result.interval_lower is not None:
            ax.axvline(
                scan_result.interval_lower,
                color="tab:green",
                linestyle=":",
                linewidth=1.2,
            )
        if scan_result.interval_upper is not None:
            ax.axvline(
                scan_result.interval_upper,
                color="tab:green",
                linestyle=":",
                linewidth=1.2,
            )
        if (
            scan_result.interval_lower is not None
            and scan_result.interval_upper is not None
        ):
            ax.axvspan(
                scan_result.interval_lower,
                scan_result.interval_upper,
                color="tab:green",
                alpha=0.12,
                label=(
                    f"1 sigma interval: "
                    f"[{scan_result.interval_lower:.4f}, {scan_result.interval_upper:.4f}]"
                ),
            )

        interval_colors = [
            "tab:red",
            "tab:orange",
            "tab:purple",
            "tab:brown",
            "tab:pink",
        ]
        extra_intervals = [
            interval
            for interval in scan_result.intervals
            if not np.isclose(interval.threshold_delta_neg2_log_likelihood, 1.0)
        ]
        for idx, interval in enumerate(extra_intervals):
            color = interval_colors[idx % len(interval_colors)]
            ax.axhline(
                interval.threshold_delta_neg2_log_likelihood,
                color=color,
                linestyle="--",
                linewidth=1.1,
                label=f"{interval.label}: [{interval.interval_lower:.4f}, {interval.interval_upper:.4f}]"
            )
            if interval.interval_lower is not None:
                ax.axvline(
                    interval.interval_lower,
                    color=color,
                    linestyle=":",
                    linewidth=1.0,
                    alpha=0.75,
                )
            if interval.interval_upper is not None:
                ax.axvline(
                    interval.interval_upper,
                    color=color,
                    linestyle=":",
                    linewidth=1.0,
                    alpha=0.75,
                )

        ax.set_xlabel(bc_name)
        ax.set_ylabel(r"$\Delta(-2\ln\mathcal{L})$")
        ax.set_title(f"{var} likelihood scan")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(f"{output_dir}/{var}_likelihood_scan.png")
        plt.close(fig)

    def write_fit_snapshots(self, region, fit_results):
        payload = OrderedDict()
        for bc_name, fit_result in fit_results.items():
            payload[bc_name] = {
                "prefit": fit_result.prefit.to_dict(),
                "postfit": fit_result.postfit.to_dict(),
                "poi_uncertainty": {
                    "up": fit_result.poi_uncertainty_up,
                    "down": fit_result.poi_uncertainty_down,
                },
                "neg2_log_likelihood": fit_result.neg2_log_likelihood,
                "success": bool(fit_result.optimizer_result.success),
                "message": str(fit_result.optimizer_result.message),
                "likelihood_scan": (
                    None
                    if fit_result.likelihood_scan is None
                    else fit_result.likelihood_scan.to_dict()
                ),
            }
        with open(f"{self.output_dir}/{region}/fit_parameters.json", "w") as f_json:
            json.dump(payload, f_json, indent=2)

    def run(self, dl_dict):
        f_results = open(f"{self.output_dir}/results.txt", "w")
        f_running_log = open(f"{self.output_dir}/running_log.txt", "w")
        for region, signal_names in self.dict_region_to_signals.items():
            cf.print_and_write_to_opened_file(f"Region: {region}", f_results)
            cf.print_and_write_to_opened_file(f"Region: {region}", f_running_log)
            region_output_dir = f"{self.output_dir}/{region}"
            os.makedirs(region_output_dir, exist_ok=True)

            _, background_events, data_events = self.get_region_events(dl_dict, region, signal_names)
            if len(data_events) == 0:
                cf.print_and_write_to_opened_file("    No data events found after selection. Skipping.", f_running_log)
                continue

            fitted_bc = {}
            observable_fit_results = OrderedDict()
            fit_diagnostics = {}
            for var in self.unfold_vars:
                cf.print_and_write_to_opened_file(f"\n    Fitting {var}", f_running_log)
                h_data = self.build_reco_hist(f"h_data_{region}_{var}", data_events, var)
                h_bkg_dict = {
                    key: self.build_reco_hist(f"h_{key}_{region}_{var}_{key}", events, var)
                    for key, events in background_events.items()
                }

                bc_name = ob.get_bc_name_from_variable_name(var)
                if self.verbosity >= 1:
                    prefit_nps = self.build_nuisance_parameter_values(
                        self.nuisance_parameter_specs
                    )
                    self.plot_data_mc_comparison(
                        f"{region_output_dir}/data_mc_prefit",
                        region,
                        signal_names,
                        var,
                        h_data,
                        h_bkg_dict,
                        NOMINAL_BC_VALUES[bc_name],
                        prefit_nps,
                        "prefit",
                    )

                fit_value, fit_result = self.fit_observable(
                    region,
                    signal_names,
                    var,
                    h_data,
                    h_bkg_dict,
                )
                fitted_bc[bc_name] = fit_value
                observable_fit_results[bc_name] = fit_result
                fit_diagnostics[var] = (
                    fit_result.neg2_log_likelihood,
                    fit_result.optimizer_result.success,
                    fit_result.optimizer_result.message,
                )
                cf.print_and_write_to_opened_file(
                    f"        {bc_name}: {fit_value.value:.4f} +/- {fit_value.err_up:.4f}, -2logL={fit_result.neg2_log_likelihood:.2f}",
                    f_running_log,
                )

                if self.verbosity >= 1:
                    self.plot_data_mc_comparison(
                        f"{region_output_dir}/data_mc_postfit",
                        region,
                        signal_names,
                        var,
                        h_data,
                        h_bkg_dict,
                        fit_result.postfit.pois[bc_name],
                        fit_result.postfit.nuisance_parameters,
                        "postfit",
                    )
                self.plot_likelihood_scan(
                    f"{region_output_dir}/likelihood_scan",
                    var,
                    fit_result,
                )

            self.fit_results[region] = observable_fit_results
            self.write_fit_snapshots(region, observable_fit_results)
            ob.print_results(f_results, fitted_bc)

            cf.print_and_write_to_opened_file("\n    Post-fit nuisance parameters:", f_running_log)
            for bc_name, fit_result in observable_fit_results.items():
                np_text = ", ".join(
                    f"{name}={value:.4f}"
                    for name, value in fit_result.postfit.nuisance_parameters.items()
                )
                cf.print_and_write_to_opened_file(f"        {bc_name}: {np_text}", f_running_log)

            if all(name in fitted_bc for name in NOMINAL_BC_VALUES):
                quantum_results = ob.evaluate_quantum_results_with_uncertainties(fitted_bc)
                ob.print_results(f_results, quantum_results)

            if self.verbosity >= 0:
                cf.print_and_write_to_opened_file("\n    Fit diagnostics:", f_running_log)
                for var, (neg2_log_likelihood, success, message) in fit_diagnostics.items():
                    cf.print_and_write_to_opened_file(
                        f"        {var}: success={success}, -2logL={neg2_log_likelihood:.2f}, message={message}",
                        f_running_log,
                    )
            cf.print_and_write_to_opened_file("\n\n", f_results)
            cf.print_and_write_to_opened_file("\n\n", f_running_log)

        f_results.close()
        f_running_log.close()

    def finalize(self):
        pass
