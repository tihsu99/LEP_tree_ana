import numpy as np
import DataLoader
import matplotlib.pyplot as plt
import os
from Preprocess import BaselineSelections, HadHadSelections, LepHadSelections, LepLepSelections

map_selections_to_class = {
    'baseline': BaselineSelections.BaselineSelection,
    'hadhad': HadHadSelections.HadHadSelection,
    'leplep': LepLepSelections.LepLepSelection,
    'pipi': HadHadSelections.PiPiSelection,
    'rhorho': HadHadSelections.RhoRhoSelection,
    'pirho or rhopi': HadHadSelections.PiRhoSelection(is_pion_positive=True),
    'pie or epi': LepHadSelections.LepHadSelection(is_lepton_positive=False, lepton_type='e', hadron_type='pi'),
    'pimu or mupi': LepHadSelections.LepHadSelection(is_lepton_positive=False, lepton_type='mu', hadron_type='pi'),
    'rhoe or erho': LepHadSelections.LepHadSelection(is_lepton_positive=False, lepton_type='e', hadron_type='rho'),
    'rhomu or murho': LepHadSelections.LepHadSelection(is_lepton_positive=False, lepton_type='mu', hadron_type='rho'),
    'ee': LepLepSelections.EESelection(),
    'mumu': LepLepSelections.MuMuSelction(),
    'emu': LepLepSelections.MuESelection(),
}



if __name__ == "__main__":
    data_dir = "./20260515-dataset/"
    output_dir = f"{data_dir}/channel_wise_cutflow_plots/"
    os.makedirs(output_dir, exist_ok=True)

    hadhad_selections = ['baseline', 'hadhad']
    lephad_selections = ['baseline']
    leplep_selections = ['baseline', 'leplep']
    all_selections = list(map_selections_to_class.keys())
    map_channel_to_cutflow = {
        # channel_name: (event_category, list of selection names in order)
        'pipi': ([11], hadhad_selections + ['pipi']),
        'rhorho': ([22], hadhad_selections + ['rhorho']),
        'ee': ([33], leplep_selections + ['ee']),
        'mumu': ([44], leplep_selections + ['mumu']),

        'pirho': ([12, 21], lephad_selections + ['pirho or rhopi']),
        'pie': ([13, 31], lephad_selections + ['pie or epi']),
        'pimu': ([14, 41], lephad_selections + ['pimu or mupi']),
        'rhoe': ([23, 32], lephad_selections + ['rhoe or erho']),
        'rhomu': ([24, 42], lephad_selections + ['rhomu or murho']),
        'emu': ([34, 43], leplep_selections + ['emu']),
        'others': ([15,25,35,45,55,51,52,53,54], [])
    }

    raw_ztautau_events, _ = DataLoader.DataLoader.load_processed_data(data_dir, "Ztautau", "raw")

    for channel, (event_category, selection_names) in map_channel_to_cutflow.items():
        print(f"Processing channel: {channel}")
        channel_selection = np.zeros(len(raw_ztautau_events), dtype=bool)
        for category in event_category:
            channel_selection = channel_selection | (raw_ztautau_events['event_category'] == category)
        events = raw_ztautau_events[channel_selection]
        fields = events.fields
        initial_sum_weights = np.sum(events['weight_nominal'])

        if selection_names:
            cutflow = {
                'initial': initial_sum_weights
            }

            for selection_name in selection_names:
                merge_selections = selection_name.split(' or ')
                num_detailed_cuts = len([sel for sel in fields if sel.startswith(f"{merge_selections[0]}_cut_")])
                for i_cut in range(num_detailed_cuts):
                    # cutflow_key = f"{selection_name}_cut_{i_cut}"
                    cutflow_key = map_selections_to_class[selection_name].cut_descriptions[i_cut]
                    cutflow[cutflow_key] = 0
                    for sel in merge_selections:
                        cut_name = f"{sel}_cut_{i_cut}"
                        if cut_name in fields:
                            cutflow[cutflow_key] += np.sum( events[events[cut_name]]['weight_nominal'] )
                        else:
                            print(f"Warning: Cut {cut_name} not found in events for selection {selection_name}")

            # plot cutflow
            bar_labels = [
                f"{sum_weights:.1f} ({sum_weights/initial_sum_weights*100:.3f}%)" for sum_weights in cutflow.values()
            ]
            plt.figure(figsize=(10, 8), dpi=300)
            p = plt.bar(cutflow.keys(), cutflow.values())
            plt.bar_label(p, labels=bar_labels, padding=3, fontsize=4, rotation=90)
            plt.xticks(rotation=45, ha='right')
            plt.xlabel('Cuts')
            plt.ylabel('Weighted Events')
            plt.title(f'Cutflow for {channel} channel')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f"cutflow_{channel}.pdf"))
            plt.close()


        all_cutflow = {
            'initial': initial_sum_weights
        }
        for selection_name in all_selections:
            merge_selections = selection_name.split(' or ')
            num_detailed_cuts = len([sel for sel in fields if sel.startswith(f"{merge_selections[0]}_cut_")])
            for i_cut in range(num_detailed_cuts):
                # cutflow_key = f"{selection_name}_cut_{i_cut}"
                cutflow_key = map_selections_to_class[selection_name].cut_descriptions[i_cut]
                all_cutflow[cutflow_key] = 0
                for sel in merge_selections:
                    cut_name = f"{sel}_cut_{i_cut}"
                    if cut_name in fields:
                        all_cutflow[cutflow_key] += np.sum( events[events[cut_name]]['weight_nominal'] )
                    else:
                        print(f"Warning: Cut {cut_name} not found in events for selection {selection_name}")

        # plot cutflow
        bar_labels = [
            f"{sum_weights:.1f} ({sum_weights/initial_sum_weights*100:.3f}%)" for sum_weights in all_cutflow.values()
        ]
        plt.figure(figsize=(10, 8), dpi=300)
        p = plt.bar(all_cutflow.keys(), all_cutflow.values())
        plt.bar_label(p, labels=bar_labels, padding=3, fontsize=4, rotation=90)
        plt.xticks(rotation=45, ha='right')
        plt.xlabel('Cuts')
        plt.ylabel('Weighted Events')
        plt.title(f'Cutflow for {channel} channel')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"cutflow_allcuts_{channel}.pdf"))
        plt.close()
