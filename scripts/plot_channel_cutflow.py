import numpy as np
import DataLoader
import matplotlib.pyplot as plt
import os



if __name__ == "__main__":
    data_dir = "./20260512-dataset/"
    output_dir = f"{data_dir}/channel_wise_cutflow_plots/"
    os.makedirs(output_dir, exist_ok=True)

    hadhad_selections = ['baseline', 'had-had']
    leplep_selections = ['baseline', 'lep-lep']
    map_channel_to_cutflow = {
        # channel_name: (event_category, list of selection names in order)
        'pipi': ([11], hadhad_selections + ['pi-pi']),
        'pirho': ([12, 21], leplep_selections + ['pi-rho or rho-pi']),
        'ee': ([33], leplep_selections + ['ee']),
        'mumu': ([44], leplep_selections + ['mumu']),
        'emu': ([34, 43], leplep_selections + ['emu']),
    }

    raw_ztautau_events, _ = DataLoader.DataLoader.load_processed_data(data_dir, "Ztautau", "raw")

    for channel, (event_category, selection_names) in map_channel_to_cutflow.items():
        print(f"Processing channel: {channel}")
        channel_selection = np.ones(len(raw_ztautau_events), dtype=bool)
        for category in event_category:
            channel_selection = channel_selection | (raw_ztautau_events['event_category'] == category)
        events = raw_ztautau_events[channel_selection]
        fields = events.fields
        initial_sum_weights = np.sum(events['weight_nominal'])
        cutflow = {
            'initial': initial_sum_weights
        }

        for selection_name in selection_names:
            merge_selections = selection_name.split(' or ')
            num_detailed_cuts = len([sel for sel in fields if sel.startswith(f"{merge_selections[0]}_cut_")])
            for i_cut in range(num_detailed_cuts):
                cutflow_key = f"{selection_name}_cut_{i_cut}"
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
        plt.figure(figsize=(10, 6), dpi=300)
        p = plt.bar(cutflow.keys(), cutflow.values())
        plt.bar_label(p, labels=bar_labels, padding=3, fontsize=4, rotation=90)
        plt.xticks(rotation=45, ha='right')
        plt.xlabel('Cuts')
        plt.ylabel('Weighted Events')
        plt.title(f'Cutflow for {channel} channel')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"cutflow_{channel}.pdf"))
        plt.close()
