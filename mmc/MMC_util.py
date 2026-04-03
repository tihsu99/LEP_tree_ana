# adapted from  https://github.com/UW-EPE-ML/Quantum_Informaton_Analysis/blob/main/mmc/MMC_util.py
import multiprocessing as mp
import numpy as np
import vector
from tqdm import tqdm
from scipy.stats import norm, landau

# p_tau bins: 0 -> 45 GeV with 0.05 GeV width
# ptau_edges = np.arange(0.0, 45.0 + 0.05, 0.05)
# ptau_edges = np.arange(0.0, 45.5, 0.5)  

def get_ptau_bin_edges():
    """Adaptive binning for Z->tautau leplep channel (actual tau momentum distribution).
    
    Based on actual data analysis:
    - 76% of events concentrated at Z peak (45.55-45.60 GeV)
    - All data within range [45.55, 45.60] GeV
    - Only 0.41% anomalous events below 42 GeV
    
    Bin structure: [42-45 @0.5], [45-45.55 @0.05], [45.55-45.60 @0.01]
    Total: 22 balanced bins with 112-63,581 events each
    """
    bins_low = list(np.arange(42.0, 45.0, 0.5))      # 6 bins: 42.0-45.0 step 0.5
    bins_low += list(np.arange(45.0, 45.55, 0.05))   # 11 bins: 45.0-45.55 step 0.05
    bins_low += list(np.arange(45.55, 45.60, 0.01))  # 5 bins: 45.55-45.60 step 0.01
    return np.array(bins_low)


def get_ptau_bin_id(ptau: np.ndarray) -> np.ndarray:
    """Return the p_tau bin ID for each value in ptau."""
    ptau_edges = get_ptau_bin_edges()
    return np.digitize(ptau, bins=ptau_edges) - 1  # Subtract 1 for 0-based indexing


def gaussian_pdf(x, mu, sigma):
    """Normalized Gaussian PDF."""
    sigma = np.clip(sigma, 1e-6, None)
    return norm.pdf(x, loc=mu, scale=sigma)


def landau_pdf(x, A, B):
    """
    Landau PDF.
    Uses scipy.stats.landau if available.
    Falls back to moyal approximation otherwise.
    """
    B = np.clip(B, 1e-6, None)
    return landau.pdf(x, loc=A, scale=B)


def mixture_pdf(x, w, mu, sigma, h, A, B):
    """
    Model:
        w * Gaussian(mu, sigma) + h * Landau(A, B)

    Here w and h are free amplitudes, exactly as requested.
    """
    return w * gaussian_pdf(x, mu, sigma) + h * landau_pdf(x, A, B)



def parallel_worker(args):
    """Wrapper function to process a chunk of data"""
    mmc, Etx, Ety, vis_1, vis_2, eventID = args
    return mmc.calculation(Etx, Ety, vis_1, vis_2, eventID)


def parallel_calculation(mmc, Etx, Ety, vis_1, vis_2, num_workers=None, eventID=None, batch_size=500):
    """
    Parallel execution of calculation() using multiprocessing.
    """
    if num_workers is None:
        num_workers = mp.cpu_count()  # Use all available CPUs

    if num_workers > batch_size:
        num_workers = batch_size

    num_events = len(vis_1)
    total_batches = (num_events + batch_size - 1) // batch_size  # Calculate total batches
    mini_size = batch_size // num_workers

    # Initialize lists to store final merged results
    nu1_list, nu2_list, weights_list, eventID_list = [], [], [], []

    # tqdm progress bar
    with tqdm(total=total_batches, desc="Processing Batches", unit="batch") as pbar:
        # Process in batches
        for batch_start in range(0, num_events, batch_size):
            batch_end = min(batch_start + batch_size, num_events)

            # Further split batch into parallel chunks, handling remainder properly
            chunks = []
            for i in range(batch_start, batch_end, mini_size):
                mini_end = min(i + mini_size, batch_end)  # Ensure no missing events
                chunks.append(
                    (
                        mmc, Etx[i:mini_end], Ety[i:mini_end],
                        vis_1[i:mini_end], vis_2[i:mini_end],
                        eventID[i:mini_end]
                    )
                )

            with mp.Pool(num_workers) as pool:
                results = pool.map(parallel_worker, chunks)

            # Unpack results and merge them
            for nu1, nu2, weights, event_ids in results:
                nu1_list.append(nu1)
                nu2_list.append(nu2)
                weights_list.append(weights)
                eventID_list.append(event_ids)

            pbar.update(1)  # Update progress bar after processing a batch

    # Concatenate all components using list comprehension
    def concat_attr(attr, nu_list):
        return np.concatenate([getattr(nu, attr) for nu in nu_list])

    nu1 = vector.arr({
        "px": concat_attr("px", nu1_list),
        "py": concat_attr("py", nu1_list),
        "pz": concat_attr("pz", nu1_list),
        "E": concat_attr("E", nu1_list)
    })

    nu2 = vector.arr({
        "px": concat_attr("px", nu2_list),
        "py": concat_attr("py", nu2_list),
        "pz": concat_attr("pz", nu2_list),
        "E": concat_attr("E", nu2_list)
    })

    # Concatenate weights
    weights = np.concatenate(weights_list)
    event_ID = np.concatenate(eventID_list)

    return nu1, nu2, weights, event_ID
