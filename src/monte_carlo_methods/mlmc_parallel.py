# August 2026
# Multilevel Dose Contribution User Input (at one level, for driver code)

from src.dose_computation.dosemap1_shape_function_geoEM import energy_one_path_load_contribution
from src.dose_computation.dosemap2_spatial_kernel_geoEM import energy_one_path_dose_contribution
from src.setup_functions import *
from numpy.random import default_rng
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from src.sde_model_simulation.energy_geometric_EM import full_energy_model_setup

# Don't import dE and ds
from src.parameterisation import sde_model, dose_method, dose_shape, energy_sdev

# ---------------------------------MLMC LEVEL WORKER FUNCTIONS-----------------------------------------


def mlmc_coarse_fine_worker(level: int, path_seed_chunk_l: list, M_diag):
    """
    Worker function that runs independent MLMC simulations using each seed in
    `path_seed_chunk` to determine the Brownian path underlying one proton at level l.
    Calculate the coarse path from the fine path. Calculate the payoff difference and
    other key statistics.

    Parameters
    ----------
    level : int
        Positive integer MLMC level.
    path_seed_chunk_l : list
        Seeds for the proton simulations at level l.
    M_diag : np.ndarray, shape (d,)
        The diagonal elements of the linear lumped mass matrix for all nodes.

    Returns
    -------
    tuple of np.ndarray
        Sum of the following quantities per node sampled over all worker simulations:

        - (payoff) diff
        - diff**2
        - diff**3
        - diff**4
        - fine payoff
        - fine payoff**2.

        Hence tuple contains 6 arrays of shape (dose_shape,).
    """
    if energy_spread:
        raise ValueError(
            f"Gaussian beam energy sampling cannot be active for MLMC. Energy deviation is {energy_sdev}, E0 is {E0}."
        )
    if sde_model != "energy":
        raise ValueError("mlmc can only be run with the energy model (energy).")
    sim_counter = 0

    wc_stats = np.zeros((dose_shape, 6))  # 6 statistics, hardcode

    # mlmc level 0 will infact be stepsize level mlmc_offset
    # i.e. we will begin the mlmc from a finer level than actual 0
    stepsize_level = level + MLMC_LEVEL_OFFSET

    for path_seed in path_seed_chunk_l:  # number of monte carlo sims
        rng = default_rng(path_seed)

        #initialise the path at level l, the fine(r) path, this gets fed straight in
        setup_tuple, (dZ1_fine, dZ2_spatial_dim_fine) = full_energy_model_setup(stepsize_level, rng)

        if sim_counter == 0:
            s, X, Omega, E, Y, hf, nf = setup_tuple
            hc = hf * base if level > 0 else 0.0
            nc = int(T // (-hc)) if level > 0 else 0
            if not (abs(stepsize_level - round(-log(-hf / T) / log(base))) < 1e-6):
                raise ValueError(
                    f"hf is not geometric, hf: {hf}, stepsize level: {stepsize_level} "
                    f"reading as {-log(-hf / T) / log(base)}, base: {base}, T: {T}, "
                    f"mlmc level {level}"
                )
        else:
            s, X, Omega, E, Y, h, num_steps = setup_tuple
            if h!=hf:
                raise ValueError(
                    f"hf should not change during one mlmc level. initially sampled as {hf} "
                    f"at mlmc level {level}, now reads as {h}."
                )
            if num_steps!=nf:
                raise ValueError(
                    f"nf should not change during one mlmc level. initially sampled as {nf} "
                    f"at mlmc level {level}, now reads as {num_steps}."
                )

        #convert to brownian from standard normal paths
        sqrt_hf = np.sqrt(abs(hf))
        dB1_fine = sqrt_hf * dZ1_fine
        dB2_spatial_dim_fine = sqrt_hf * dZ2_spatial_dim_fine

        # Generate final dose payoff, fine path
        if dose_method == "SF":
            load_f = energy_one_path_load_contribution(sde_model, (dB1_fine, dB2_spatial_dim_fine), setup_tuple)
            dose_f = load_f / M_diag
        elif dose_method == "SK":
            dose_f = energy_one_path_dose_contribution(sde_model, (dB1_fine, dB2_spatial_dim_fine), setup_tuple)
        else:
            raise ValueError(f"invalid dose method: {dose_method}")
        if level == 0:  # mlmc level!
            payoff_diff = dose_f
            dose_c = 0.0
        elif level > 0:
            dB1_coarse = coarsen_step(dB1_fine)
            dB2_spatial_dim_coarse = coarsen_step(dB2_spatial_dim_fine)

            #change the input stepsize -- inefficient, update this
            #keep all the same other ics
            setup_tuple = s, X, Omega, E, Y, hc, nc

            if nc != len(dB1_coarse):
                raise ValueError(
                    f"nc should not change during one mlmc level. initially sampled as {nc} "
                    f"at level {level}, now reads as {len(dB1_coarse)}"
                )

            if dose_method == "SF":
                load_c = energy_one_path_load_contribution(sde_model, (dB1_coarse, dB2_spatial_dim_coarse), setup_tuple)
                dose_c = load_c / M_diag
                payoff_diff = dose_f - dose_c
            elif dose_method == "SK":
                dose_c = energy_one_path_dose_contribution(sde_model, (dB1_coarse, dB2_spatial_dim_coarse), setup_tuple)
                payoff_diff = dose_f - dose_c
        else:
            raise ValueError(f"mlmc level should not be negative: {level}.")

        if payoff_diff.shape[0] != dose_shape or len(payoff_diff.shape) != 1:
            raise ValueError(f"payoff shape is {payoff_diff.shape}, should be 1D array of shape: {(dose_shape,)}.")

        sim_counter += 1

        # for each sim, sum up (for mc estimator)
        for k in range(6):
            if k <= 3:
                wc_stats[:, k] += payoff_diff ** (k + 1)
            else:
                wc_stats[:, k] += dose_f ** (k - 3)

    return wc_stats, nf


def mlmc_parallel(level: int, Ml: int, M_diag):
    """
    Compute the sample mean of all nodal outputs from all CPUs. Nodal outputs are
    computed by the mlmc_coarse_fine_worker function for all relevant statistical
    quantities in addition to a cost.

    Parameters
    ----------
    level : int
        Positive integer MLMC level.
    Ml : int
        Total number of simulations performed at level l.
    M_diag : np.ndarray, shape (d,)
        The diagonal elements of the linear lumped mass matrix for all nodes.

    Returns
    -------
    tuple of np.ndarray
        Aggregated outputs of all mlmc_coarse_fine_workers over all simulations in
        parallel, plus a positive integer cost estimate at level l.
    """
    total_sims = Ml
    if NUM_CPUS == 0:
        raise ValueError("NUM_CPUS cannot be zero, must be a positive int.")
    if Ml == 0:
        raise ValueError(f"number of sims at mlmc level {level} is zero.")
    use_cpus = min(NUM_CPUS, Ml)  # if not enough sims, reduce num cpus
    total_out = None

    # Setting seeds per worker
    path_seeds = master_seed_seq.spawn(total_sims)  # Make enough for all paths
    path_seed_chunks = np.array_split(path_seeds, use_cpus)

    with ProcessPoolExecutor(max_workers=use_cpus) as ex:
        for wc in ex.map(mlmc_coarse_fine_worker, [level] * use_cpus, path_seed_chunks, [M_diag] * use_cpus):
            if total_out is None:
                total_out, nf = np.array(wc[0], copy=True), wc[1]
            else:
                total_out += wc[0]
                if wc[1] != nf:
                    raise ValueError(
                        f"workers must use the sample number of fine steps per sim: {nf}, "
                        f"but another worker is reading as {wc[1]}."
                    )
    out_l = total_out
    cost_l = Ml * nf
    return out_l, cost_l
