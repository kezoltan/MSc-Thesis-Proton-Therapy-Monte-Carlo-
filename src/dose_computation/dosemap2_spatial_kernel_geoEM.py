
#July 2026
#Spatial Kernel Dose Method Code

import numpy as np
from math import pi
from scipy.stats import chi2
from src.parameterisation import *
from src.setup_functions import *
from src.sde_model_simulation import *

#Precompute these
KERNEL_PREFACTOR = 1/RHO * 1/((2*pi)**(SPATIAL_DIM/2)*SIGMA**SPATIAL_DIM)
allowed_sd = 6 #For the gaussian truncation, must be tiny
MASS_RESCALING = chi2.cdf(allowed_sd**2, df=SPATIAL_DIM)

def spatial_kernel_vectorized(X_i, nodes_array, truncate=True, allowed_sd=4):
    """
    Gaussian spatial kernel of the spatial dimension, vectorised for efficiency to operate on all nodes simulataneously.
    Truncated by default to within min(allowed_sd, min_distance) standard deviations to ensure dose conservation.
    Note: the min_distance is the smallest distance to the furthest node over all directions, arbitrary, needed for the boundary cases i.e. the gaussian truncates to ensure all deposit is within the boundary

    Parameters
    ----------
    X_i : numpy.ndarray
        The current position of the EM scheme (i.e. where the dose is "dropped").
    nodes_array : numpy.ndarray
        Array containing all node coords, in order aligned with meshgrid.

    Returns
    -------
    numpy.ndarray
        Contains the values of the computed dose deposit contribution at all nodes.
    """
    diff = nodes_array - X_i #Find all diffs at once
    norm_sqrd = np.einsum('ij,ij->i', diff, diff) #Claude's suggestion, for speed via vectorisation
                                                  #We compute all the sqrd norms for all nodes
    nodal_values = np.zeros(norm_sqrd.shape[0]) #Shape is number of nodes
    radius = allowed_sd *SIGMA
    mass_rescaling = MASS_RESCALING

    #If we are near to a boundary, we need a different truncation
    #   If we exactly touch a boundary, we get no deposit due to rescaling. This is an issue at X0.
    #   Non-physical to just cut off energy dispersion at the wall
    #   Instead I move the wall backwards for the dispersion only
    #   (the actual scheme is still absorbed if it goes backwards)

    if SPATIAL_DIM==2:
        xi,yi = X_i[0], X_i[1]
        x_lo, y_lo = domain_lower_bounds
        x_hi, y_hi = domain_upper_bounds
        # artificially move the line at zero by one sd, else we get no deposit here at all (due to rescaling)
        x_lo -= allowed_sd*SIGMA

        #Shortest distances to boundaries:
        boundary_dist = np.array([abs(xi-x_lo), abs(xi-x_hi), abs(yi-y_lo), abs(yi-y_hi)])

    elif SPATIAL_DIM==3:
        xi,yi,zi = X_i[0], X_i[1], X_i[2]
        x_lo, y_lo, z_lo = domain_lower_bounds
        x_hi, y_hi, z_hi = domain_upper_bounds
        x_lo -= allowed_sd * SIGMA
        boundary_dist = np.array([abs(xi-x_lo), abs(xi-x_hi), abs(yi-y_lo), abs(yi-y_hi), abs(zi-z_lo), abs(zi-z_hi)])

    if np.any(boundary_dist < allowed_sd*SIGMA):
        radius = np.min(boundary_dist) #Choose the nearest one
        mass_rescaling = chi2.cdf((radius/SIGMA)**2, df=SPATIAL_DIM)

    if truncate: #We need to rescale if we truncate the Gaussian to a smaller region
        mask = norm_sqrd <= (radius) ** 2 #If we are inside the ball
        nodal_values[mask] = (KERNEL_PREFACTOR
                         * np.exp(-norm_sqrd[mask] / (2 * SIGMA ** 2))
                         / mass_rescaling)
    else:
        nodal_values = KERNEL_PREFACTOR * np.exp(-norm_sqrd / (2 * SIGMA ** 2))
    return nodal_values


#-----------------------DOSE CALCULATION W/ EM SCHEMES-----------------------------------

def one_step_dose_contribution(h, dB1_onestep, dB2_spatial_dim_onestep, E, Omega, s, X, Y):
    """
    For the spatial kernel method, compute the update to the dose array after one step of proton path simulation.

    Calls the appropriate one step function to compute one step of the proton path numerical simulation.
    Compute update to spatial dose array using (possibly truncated) Gaussian spatial kernel and store new proton states. 

    Parameters
    ----------
    h : float
        The step-size of the scheme, parameterised in track length.
    dB1_onestep : float
        One-dimensional Brownian increment for the energy scheme. 
    dB2_spatial_dim_onestep : numpy.ndarray, shape (d,)
        Spatial dimensional Brownian increment vector for the angular scheme.
    E : float
        The energy of the proton at the start of the step, must be strictly positive.
    Omega : numpy.ndarray, shape (d,)
        The direction of the proton at the start of the step.
    s : float
        The accumulated track length of the proton track at the start of the step.
    X : numpy.ndarray, shape (d,)
        The spatial position of the proton at the start of the step.
    Y : float
        The logarithm of the energy, E.

    Returns
    -------
    tuple
        Contains the update to the dose array given one step of proton path simulation,
        followed by the updated proton states: energy, direction, track length, position, log of energy.
    """
    if sde_model=='energy':
        E_n1, Omega_n1, s_n1, X_n1 = energy_one_step_geoEM(
          h, dB1_onestep, dB2_spatial_dim_onestep, E, Omega, s, X
        )
        return spatial_kernel_vectorized(X_n1, nodes_array), E_n1, Omega_n1, s_n1, X_n1
    elif sde_model=='track_length':
        E_n1, Omega_n1, s_n1, X_n1, Y_n1 = track_length_one_step_geoEM(
          h, dB1_onestep, dB2_spatial_dim_onestep, E, Omega, s, X, Y
        )
        constant = (-E_n1+E)/h
        return constant * spatial_kernel_vectorized(X_n1, nodes_array), E_n1, Omega_n1, s_n1, X_n1, Y_n1

def energy_one_path_dose_contribution(sde_model, brownian_paths, setup_tuple):
    """
    Generates the dose array contribution for one full proton path simulation generated by the energy model.
    At each step, it runs one_step_dose_contribution and these contributions are used for composite trapezium integral approximation of the dose. 
    The paths are not stored.

    Parameters
    ----------
    sde_model : str
        "energy" or "track_length" to denote which scheme we are using (i.e. its independent variable).
    brownian_paths : tuple
        Precomputed Brownian increments for this scheme.
    setup_tuple : tuple
        Tuple containing initial scheme conditions generated by full_energy_model_setup, including dE.  
        
    Returns
    -------
    numpy.ndarray
        Total spatial dose array contribution from this simulation, shape (d,).
    """
    dose_contribution = np.zeros(dose_shape)
    s, X, Omega, E, Y, h, num_steps = setup_tuple
    dB1, dB2_spatial_dim = brownian_paths
    if sde_model != "energy":
        raise ValueError("must run energy dose contribution with sde_model energy.")
    if dose_method != 'SK':
        raise ValueError("must not run dose contribution functions if dose_method not SK.")
    current_step = 0
    domain_check = True

    if len(dB1) != num_steps:
        raise ValueError(f'Length of dZ1 is {len(dB1)}, should be {num_steps}.')

    for k in range(num_steps): #Known start and end points

        #We include step 0 in the comp trap
        if current_step == 0:
            dose_contribution += abs(h)/2 * spatial_kernel_vectorized(X, nodes_array)
        else:
            dB1_onestep = dB1[k]
            dB2_spatial_dim_onestep = dB2_spatial_dim[k]
            X_start = X
            one_step, E, Omega, s, X = one_step_dose_contribution(
              h, dB1_onestep, dB2_spatial_dim_onestep, E, Omega, s, X, Y
            ) #Y will not be used or returned
            if domain_exit_check(X, domain_upper_bounds, domain_lower_bounds): #If we left the domain
                print(f"Track exited the domain between {X_start} and {X}.")
                domain_check = False
                break
            dose_contribution += abs(h)*one_step
        current_step+= 1

    #Do the final step contribution as well, assuming we were still in the domain:
    if domain_check:
        #Use the final step
        dose_contribution += abs(h)/2 * spatial_kernel_vectorized(X, nodes_array)

    return dose_contribution

def track_len_one_path_dose_contribution(sde_model, rng, level):
    """
    Generates the load vector contribution for one full proton path simulation generated by the track length model.
    At each step, it runs one_step_dose_contribution and these contributions are used for composite trapezium integral approximation of the dose. 
    The paths are not stored.

    Parameters
    ----------
    sde_model : str
        "energy" or "track_length" to denote which scheme we are using.
    rng : numpy.random.Generator
        Random number used to sample the proton path.
    level : int
        Geometric step size level, used to select dE and ds.

    Returns
    -------
    numpy.ndarray
        Total spatial dose array contribution from this simulation, shape (d,).
    """
    dose_contribution = np.zeros(dose_shape)
    s, X, Omega, E, Y = sample_gauss_beam(rng)
    _, h = choose_geometric_dE_mu_ds(level)
    initial_constant = stopping_power(E) #For the comp trap
    sqrt = np.sqrt(abs(h))
    if sde_model != "track_length":
        raise ValueError("must run track_length dose contribution with sde_model track_length.")
    if dose_method != 'SK':
        raise ValueError("must not run dose contribution functions if dose_method not SK.")

    domain_check = True
    current_step = 0
    E_start = E
    X_start = X

    while E > EMIN: #Unknown end point

        if current_step == 0:
            dose_contribution += abs(h)/2 * initial_constant * spatial_kernel_vectorized(X, nodes_array)
        else:
            dB1_onestep = sqrt * rng.standard_normal()
            dB2_spatial_dim_onestep = sqrt * rng.standard_normal(SPATIAL_DIM)
            one_step, E, Omega, s, X, Y = one_step_dose_contribution(
              h, dB1_onestep, dB2_spatial_dim_onestep, E, Omega, s, X, Y
            )
            E_end = E
            X_end = X
            dose_contribution += abs(h) * one_step
        current_step+=1

        if domain_exit_check(X, domain_upper_bounds, domain_lower_bounds): #If we left the domain
            domain_check = False
            break

        if E <= EMIN: #Check this condition again after E has updated
            #Interpolate the end point up to Emin

            t_min = (EMIN - E_start)/(E_end - E_start) #in 0,1
            X_end = X_start + (X_end-X_start)*t_min
            E_end = EMIN

            h_final = np.linalg.norm(X_end - X_start)
            constant = (-E_end+ E_start)/h_final
            one_step = constant * spatial_kernel_vectorized(X_end, nodes_array)

            #The final dose contribution
            dose_contribution += h_final/2 * one_step
            break

        X_start = X
        E_start = E

    if not(domain_check): #If we exited the domain
        #Go back to the last full step that was inside D
        dose_contribution -= abs(h)/2 * one_step #Update the quadrature so that this was the endpoint

    return dose_contribution
