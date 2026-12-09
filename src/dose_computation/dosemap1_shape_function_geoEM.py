# July 2026
# Finite Element Dose Method Code

import numpy as np
from math import ceil, prod, floor, log
from numba import njit
from src.setup_functions import *
from src.parameterisation import *
from src.sde_model_simulation import *


def storage_position_convention(node_coordinate):
    """
    Convert nodal coordinate into an integer storage position
    Assumes that nodes are stored in meshgrid structure and the position is the index of the coordinate in the flattened grid

    Parameters
    ----------
    node_coordinate : numpy.ndarray
    
    Returns
    -------
    int
        nonnegative integer index for the storage position
    """
    grid_coordinate = tuple(np.rint(node_coordinate / side_len).astype(int))
    try:
        return node_lookup[grid_coordinate]
    except KeyError as err:
        raise ValueError(f"No node found at coordinate {node_coordinate}.") from err


lookup_matrix = position_lookup_matrix(X_meshgrid)
lookup_shape = lookup_matrix.shape
load_shape = prod(lookup_shape)  # More accurately this is a length but it works as a 1D shape
if load_shape != dose_shape:
    raise ValueError("dose_shape must equal load_shape.")


def linear_path_parameterise(start, end, points=quad_nodes):
    """
    Parameterises the line segment from start to end using s in [-1, 1].

    Parameters
    ----------
    start, end : numpy.ndarray
        Pair of arrays each with shape (number of dimensions,) 
        for the start and end of the directed line segment
    points : numpy.ndarray, optional
        Contains all the points at which you want to know the value of the
        path. Defaults to the two point gauss quadrature nodes

    Returns
    -------
    numpy.ndarray
        Output points, array with rows containing coords of the line at points
    """
    points = np.asarray(points)
    return start + 0.5 * (points[:, None] + 1) * (end - start)


# max_steps = sum(nodes()[0].shape)  # All boundaries, just needs to be large enough but relatively small


def traversal_alg(start, end, rounding_tol=8, max_steps=max_steps, corner_tol=10 ** (-4)):
    """
    Wrapper for the traversal_alg_numba function that runs validation checks.
    Runs the traversal_alg_numba function.

    Parameters
    ----------
    start, end : numpy.ndarray
        Pair of arrays each with shape (number of dimensions,) 
        for the start and end of the directed line segment.
    rounding_tol : int
        Positive integer number of digits used to round position towards nearest boundary.
    corner_tol : float
        How close a boundary coordinate position must be to a second boundary to be considered as
        belonging to both boundaries (i.e. in 2D a corner).
    max_steps : int
        Arbitrary, do not adjust.     

    Returns
    -------
    tuple
        Coordinates (np.ndarrays) in order they are crossed, including start and
        end. i.e. the straight line proton path between start and end split into subsegments.
    """
    if not isinstance(start, np.ndarray) or not isinstance(end, np.ndarray):
        raise TypeError("start and end points must be np.ndarrays arrays.")
    if start.shape != (SPATIAL_DIM,):
        raise ValueError("start and end must have shape (n,) for n spatial dimensions.")
    if start.shape != end.shape:
        raise ValueError("start and end must be np.ndarrays of the same shape (n,) for n spatial dimensions.")

    return traversal_alg_numba(start, end, rounding_tol, max_steps, corner_tol)


@njit
def traversal_alg_numba(start, end, rounding_tol, max_steps, corner_tol):
    """
    Fast voxel/cell traversal algorithm (based on Amanatides and Woo) for identifying where a straight line proton path
    (the ray) crosses boundaries on a Cartesian grid
    Requires that the proton belong to a uniform voxel grid of side length side_len
    To be executed once per linear segment of a single proton path

    Parameters
    ----------
    start, end : numpy.ndarray
        Must be the same shape; start and end coordinates of a linear path
        segment.

    Returns
    -------
    tuple
        Coordinates (np.ndarrays) in order they are crossed, including start and
        end. i.e. the straight line proton path between start and end split into subsegments
    """
    direction = end - start
    t_upper = 1.0  # Bound on parameter t, by def t=1 if at end

    # ----Initialise the algorithm-----
    tmaxs = np.empty((SPATIAL_DIM))
    tdeltas = np.empty((SPATIAL_DIM))
    ts = np.empty((max_steps))  # Arbitrarily long for Numba implementation

    # 1. [NOT NEEDED: StepX, ... : StepX is the length and direction of the step between two adjacent X boundaries,
    #                             if dir is negative in X then StepX is negative]
    # 2. tMaxX, ... : from start where is the next boundary in X direction - relative to start NOT current position
    #                is np.inf if there is no remaining uncrossed boundary in that direction bounded to
    #                along line segment
    # 3. tDeltaX,... : fixed parameters - once we are on an X boundary, how far in t along that coordinate do we go
    #                 to get to the next X boundary (imagine this in 1D)

    for i in range(SPATIAL_DIM):
        start_i = start[i]
        dir_i = direction[i]

        if dir_i > 0:
            tdelta = side_len / dir_i
            tdeltas[i] = tdelta

            # Locate nearest boundary along direction from start
            nearest_bdry = ceil(round(start_i * len_reciprocal, rounding_tol)) * side_len
            t = (nearest_bdry - start_i) / dir_i  # If further than end[i], will be > 1
            if t >= t_upper:  # If the nearest boundary overshoots end or is end
                tmaxs[i] = np.inf
            elif t < corner_tol and t >= 0:  # We start on boundary
                tmaxs[i] = t + tdelta  # Push to the next boundary
                if tmaxs[i] >= t_upper:  # If the next boundary is not strictly on the segment
                    tmaxs[i] = np.inf
            else:
                tmaxs[i] = t

        elif dir_i < 0:
            tdelta = -side_len / dir_i
            tdeltas[i] = tdelta

            nearest_bdry = floor(round(start_i * len_reciprocal, rounding_tol)) * side_len
            t = (nearest_bdry - start_i) / dir_i
            if t >= t_upper:
                tmaxs[i] = np.inf
            elif t < corner_tol and t >= 0:  # We start on boundary
                tmaxs[i] = t + tdelta  # Push to the next boundary
                if tmaxs[i] >= t_upper:
                    tmaxs[i] = np.inf
            else:
                tmaxs[i] = t
        else:
            tmaxs[i] = np.inf
            tdeltas[i] = np.inf

    # ----Run the algorithm (sweeping)----

    # The idea is to store a sequence to t values which define positions along the line
    # t is always relative to the start point, not current position
    # tmaxs ALWAYS contains the t value of the next boundary in that direction, or inf if none left

    counter = 1  # An index to store results at
    while True:  # Runs until below condition:
        idx = np.argmin(tmaxs)  # Dimension index for next boundary
        next_t = tmaxs[idx]

        # This condition will end the loop
        if next_t >= t_upper:
            break

        ts[counter] = next_t  # Store boundary position in t
        tmaxs[idx] += tdeltas[idx]  # Next boundary is known length away in t

        # Corner check, we will get duplicates if we pass through a corner/face
        for i in range(SPATIAL_DIM):
            # If another coordinate is close enough to the same boundary, presume we crossed both
            if i != idx and abs(tmaxs[i] - next_t) <= corner_tol:
                tmaxs[i] += tdeltas[i]  # Update this one as well
                if tmaxs[i] >= t_upper:
                    tmaxs[i] = np.inf  # Inf will never be the min

        if tmaxs[idx] >= t_upper:
            tmaxs[idx] = np.inf  # Next boundary is strictly between endpoints

        counter += 1
        # Check that there is a slot remaining to store results in ts before storing
        if counter >= max_steps:
            raise RuntimeError("max_steps insufficient for number of crossings.")

    # Add the endpoints back on since they have been omitted

    ts[0] = 0
    ts[counter] = 1  # Counter is updated after it is used
    ts_len = counter + 1
    ts = ts[:ts_len]

    # Finally retrieve all the points:

    #  most term puts each elt of ts into its own row and then * direction for each row in ts, gives one big matrix
    points = start + ts[:, None] * direction

    return points, ts


@njit
def subsegment_voxel_vertices_numba(start, end, rounding_tol=8):
    """
    Calculates the vertices of exactly one hypercube that contains the line segment between start and end.
    The dimension of the hypercube is the number of spatial dimensions minus the number of fundamental directions that 
    the line segment is parallel to. 

    For example, if there are 3 spatial dimensions but the z coordinate of start and end is the same, while the x and y
    are different, we calculate and return only the 4 vertices of a single 2D hypercube that the line segment traversed.
    These are the vertices (equivalently the nodes) that the proton is being modelled as having contributed dose to.

    Parameters
    ----------
    start, end : numpy.ndarray
        Must be the same shape; start and end coordinates of a linear path segment.
        We also require that both start and end belong to exactly one hypercube of the spatial dimension.  
    rounding_tol : int
        Positive integer number of digits used to round position towards nearest boundary.

    Returns
    -------
    numpy.ndarray
        Hypercube vertices, each row is one relevant vertex.
    """
    # We need the start and end in case one is on a boundary

    bounds = np.empty((SPATIAL_DIM, 2))  # Store a pair of bounds in each direction

    # Outdated code (though caused no bugs)
    # num_vertices = 2**np.count_nonzero(direction)
    # vertices = np.empty((num_vertices, SPATIAL_DIM))

    varying_axes = []
    idx_vals = []

    for i in range(SPATIAL_DIM):
        start_i = start[i]
        end_i = end[i]
        lo = floor(round(start_i * len_reciprocal, rounding_tol))
        hi = ceil(round(start_i * len_reciprocal, rounding_tol))

        lo_end = floor(round(end_i * len_reciprocal, rounding_tol))
        hi_end = ceil(round(end_i * len_reciprocal, rounding_tol))
        if lo_end < lo:
            lo = lo_end
        if hi_end > hi:
            hi = hi_end

        if lo == hi:  # If equal then we lose this direction
            val = lo * side_len
            bounds[i, 0] = val
            bounds[i, 1] = val
            idx_vals.append((i, val))
            # vertices[:, i] = val
        else:
            bounds[i, 0] = lo * side_len
            bounds[i, 1] = hi * side_len
            varying_axes.append(i)  # Store the axis index if we are moving in this direction

        num_vertices = 2 ** len(varying_axes)
        vertices = np.empty((num_vertices, SPATIAL_DIM))
        for pair in idx_vals:
            i, val = pair
            vertices[:, i] = val

    # Fill out the vertices by mixing x,y,z in the same way as np.meshgrid
    for axis_idx, i in enumerate(varying_axes):
        chunk_len = num_vertices // (2 ** (axis_idx + 1))
        step = chunk_len * 2

        for k in range(0, num_vertices, step):
            vertices[k : k + chunk_len, i] = bounds[i, 0]
            vertices[k + chunk_len : k + step, i] = bounds[i, 1]

    return vertices

def one_step_F_contribution(h, dB1_onestep, dB2_spatial_dim_onestep, E, Omega, s, X, Y):
    """
    For the basis function method, compute the update to the load vector after one step of proton path simulation.

    Calls the appropriate one step function to compute one step of the proton path numerical simulation.
    Compute update to load vector (F) using 2-point Gauss quadrature and Q1 Lagrange basis functions, Phi. 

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
    one_step : numpy.ndarray, 1D
        Update to the load vector given one step of proton path simulation. 
    """
    # This takes care of the last step for the track_length model
    final_V_step = isinstance(E, tuple) and isinstance(X, tuple) and sde_model == "track_length"
    if final_V_step:
        start, end = X
        E_start, E_end = E
        one_step = np.zeros(dose_shape)
    else:
        if sde_model=='energy':
            E_n1, Omega_n1, s_n1, X_n1 = energy_one_step_geoEM(
              h, dB1_onestep, dB2_spatial_dim_onestep, E, Omega, s, X
            )
        elif sde_model=='track_length':
            E_n1, Omega_n1, s_n1, X_n1, Y_n1 = track_length_one_step_geoEM(
              h, dB1_onestep, dB2_spatial_dim_onestep, E, Omega, s, X, Y
            )
        if E_n1 < 0:
            raise ValueError("E became negative.")

        start = X
        end = X_n1
        E_start = E
        E_end = E_n1
        one_step = np.zeros(dose_shape)
        # If we left the domain during the simulation
        if domain_exit_check(X_n1, domain_upper_bounds, domain_lower_bounds) and not (final_V_step):
            print(f"Track exited the domain between {X} and {X_n1}.")
            if sde_model == "energy":
                return one_step, E_n1, Omega_n1, s_n1, X_n1
            elif sde_model == "track_length":
                return one_step, E_n1, Omega_n1, s_n1, X_n1, Y_n1

    if len(quad_nodes) != 2:
        raise ValueError(
            "load vector calculation assumes two point Gauss quadrature is used, please update quad_nodes."
        )

    direction = end - start
    direction_sq = np.dot(direction, direction)

    if direction_sq == 0:
        raise ValueError("segment direction vector should not be 0.")
    if E_start - E_end <= 0:
        if sde_model == "energy":  # Energy should be controlled - this shouldn't happen
            print(f"{start, end}, {E_start, E_end}")
            raise ValueError("full segment energy must be strictly decreasing.")

    subsegment_endpts, subseg_ts = traversal_alg(start, end)
    num_subsegments = len(subsegment_endpts) - 1

    for i in range(num_subsegments):
        sub_start = subsegment_endpts[i]  # these are coordinates
        sub_end = subsegment_endpts[i + 1]
        t0 = subseg_ts[i]
        t1 = subseg_ts[i + 1]

        # If the subsegment length is effectively 0, move on
        if t1 - t0 < 1e-10:
            continue  # end this iteration

        sub_E_start = E_start + t0 * (E_end - E_start)
        sub_E_end = E_start + t1 * (E_end - E_start)

        if sub_E_start - sub_E_end <= 0:
            if sde_model == "energy":
                print(f"{sub_start, sub_end}: {sub_E_start, sub_E_end} at {t0, t1}")
                raise ValueError("subsegment energy must be strictly decreasing.")

        energy_length = sub_E_start - sub_E_end

        if sde_model == "track_length":
            gamma_t1_point, gamma_t2_point = linear_path_parameterise(sub_start, sub_end)

        elif sde_model == "energy":
            # This is the value of E(t1) and E(t2), not X
            E_t1_point, E_t2_point = linear_path_parameterise(sub_E_start, sub_E_end).flatten()
            # Use a linear path approximation to get X(E1) and X(E2)
            gamma_t1_point, gamma_t2_point = [
                sub_start + (sub_E_start - E) / (sub_E_start - sub_E_end) * (sub_end - sub_start)
                for E in [E_t1_point, E_t2_point]
            ]
        nodes_touched = subsegment_voxel_vertices_numba(sub_start, sub_end)

        # Vectorisation - compute all Phi at once at all relevant nodes
        phi1 = Phi_vectorised(side_len, gamma_t1_point, nodes_touched)
        phi2 = Phi_vectorised(side_len, gamma_t2_point, nodes_touched)
        node_contributions = (energy_length / 2) * (phi1 + phi2) / RHO  # array

        for node, contribution in zip(nodes_touched, node_contributions):
            position = storage_position_convention(node)
            one_step[position] += contribution

        # Where to store for each node: (old, not vectorised)
        # for node in nodes_touched:
        #    position = storage_position_convention(node)
        #    phi1 = Phi(side_len, gamma_t1_point, node)
        #    phi2 = Phi(side_len, gamma_t2_point, node)
        #    node_contribution = (energy_length / 2) * (phi1 + phi2) / RHO
        #    one_step[position] += node_contribution

    if final_V_step:
        return one_step
    else:
        if sde_model == "energy":
            return one_step, E_n1, Omega_n1, s_n1, X_n1
        elif sde_model == "track_length":
            return one_step, E_n1, Omega_n1, s_n1, X_n1, Y_n1


def energy_one_path_load_contribution(sde_model, brownian_paths, setup_tuple):
    """
    Generates the load vector contribution for one full proton path simulation generated by the energy model.
    At each step, it runs one_step_F_contribution and these contributions are summed up and returned.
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
        Total load vector contribution from this simulation, shape (d,).
    """
    if sde_model != "energy":  # Runs the scheme in independent energy
        raise ValueError("must run energy load contribution with sde_model energy.")
    if dose_method != "SF":
        raise ValueError("must not run load contribution functions if dose_method not SF.")

    one_path_load_contribution = np.zeros(dose_shape)
    s, X, Omega, E, Y, h, num_steps = setup_tuple
    dB1, dB2_3D = brownian_paths

    if len(dB1) != num_steps:
        raise ValueError(f"Length of dZ1 is {len(dB1)}, should be {num_steps}.")

    for k in range(num_steps):
        dB1_onestep = dB1[k]
        dB2_spatial_dim_onestep = dB2_3D[k]
        one_step, E, Omega, s, X = one_step_F_contribution(
          h, dB1_onestep, dB2_spatial_dim_onestep, E, Omega, s, X, Y
        )
        one_path_load_contribution += one_step
        if domain_exit_check(X, domain_upper_bounds, domain_lower_bounds):
            break
    return one_path_load_contribution


def track_len_one_path_load_contribution(sde_model, rng, level):
    """
    Generates the load vector contribution for one full proton path simulation generated by the track length model.
    At each step, it runs one_step_F_contribution and these contributions are totalled up and returned.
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
        Total load vector contribution from this simulation, shape (d,).
    """
    one_path_load_contribution = np.zeros(dose_shape)
    s, X, Omega, E, Y = sample_gauss_beam(rng)

    _, h = choose_geometric_dE_mu_ds(level)
    X_start = X #For the path segment calculation
    E_start = E
    Y_start = log(E_start)
    Omega_start = Omega
    s_start = s
    sqrt = np.sqrt(abs(h))
    if sde_model != "track_length":  # Runs the scheme in independent energy
        raise ValueError("must run track_length load contribution with sde_model track_length.")
    if dose_method != "SF":
        raise ValueError("must not run load contribution functions if dose_method not SF.")

    while E > EMIN: #Unknown end point
        dB1_onestep = sqrt * rng.standard_normal()
        dB2_spatial_dim_onestep = sqrt * rng.standard_normal(SPATIAL_DIM)
        one_step, E, Omega, s, X, Y = one_step_F_contribution(
          h, dB1_onestep, dB2_spatial_dim_onestep, E, Omega, s, X, Y
        )

        if E - E_start > 0: #Energy spuriously increased in this step
            #Rerun this step
            print("Spurious energy increase, rerunning step.")
            E = E_start
            Y = Y_start
            Omega = Omega_start
            X = X_start
            s = s_start
            continue  # Redo the loop
        E_end = E
        X_end = X

        if E <= EMIN:  # Check this condition again after E has updated
            # Interpolate the end point up to Emin

            t_min = (EMIN - E_start) / (E_end - E_start)  # in 0,1
            X_end = X_start + (X_end - X_start) * t_min
            E_end = EMIN

            #Need to be tuples here for the function to work correctly
            one_step = one_step_F_contribution(
              h, dB1_onestep, dB2_spatial_dim_onestep, (E_start, E_end), Omega, s, (X_start, X_end), Y
            )
            one_path_load_contribution += one_step
            return one_path_load_contribution

        one_path_load_contribution += one_step

        if domain_exit_check(X, domain_upper_bounds, domain_lower_bounds):
            return one_path_load_contribution

        # Update for next loop, given an accepted step
        X_start = X
        E_start = E
        Y_start = Y
        Omega_start = Omega
        s_start = s

    return one_path_load_contribution
