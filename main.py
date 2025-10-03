
import itertools
import numpy as np
import matplotlib.pyplot as plt
from pulser import Pulse, Sequence, Register
from pulser_simulation import QutipEmulator
from pulser.devices import DigitalAnalogDevice, MockDevice
from pulser.waveforms import InterpolatedWaveform, RampWaveform
from scipy.optimize import minimize
from scipy.spatial.distance import pdist, squareform
import networkx as nx
from matplotlib.lines import Line2D

import json
import os
from pulser_pasqal import PasqalCloud
import os
import pulser
import pandas as pd


def create_grid(rows, cols):
    """
    Create a grid of specified dimensions filled with zeros.

    Parameters:
        rows (int): Number of rows in the grid.x
        cols (int): Number of columns in the grid.

    Returns:
        numpy.ndarray: The created grid.
    """
    return np.zeros((rows, cols))


def place_cone(grid, x_0, y_0, strength=1.0):
    """
    Place a cone on the grid at position (x_0, y_0) facing right

    Parameters:
        grid (numpy.ndarray): The grid where the cone will be placed.
        x_0 (int): The x-coordinate of the cone's position.
        y_0 (int): The y-coordinate of the cone's position.
        strength (float): The maximum strength of the cone effect at (x_0, y_0).

    Returns:
        numpy.ndarray: The updated grid with the cone effect applied.
    """
    # Check if the provided coordinates are within the grid bounds
    if x_0 < 0 or x_0 >= grid.shape[0] or y_0 < 0 or y_0 >= grid.shape[1]:
        raise ValueError("Position out of bounds.")

    # Iterate through the grid to apply the cone effect
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            # Calculate the distance from the cone's position
            distance = abs(x_0 - i) + abs(y_0 - j)  # Manhattan distance

            if (j > y_0):
                if (abs(i - x_0) <= abs(j - y_0)):
                    grid[i, j] = max(0, strength - (distance - 1) * 0.2)
    return grid


def cartesian_to_counting(grid, x_0,
                          y_0):  # used to transform the cartesian representation of the cone into the Q matrix
    l = grid.shape[1] * x_0 + y_0
    return l


def genQ(strength, m, n):
    # Transfer grid to Q matrix
    # strength=0.5 #strength of the wind
    grid = create_grid(m, n)
    N = grid.shape[0] * grid.shape[1]
    Q = create_grid(N, N)
    Q_sym = create_grid(N, N)
    list_of_windcones = []

    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            x_0, y_0 = i, j
            updated_grid = place_cone(grid, x_0, y_0, strength)
            list_of_windcones.append(
                pd.DataFrame(updated_grid.copy()))  # just to store all cone locations to discuss later
            # print (x_0,y_0,updated_grid)
            l = cartesian_to_counting(grid, x_0, y_0)
            k = 0
            for i_ in range(updated_grid.shape[0]):
                for j_ in range(updated_grid.shape[1]):
                    Q[l][k] = updated_grid[i_][j_]
                    k = k + 1
            grid = create_grid(grid.shape[0], grid.shape[1])

            # settint the effect of the windmil on itself to zero
    for i in range(N):
        Q[i][i] = 0.

    Q_sym = Q.copy()

    # symmetrize the matrix
    for i in range(N):
        for j in range(N):
            if Q_sym[i][j] > Q_sym[j][i]:
                Q_sym[j][i] = Q_sym[i][j]
            else:
                Q_sym[i][j] = Q_sym[j][i]

    # print (Q)
    # print (Q_sym)
    return Q_sym


def evaluate_mapping(new_coords, *args):
    """Cost function to minimize. Ideally, the pairwise
    distances are conserved"""
    Q, shape = args
    new_coords = np.reshape(new_coords, shape)
    new_Q = squareform(
        DigitalAnalogDevice.interaction_coeff / pdist(new_coords) ** 6
    )
    return np.linalg.norm(new_Q - Q)


def plot_histogram(counts, title=""):
    from matplotlib import pyplot as plt
    import numpy as np
    """
    Plots the histogram of the counts

    Args:

        counts (dict):
            The dictionary containing the counts of states

        titles (str):
            A title for the graph.

    Returns:
        None

    """
    fig, ax = plt.subplots(figsize=(10, 7))
    plt.xlabel("States")
    plt.ylabel("Counts")
    mylist = [key for key, val in counts.items() for _ in range(val)]

    unique, inverse = np.unique(mylist, return_inverse=True)
    bin_counts = np.bincount(inverse)

    plt.bar(unique, bin_counts)

    maxFreq = max(counts.values())
    plt.ylim(ymax=np.ceil(maxFreq / 10) * 10 if maxFreq % 10 else maxFreq + 10)
    # Show plot
    plt.title(title)
    plt.show()
    return


def read_json_as_matrix(file_path):
    # Read the JSON file
    with open(file_path, "r") as json_file:
        data = json.load(json_file)

    # Convert the list of lists to a NumPy array (matrix)
    matrix = np.array(data)

    return matrix


def visualize_farm(n_row, n_col, bit_string):
    import networkx as nx

    # Bit string and dimensions
    rows, cols = n_row, n_col
    # Convert the bit string to a 2D numpy array
    bits = np.array([int(bit) for bit in bit_string]).reshape(rows, cols)
    # Create a grid graph using NetworkX
    G = nx.grid_2d_graph(rows, cols)
    # Map each node to a position in the grid for plotting
    pos = {(i, j): (j, -i) for i in range(rows) for j in range(cols)}
    # Create a list of colors based on the bit values
    colors = ['orange' if bits[i, j] == 1 else 'lightblue' for i in range(rows) for j in range(cols)]
    # Draw the graph
    fig, ax = plt.subplots()
    nx.draw(G, pos, node_color=colors, with_labels=False, node_size=800, ax=ax)
    # Add grid labels for better visualization
    ax.set_xticks(np.arange(cols))
    ax.set_yticks(-np.arange(rows))
    ax.set_xticklabels(np.arange(cols))
    ax.set_yticklabels(np.arange(rows))
    ax.grid(True)
    # Add a legend with circular markers
    turbine_legend = Line2D([0], [0], marker='o', color='w', markerfacecolor='orange', markersize=10, label='Turbine')
    no_turbine_legend = Line2D([0], [0], marker='o', color='w', markerfacecolor='lightblue', markersize=10,
                               label='No Turbine')
    plt.legend(handles=[turbine_legend, no_turbine_legend], loc='best')
    plt.savefig("Best_Configuration.png")


def run(input_data="input.json", solver_params=None):
    """

    :param input_data: the address of input.json file
    :param solver_params: param
    :return:
    """

    ################ Read the input.json dataset
    file_name = input_data

    with open(file_name, 'r') as json_file:
        dataset_dict = json.load(json_file)

    n_row, n_col = dataset_dict['grid_size']
    Q = np.array(dataset_dict['Q_matrix'])
    wind_strength = dataset_dict['wind_strength']
    windmill_num = dataset_dict['windmill_num']
    ###################################################

    # solver parameters (Pulse)
    if solver_params is None:
        solver_params = {
            'Omega_max': 2 * 2 * np.pi,
            'delta_0': -10,
            'delta_f': 10
        }
        Omega = solver_params['Omega_max']
        delta_0 = solver_params['delta_0']  # just has to be negative
        delta_f = solver_params['delta_f']  # just has to be positive
    else:
        Omega = solver_params['Omega_max']
        delta_0 = solver_params['delta_0']  # just has to be negative
        delta_f = solver_params['delta_f']  # just has to be positive

    ######################################### EMBEDDING QUBO IN ATOMIC SPACE AND ADDING REGISTER ######################################
    # costs = []
    np.random.seed(0)

    grid = create_grid(n_row, n_col)
    initial_coords = []
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            x_0, y_0 = i, j
            initial_coords.append([9 * x_0, 9 * y_0])
    x0 = np.array(initial_coords, dtype=float).flatten()

    shape = (len(Q), 2)
    res = minimize(
        evaluate_mapping,
        x0,
        args=(Q, shape),
        method="Powell",
        tol=1e-6,
        options={"maxiter": 200000, "maxfev": None},
    )
    coords = np.reshape(res.x, (len(Q), 2))
    # rescaling the distance
    scaling_factor = 5 / np.min(pdist(coords))
    coords *= scaling_factor

    qubits = dict(enumerate(coords))
    reg = Register(qubits)

    delta_0 = -delta_f  # initial detuning, has to be negative.

    # parameters of the pulse, which is a rise-sweep-fall
    rise_duration = 800  # rise of the laser's power, in nanoseconds
    fall_duration = 800  # fall of the laser's power, in nanoseconds
    sweep_duration = 3000  # duration in nanoseconds of the detuning sweep

    # define the sequence object
    parametrized_seq = Sequence(reg, DigitalAnalogDevice)

    omega_param = parametrized_seq.declare_variable('omega')
    delta_param = parametrized_seq.declare_variable('detuning')

    rise = Pulse.ConstantDetuning(
        RampWaveform(rise_duration, 0.0, omega_param), delta_0, 0.0
    )
    sweep = Pulse.ConstantAmplitude(
        omega_param, RampWaveform(sweep_duration, delta_0, delta_param), 0.0
    )
    fall = Pulse.ConstantDetuning(
        RampWaveform(fall_duration, omega_param, 0.0), delta_param, 0.0
    )

    parametrized_seq.declare_channel("ising", "rydberg_global")
    parametrized_seq.add(rise, "ising")
    parametrized_seq.add(sweep, "ising")
    parametrized_seq.add(fall, "ising")

    int_matrix = squareform(DigitalAnalogDevice.interaction_coeff / pdist(coords) ** 6)

    df = 0
    n_ave = 0
    df_list = []
    n_list = []
    max_power = []
    states_list = []

    while (n_ave < 0.4 * n_col * n_row):
        seq = parametrized_seq.build(omega=2 * 2 * np.pi, detuning=df * 3 + 1)
        simul = QutipEmulator.from_sequence(seq)
        results = simul.run(progress_bar=True)
        final = results.get_final_state()
        count_dict = results.sample_final_state()

        keys = np.array([list(map(int, state)) for state in list(count_dict.keys())])
        vals = np.array(list(count_dict.values()))

        optimal_bitstring = max(count_dict, key=count_dict.get)
        x_max = np.array(list(map(int, optimal_bitstring)))

        n_ave = sum(np.sum(keys, 1) * vals) / np.sum(vals)
        n_list.append(n_ave)
        states_list.append(optimal_bitstring)

        power = - x_max.T @ (int_matrix * scaling_factor ** 6 - df * np.eye(int_matrix.shape[0])) @ x_max
        max_power.append(power)

        df_list.append(df * 5 + 1)
        df += 1

    plt.figure()
    plt.plot(n_list, max_power, 'ko-')
    plt.xlabel("Configurations of size n")
    plt.ylabel("Max Possible Power")
    plt.savefig("Power_Vs_N.png")

    diff_n = list(np.abs(np.array(n_list) - windmill_num))
    min_value = min(diff_n)
    min_index = diff_n.index(min_value)
    visualize_farm(n_row, n_col, states_list[min_index])
    print("Optimal Configuration : ", states_list[min_index])

