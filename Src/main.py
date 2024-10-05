import numpy as np
import matplotlib.pyplot as plt
from pulser import Pulse, Sequence, Register
from pulser_simulation import QutipEmulator
from pulser.devices import DigitalAnalogDevice
from pulser.waveforms import InterpolatedWaveform
from scipy.optimize import minimize
from scipy.spatial.distance import pdist, squareform
import json
from pulser_pasqal import PasqalCloud
import os
import pulser


def evaluate_mapping(new_coords, *args):
    """Cost function to minimize. Ideally, the pairwise
    distances are conserved"""
    Q, shape = args
    new_coords = np.reshape(new_coords, shape)
    new_Q = squareform(
        DigitalAnalogDevice.interaction_coeff / pdist(new_coords) ** 6
    )
    return np.linalg.norm(new_Q - Q)


def plot_histogram (counts, title=""):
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
    fig, ax = plt.subplots(figsize =(10, 7))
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


def data_process(dataset_num, show = False):
    import os, json
    import matplotlib.pyplot as plt
    """
    Function to read a data set in Datasets folder (P_i and q_sym) and transform it into a Qubo symmetric matrix
    :param dataset_num: index of chosen dataset to analyze (1 to 4, or larger if there is more datasets)
    :return: a symmetric Qubo matrix (np.array) with negative values in the diagonal and positive values in off diagonal terms
    """

    # Select your input json dataset from 1 to 4
    input_json = os.path.join("../Datasets", "Dataset" + str(dataset_num) + ".json")

    # Read the json and read the data section
    with open(input_json) as f:
        input_data = json.load(f)
        data = input_data['data']

    p = np.array(data["p"], dtype=float)
    p = p[1:, 1]

    q_sym = np.array(data["q_sym"], dtype=float)
    q_sym = q_sym[1:, 1:]

    Q = + q_sym - np.diag(p)
    if show:
        plt.imshow(Q, cmap='viridis', interpolation='none')
        plt.colorbar()  # Adds a colorbar to the side
        plt.title("Qubo matrix for dataset " + str(dataset_num))
        plt.xlabel("i")
        plt.ylabel("j")
        plt.show()
    return Q


def run(input_data, solver_params,extra_arguments):

    # this line is for test and it should be changed for general input_data
    # Q = np.array(
    #     [
    #         [-10.0, 19.7365809, 19.7365809, 5.42015853, 5.42015853],
    #         [19.7365809, -10.0, 20.67626392, 0.17675796, 0.85604541],
    #         [19.7365809, 20.67626392, -10.0, 0.85604541, 0.17675796],
    #         [5.42015853, 0.17675796, 0.85604541, -10.0, 0.32306662],
    #         [5.42015853, 0.85604541, 0.17675796, 0.32306662, -10.0],
    #     ]
    # )

    if solver_params is None:
        solver_params = {
            'Omega_max': 2*2*np.pi,
            'delta_0': -10,
            'delta_f': 10
        }
        Omega_max = solver_params['Omega_max']
        delta_0 = solver_params['delta_0']  # just has to be negative
        delta_f = solver_params['delta_f']  # just has to be positive
    else:
        Omega_max = solver_params['Omega_max']
        delta_0 = solver_params['delta_0']  # just has to be negative
        delta_f = solver_params['delta_f']  # just has to be positive

    Q = input_data

    ##### This Part is classical algorithm of Checking all available states #####
    # bitstrings = [np.binary_repr(i, len(Q)) for i in range(2 ** len(Q))]
    # costs = []
    # # this takes exponential time with the dimension of the QUBO
    # for b in bitstrings:
    #     z = np.array(list(b), dtype=int)
    #     cost = z.T @ Q @ z
    #     costs.append(cost)
    # zipped = zip(bitstrings, costs)
    # sort_zipped = sorted(zipped, key=lambda x: x[1])

    shape = (len(Q), 2)

    np.random.seed(0)
    x0 = np.random.random(shape).flatten()
    res = minimize(
        evaluate_mapping,
        x0,
        args=(Q, shape),
        method="Nelder-Mead",
        tol=1e-6,
        options={"maxiter": 200000, "maxfev": None},
    )
    coords = np.reshape(res.x, (len(Q), 2))
    d_min = np.min(pdist(coords))
    coords *= 5/d_min
    qubits = dict(enumerate(coords))
    reg = Register(qubits)

    T = 4000  # time in ns, we choose a time long enough to ensure the propagation of information in the system
    adiabatic_pulse = Pulse(
        InterpolatedWaveform(T, [1e-9, Omega_max, 1e-9]),
        InterpolatedWaveform(T, [delta_0, 0, delta_f]),
        0,
    )

    seq = Sequence(reg,  pulser.MockDevice)
    seq.declare_channel("ising", "rydberg_global")
    seq.add(adiabatic_pulse, "ising")

    ############################ FOR LOCAL SIMULATION ############################
    simul = QutipEmulator.from_sequence(seq)
    results = simul.run()
    ##############################################################################
    ########### THE CURRENT SOLVER IS CREATED FOR ONLY LOCAL SIMULATION ##########     
    ### PLEASE, VISIT THE EXAMPLES AND THE DOCUMENTATION FOR REMOTE SIMULATION ###
    ##############################################################################
    
    ########################### FOR REMOTE SIMULATION ############################   
    # connection = PasqalCloud(
    #     username=os.environ.get('PASQAL_USERNAME'),  # Your username or email address for the Pasqal Cloud Platform
    #     project_id=os.environ.get('PASQAL_PROJECTID'),  # The ID of the project associated to your account
    #     password=os.environ.get('PASQAL_PASSWORD'),  # The password for your Pasqal Cloud Platform account
    # )
    # emu_tn_default = pulser.backends.EmuTNBackend.default_config
    # simul = pulser.backends.EmuTNBackend(
    #     seq, connection=connection, config=emu_tn_default
    # )
    # # Remote execution, requires job_params
    # job_params = [
    #     {"runs": 100, "variables": {"t": 1000}},
    #     {"runs": 50, "variables": {"t": 2000}},
    # ]
    # #results = simul.run(job_params=job_params)
    ##############################################################################

    final = results.get_final_state()
    count_dict = results.sample_final_state()
    return {x:int(count_dict[x]) for x in count_dict}
