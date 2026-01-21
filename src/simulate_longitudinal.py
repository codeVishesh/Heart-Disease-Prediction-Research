# import numpy as np

# def simulate_longitudinal_data(X, timesteps=5):
#     sequences = []
#     for _, row in X.iterrows():
#         base = row.values
#         seq = []
#         for _ in range(timesteps):
#             noise = np.random.normal(0, 0.03, size=len(base))
#             seq.append(base * (1 + noise))
#         sequences.append(seq)
#     return np.array(sequences)


import numpy as np

def simulate_longitudinal_data(X, timesteps=5):
    sequences = []

    for _, row in X.iterrows():
        base = row.values
        patient_seq = []

        for _ in range(timesteps):
            noise = np.random.normal(0, 0.01, size=len(base))
            patient_seq.append(base * (1 + noise))

        sequences.append(patient_seq)

    return np.array(sequences)
