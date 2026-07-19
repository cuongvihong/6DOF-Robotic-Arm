import numpy as np

def MDH(d, theta, ai_1, alpi_1):
    T = np.array([
        [np.cos(theta), -np.sin(theta), 0, ai_1],
        [np.cos(alpi_1)*np.sin(theta), np.cos(alpi_1)*np.cos(theta), -np.sin(alpi_1), -d*np.sin(alpi_1)],
        [np.sin(alpi_1)*np.sin(theta), np.sin(alpi_1)*np.cos(theta),  np.cos(alpi_1),  d*np.cos(alpi_1)],
        [0, 0, 0, 1]
    ])
    return T
