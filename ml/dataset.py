"""
Missing-Modality Robust Human Activity Recognition (HAR)
Synthetic Physics-Grounded IMU Dataset Generator.

Simulates 6-degree-of-freedom inertial measurement unit (IMU) data:
- 3-Axis Accelerometer (Linear acceleration + gravity vector in m/s^2)
- 3-Axis Gyroscope (Angular rotational velocity in rad/s)

Covers 6 distinct human activities:
0: Walking
1: Running
2: Sitting
3: Standing
4: Stairs (Ascending/Descending steps)
5: Cycling
"""

import numpy as np
import torch
from torch.utils.data import Dataset

ACTIVITY_NAMES = [
    "Walking",
    "Running",
    "Sitting",
    "Standing",
    "Stairs",
    "Cycling"
]

ACTIVITY_CONFIGS = {
    0: {  # Walking
        "name": "Walking",
        "freq": 1.7,  # gait frequency ~1.7 Hz (approx 100 steps/min)
        "acc_amp": [0.6, 1.4, 0.5],   # [x: lateral sway, y: vertical bounce, z: forward thrust]
        "acc_offset": [0.1, 9.8, 0.2], # gravity predominantly on Y axis
        "gyro_amp": [0.5, 0.4, 0.8],  # [pitch (forward swing), roll (hip sway), yaw (pelvic rotation)]
        "gyro_offset": [0.0, 0.0, 0.0],
        "noise_std": 0.06
    },
    1: {  # Running
        "name": "Running",
        "freq": 2.8,  # fast cadence ~2.8 Hz
        "acc_amp": [1.4, 3.4, 1.8],   # high impact vertical and forward acceleration
        "acc_offset": [0.2, 9.8, 0.5],
        "gyro_amp": [1.4, 0.9, 2.0],  # violent arm/hip angular oscillation
        "gyro_offset": [0.0, 0.0, 0.0],
        "noise_std": 0.09
    },
    2: {  # Sitting
        "name": "Sitting",
        "freq": 0.25, # respiratory rate (15 breaths/min = 0.25 Hz)
        "acc_amp": [0.04, 0.05, 0.03],
        "acc_offset": [0.08, 8.8, 4.3], # reclined trunk posture (gravity split between Y and Z)
        "gyro_amp": [0.06, 0.02, 0.02], # respiratory pitch motion
        "gyro_offset": [0.0, 0.0, 0.0],
        "noise_std": 0.03
    },
    3: {  # Standing
        "name": "Standing",
        "freq": 0.15, # low-frequency postural sway (inverted pendulum)
        "acc_amp": [0.06, 0.03, 0.05],
        "acc_offset": [0.01, 9.81, 0.1], # fully upright vertical gravity
        "gyro_amp": [0.03, 0.09, 0.03],  # dominant lateral sway on roll axis
        "gyro_offset": [0.0, 0.0, 0.0],
        "noise_std": 0.03
    },
    4: {  # Stairs
        "name": "Stairs",
        "freq": 1.35, # distinct asymmetric stepping cadence
        "acc_amp": [0.8, 2.1, 1.0],   # sharper vertical impact on step landing
        "acc_offset": [0.2, 9.8, 1.1], # forward torso tilt on stair climb
        "gyro_amp": [1.1, 0.5, 0.7],  # significant sagittal plane pitch change
        "gyro_offset": [0.25, 0.0, 0.0],
        "noise_std": 0.07
    },
    5: {  # Cycling
        "name": "Cycling",
        "freq": 2.1,  # rhythmic pedal cadence (~80-90 RPM)
        "acc_amp": [0.4, 0.7, 1.3],   # forward cyclic propulsion, smooth vertical vibration
        "acc_offset": [0.1, 7.8, 5.9], # forward leaned aerodynamic trunk posture
        "gyro_amp": [0.3, 1.6, 0.5],  # pronounced cyclical roll/yaw cadence
        "gyro_offset": [0.0, 0.0, 0.0],
        "noise_std": 0.07
    }
}

def generate_window(activity_idx: int, window_size: int = 128, sample_rate: float = 50.0, rng=None):
    """
    Generates a single 128-timestep window (2.56 sec @ 50 Hz) for a specific activity.
    Returns:
        acc: np.ndarray of shape (window_size, 3) in m/s^2
        gyro: np.ndarray of shape (window_size, 3) in rad/s
    """
    if rng is None:
        rng = np.random.default_rng()

    cfg = ACTIVITY_CONFIGS[activity_idx]
    t = np.linspace(0, window_size / sample_rate, window_size, endpoint=False)
    
    # Phase jitter for realistic temporal variation
    phase_jitter = rng.uniform(0, 2 * np.pi)
    freq_jitter = cfg["freq"] * rng.uniform(0.95, 1.05)

    acc = np.zeros((window_size, 3), dtype=np.float32)
    gyro = np.zeros((window_size, 3), dtype=np.float32)

    for ch in range(3):
        # Primary harmonic
        harmonic1 = cfg["acc_amp"][ch] * np.sin(2 * np.pi * freq_jitter * t + phase_jitter + ch * 0.5)
        # Secondary harmonic (kinetic overtones)
        harmonic2 = 0.25 * cfg["acc_amp"][ch] * np.sin(4 * np.pi * freq_jitter * t + phase_jitter)
        noise = rng.normal(0, cfg["noise_std"], size=window_size)
        acc[:, ch] = cfg["acc_offset"][ch] + harmonic1 + harmonic2 + noise

        # Gyroscope rotational profile
        g_harmonic1 = cfg["gyro_amp"][ch] * np.cos(2 * np.pi * freq_jitter * t + phase_jitter + ch * 0.7)
        g_harmonic2 = 0.25 * cfg["gyro_amp"][ch] * np.cos(4 * np.pi * freq_jitter * t + phase_jitter)
        g_noise = rng.normal(0, cfg["noise_std"] * 0.8, size=window_size)
        gyro[:, ch] = cfg["gyro_offset"][ch] + g_harmonic1 + g_harmonic2 + g_noise

    return acc, gyro


class HARDataset(Dataset):
    """
    PyTorch Dataset providing paired IMU modalities:
    acc: (3, 128)
    gyro: (3, 128)
    label: scalar int [0..5]
    """
    def __init__(self, num_samples_per_class: int = 500, window_size: int = 128, seed: int = 42):
        super().__init__()
        self.window_size = window_size
        self.acc_data = []
        self.gyro_data = []
        self.labels = []

        rng = np.random.default_rng(seed)

        for act_idx in range(len(ACTIVITY_NAMES)):
            for _ in range(num_samples_per_class):
                acc, gyro = generate_window(act_idx, window_size=window_size, rng=rng)
                # Store as (channels, time) for Conv1D: (3, 128)
                self.acc_data.append(acc.T)
                self.gyro_data.append(gyro.T)
                self.labels.append(act_idx)

        self.acc_data = np.array(self.acc_data, dtype=np.float32)
        self.gyro_data = np.array(self.gyro_data, dtype=np.float32)
        self.labels = np.array(self.labels, dtype=np.int64)

        # Standardize features (Z-score normalization)
        self.acc_mean = np.mean(self.acc_data, axis=(0, 2), keepdims=True)
        self.acc_std = np.std(self.acc_data, axis=(0, 2), keepdims=True) + 1e-6
        self.gyro_mean = np.mean(self.gyro_data, axis=(0, 2), keepdims=True)
        self.gyro_std = np.std(self.gyro_data, axis=(0, 2), keepdims=True) + 1e-6

        self.acc_data = (self.acc_data - self.acc_mean) / self.acc_std
        self.gyro_data = (self.gyro_data - self.gyro_mean) / self.gyro_std

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.acc_data[idx]),
            torch.from_numpy(self.gyro_data[idx]),
            torch.tensor(self.labels[idx], dtype=torch.long)
        )
