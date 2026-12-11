"""Generate traveling-wave joint targets with coupled oscillators.

Parameters: num_joints sets the oscillator count; amplitude, frequency, phase_lag, and coupling_weight control the wave; dt is the integration step."""

import numpy as np

# Couple oscillators to produce a traveling wave.
class CPGNetwork:
    def __init__(self, num_joints=7):
        """
        Initialize the CPG (Central Pattern Generator) network for the eel.
        For an eel with an 8-segment body, 7 joints need to be driven.
        """
        self.num_joints = num_joints

        self.amplitude = np.ones(num_joints) * 0.5
        self.frequency = 1.0

        self.phase_lag = np.pi / 4.0

        self.coupling_weight = 10.0

        self.phases = np.array([-i * self.phase_lag for i in range(num_joints)])
        self.joint_targets = np.zeros(num_joints)

    def set_parameters(self, amplitude, frequency, phase_lag):
        if isinstance(amplitude, (float, int)):
            self.amplitude = np.ones(self.num_joints) * amplitude
        else:
            self.amplitude = np.array(amplitude)

        self.frequency = frequency
        self.phase_lag = phase_lag

    def step(self, dt, frequency=None, amplitude=None):
        if frequency is not None:
            self.frequency = frequency
        if amplitude is not None:
            if isinstance(amplitude, (float, int)):
                self.amplitude = np.ones(self.num_joints) * amplitude
            else:
                self.amplitude = np.array(amplitude)

        target_phase_diff = np.zeros((self.num_joints, self.num_joints))
        for i in range(self.num_joints):
            for j in range(self.num_joints):
                target_phase_diff[i, j] = (j - i) * (-self.phase_lag)

        d_phases = np.zeros(self.num_joints)
        for i in range(self.num_joints):
            omega = 2 * np.pi * self.frequency
            coupling_term = 0.0
            for j in range(self.num_joints):
                if i != j:
                    coupling_term += self.coupling_weight * np.sin(
                        self.phases[j] - self.phases[i] - target_phase_diff[i, j]
                    )
            d_phases[i] = omega + coupling_term

        self.phases += d_phases * dt
        self.phases = np.mod(self.phases + np.pi, 2 * np.pi) - np.pi
        self.joint_targets = self.amplitude * np.sin(self.phases)

        return self.joint_targets

# Plot a short sequence of joint targets.
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    cpg = CPGNetwork(num_joints=7)
    dt = 0.0125
    steps = int(3.0 / dt)

    history = [[] for _ in range(7)]

    for _ in range(steps):
        targets = cpg.step(dt)
        for i in range(7):
            history[i].append(targets[i])

    time_axis = np.linspace(0, 3.0, steps)

    plt.figure(figsize=(12, 6))
    colors = plt.cm.viridis(np.linspace(0, 1, 7))

    for i in range(7):
        plt.plot(time_axis, history[i], label=f"Joint {i}", color=colors[i], linewidth=2)

    plt.title("CPG Outputs for 7 Joints (1 Full Traveling Wave)")
    plt.xlabel("Time (s)")
    plt.ylabel("Target Angle (rad)")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True)
    plt.tight_layout()
    plt.show()
