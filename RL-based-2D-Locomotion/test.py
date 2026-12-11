"""Run an untrained eel model with a central pattern generator in the MuJoCo viewer. Can ignore, notice this is not evaluate transcript

Parameters: num_joints sets the oscillator count; the CPG step uses one hundredth of the model timestep."""

import mujoco
import mujoco.viewer
import numpy as np
from controllers.cpg_network import CPGNetwork

# Load the model and drive its joints with the CPG.
model = mujoco.MjModel.from_xml_path('assets/eel_8dof.xml')
data = mujoco.MjData(model)

eel_cpg = CPGNetwork(num_joints=7)

# Advance the simulation and synchronize the viewer.
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        step_start = data.time

        joint_targets = eel_cpg.step(dt=model.opt.timestep/100)

        data.ctrl[0:7] = joint_targets

        mujoco.mj_step(model, data)

        viewer.sync()

        pos = data.qpos[:2]
        vel = data.qvel[:2]

print(f"Final X vel: {data.qvel[0]}")
print(f"Final Y vel: {data.qvel[1]}")
print(f"Final ? vel: {data.qvel[2]}")
