"""Apply quadratic linear and rotational drag to eel body segments.

Parameters: model and body_names identify the bodies; ct, cn, and c_rot set tangential, normal, and rotational drag coefficients."""

import numpy as np
import mujoco

# Compute drag in each body frame and apply it in world coordinates.
class Hydrodynamics:

    def __init__(self, model, body_names, ct=0.5, cn=15.0, c_rot=2.0):
        self.model = model
        self.body_names = body_names
        self.body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in body_names]

        self.ct = ct
        self.cn = cn
        self.c_rot = c_rot

    def apply_drag(self, data):
        for b_id in self.body_ids:

            w_global = data.cvel[b_id][:3]
            v_global = data.cvel[b_id][3:6]

            R = data.xmat[b_id].reshape(3, 3)

            v_local = R.T @ v_global
            w_local = R.T @ w_global

            f_local = np.zeros(3)
            f_local[0] = -self.ct * abs(v_local[0]) * v_local[0]
            f_local[1] = -self.cn * abs(v_local[1]) * v_local[1]
            f_local[2] = -self.cn * abs(v_local[2]) * v_local[2]

            t_local = -self.c_rot * abs(w_local) * w_local

            f_local = np.clip(f_local, -100.0, 100.0)
            t_local = np.clip(t_local, -20.0, 20.0)

            f_global = R @ f_local
            t_global = R @ t_local

            data.xfrc_applied[b_id][:3] = f_global
            data.xfrc_applied[b_id][3:6] = t_global
