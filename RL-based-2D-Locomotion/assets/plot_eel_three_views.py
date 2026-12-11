#!/usr/bin/env python3
"""Render top, side, and front views of the eel model.

Parameters: --xml selects the model, --output-dir selects the output directory, and --dpi sets image resolution."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

def save_view(image, path, dpi):

    plt.imsave(path, image, dpi=dpi)

# Render physical and visual geometry from three orthographic views.
def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, default=here / "eel_8dof.xml")
    parser.add_argument("--output-dir", type=Path, default=here / "eel_views")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = mujoco.MjModel.from_xml_path(str(args.xml.resolve()))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"car{i}")
           for i in range(1, 9)]
    if any(i < 0 for i in ids):
        raise ValueError("The XML must contain bodies car1 through car8")
    head, tail = data.xpos[ids[0]].copy(), data.xpos[ids[-1]].copy()
    centre = (head + tail) / 2
    span = np.linalg.norm(head - tail) + 0.6
    model.vis.global_.offwidth, model.vis.global_.offheight = 2000, 1000
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ocean_floor")
    if floor >= 0:
        model.geom_group[floor] = 5

    views = [("top", "(a) Top view", 90, -90, centre, span),
             ("side", "(b) Side view", 90, 0, centre, span),
             ("front", "(c) Front view", 180, 0, head, 1.5)]
    with mujoco.Renderer(model, height=1000, width=2000) as renderer:
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        for mode, geom_group in [("skin", 2), ("physical", 0)]:
            options = mujoco.MjvOption()
            options.geomgroup[:] = 0
            options.geomgroup[geom_group] = 1
            options.sitegroup[:] = 0
            rendered = []
            for name, label, azimuth, elevation, target, distance in views:
                camera = mujoco.MjvCamera()
                camera.type = mujoco.mjtCamera.mjCAMERA_FREE
                camera.lookat[:] = target
                camera.azimuth, camera.elevation = azimuth, elevation
                camera.distance, camera.orthographic = distance, 1
                renderer.update_scene(data, camera=camera, scene_option=options)
                rgb = renderer.render().copy()
                renderer.enable_depth_rendering()
                depth = renderer.render().copy()
                renderer.disable_depth_rendering()
                # Use depth to isolate the model against a white background.
                mask = depth < depth.max() * 0.999
                rgb[~mask] = 255
                ys, xs = np.nonzero(mask)
                if not len(xs):
                    raise RuntimeError(f"No geometry visible in {mode} {name}")
                pad = max(6, int(max(np.ptp(xs), np.ptp(ys)) * 0.02))
                image = rgb[max(0, ys.min()-pad):min(rgb.shape[0], ys.max()+pad+1),
                            max(0, xs.min()-pad):min(rgb.shape[1], xs.max()+pad+1)]
                save_view(image, args.output_dir / f"{mode}_{name}.png", args.dpi)
                rendered.append((label, image))

            # The front view is enlarged and does not share the other views' scale.
            fig = plt.figure(figsize=(85/25.4, 71/25.4), facecolor="white")
            gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.4],
                                  left=0.04, right=0.96, top=0.98,
                                  bottom=0.04, hspace=0.25)
            for i, (label, image) in enumerate(rendered):
                ax = fig.add_subplot(gs[i])
                ax.imshow(image, interpolation="antialiased")
                ax.set_axis_off()
                ax.set_title(label, fontsize=8, family="serif", pad=2)
            for suffix in ("png", "pdf"):
                out = args.output_dir / f"eel_{mode}_three_views.{suffix}"
                fig.savefig(out, dpi=args.dpi, facecolor="white")
                print(f"Saved: {out.resolve()}")
            plt.close(fig)
    print("Individual views: skin_top/side/front.png and physical_top/side/front.png")

if __name__ == "__main__":
    main()
