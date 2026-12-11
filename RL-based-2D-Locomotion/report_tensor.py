"""Summarize training metrics from a TensorBoard event file. also use only for reporting

Parameters: tb_log_dir selects the directory searched for event files; the final 10% of returns and last 50 loss values determine summary metrics."""

import os
import numpy as np
from tensorboard.backend.event_processing import event_accumulator

# Read scalar logs and calculate return and loss summaries.
def extract_training_metrics(tb_log_dir):

    event_files = []
    for root, dirs, files in os.walk(tb_log_dir):
        for file in files:
            if "events.out.tfevents" in file:
                event_files.append(os.path.join(root, file))

    if not event_files:
        raise FileNotFoundError(f"No TensorBoard event file found in {tb_log_dir}.")

    event_file = sorted(event_files)[-1]
    ea = event_accumulator.EventAccumulator(event_file)
    ea.Reload()

    try:
        returns = ea.Scalars("rollout/ep_rew_mean")
        steps = [r.step for r in returns]
        values = [r.value for r in returns]
    except KeyError:
        print("Scalar 'rollout/ep_rew_mean' not found; check the log metric names.")
        return

    total_steps = steps[-1]

    last_10_percent_idx = int(len(values) * 0.9)
    final_mean_return = np.mean(values[last_10_percent_idx:])
    final_std_return = np.std(values[last_10_percent_idx:])

    target_threshold = 0.8 * np.max(values)
    steps_to_threshold = None
    for s, v in zip(steps, values):
        if v >= target_threshold:
            steps_to_threshold = s
            break

    final_value_loss = np.nan
    if "train/value_loss" in ea.Tags()["scalars"]:
        v_losses = [r.value for r in ea.Scalars("train/value_loss")]
        final_value_loss = np.mean(v_losses[-50:])

    final_entropy = np.nan
    if "train/entropy_loss" in ea.Tags()["scalars"]:
        entropies = [r.value for r in ea.Scalars("train/entropy_loss")]
        final_entropy = np.mean(entropies[-50:])

    print("==================================================")
    print(" Training quantitative metrics")
    print("==================================================")
    print(f"1. Total environment steps : {total_steps:,} Steps")
    print(f"2. Final asymptotic return   : {final_mean_return:.2f} ± {final_std_return:.2f}")
    print(f"3. Steps to 80% of maximum reward  : {steps_to_threshold:,} Steps" if steps_to_threshold else "3. Steps to 80% of maximum reward: threshold not reached")
    print(f"4. Final value loss    : {final_value_loss:.4f}")
    print(f"5. Final policy entropy    : {final_entropy:.4f}")
    print("==================================================")

    return {
        "total_steps": total_steps,
        "final_mean_return": final_mean_return,
        "final_std_return": final_std_return,
        "steps_to_80%": steps_to_threshold,
        "final_value_loss": final_value_loss,
        "final_entropy": final_entropy
    }

if __name__ == "__main__":

    TB_LOG_DIR = "./logs"
    extract_training_metrics(TB_LOG_DIR)
