Both transcripts and trained model weights are saved in this project file.

The training goes through 2 phases:

- Turning only
- Turning + speeding

To retrain the model, run `train1.py` and `train2.py` separately.

To activate the eel control simulation, run `evaluate.py`. When the MuJoCo environment finishes loading, control the eel movement with the up, down, left, and right arrow keys.

Change the value of `TEST_PHASE` to try different stages of control:

- `1`: Turning control only. Use the left and right arrow keys; the target speed is 0.3.
- `2`: The final stage. Use all four arrow keys to control speed and turning.

The models are in `./saved_models`:

- `phase1_model` is trained through the first phase and controls turning.
- `final_model` is trained through both phases and controls turning and speed.

Install the required dependencies with:

```bash
pip install -r requirements.txt
```
