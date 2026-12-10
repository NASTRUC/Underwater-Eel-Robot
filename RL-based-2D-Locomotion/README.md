Both transcripts and trained model weights are saved in this project file.

The training goes through 2 phases:

- turning only;
- turning + speeding

To retrain the model, run train1.py train2.py separately.

To activate the eel control simulation, run evaluate.py, when the Mujoco environment finish loading, control the eel movement with keyboard button up, down, left and right.

change the value of TEST_PHASE in line 18 to try different stage of control, 1=only turning control, can only use button left and right, the speed will maintain 0.3; 2=final stage, can use all button and control speeding and turning together or at the same time.

The models are in file ./saved_models:

- phase1_model is for model trained only through the first training phase of turning training, which can only control the turning
- final_model is the best model saved after all trained well, can control both turning and speeding.

The required toolbox are all in requirement.txt.

use:

```
pip install -r requirements.txt
```

to install all at the same time.
