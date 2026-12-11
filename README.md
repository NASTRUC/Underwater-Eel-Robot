# Come and meet our cute eel robot!

![Eel robot](image1.png)

This is an 8 segments eel swimming in an underwater environment in Mujoco.

It will swim under your command simply by pressing ⬆️, ⬇️, ⬅️, ➡️ button，controlling:

- Speed up, +0.02 (in current direction) each time press ⬆️
- Slow down, -0.02 (in current direction) each time press ⬇️
- Turn left, 0.08 rad (based on current global eel head quaternions direction) each time press ⬅️
- Turn right, 0.08 rad each time press ➡️

### Try this by running evaluate.py, don’t forget to install requirements first.

Pay attention that since the training is done in 2 phases, you need to set to phase 2 to run the full simulation. Phase 1 only contains turning control, where speed will maintain 0.3.

### This may seems simple,”I’ve done this many times in video games”, you think. Yet the essential is pretty different.

In video games, the fish is not actually swimming. Only a swimming animation is played with several hitting, water oscillation animations when certain displacement logic is followed, which means the tail is not actually motivating the body, not a physical process and cannot be transferred to reality.

However, for our little eel robot, it survives restricted physical water environment training, managed to cooperate all segments and joints, to drive itself to make use of the liquid dragging force to swim smoothly like a real eel , as well as closely follow the keyboard command, responding rapidly to turn, speed or do both.

### This is realised by reinforcement training, which trained the eel to learn what parameters to choose when doing each locomotion and replace the manual tuning.

And this method can be actually used in practical situation for real robots with only a little more hyperparameter debugging.

The control method is designed as PPO + CPG, PPO is a reinforcement baseline, and CPG is a central control law helping the segments to move in a certain rhythm. The network send command to CPG and offsets to each joint, and then CPG gives command to joint to corporate with the offsets.

```mermaid
flowchart LR
    PPO["PPO"] --> F["Frequency"]
    PPO --> A["Amplitude"]
    PPO --> O["Offsets"]
    F --> C["CPG"]
    A --> C
    P["Phase lag"] --> C
    C --> B["Joint targets"]
    B --> U["Control"]
    O --> U
    U --> ACT["Position actuator"]
    ACT --> T["Torque"]
    T --> J["Joints"]
    J --> V["Angular velocity"]
    classDef eel fill:#fff880,stroke:none,color:#241d00;
    class PPO,F,A,O,C,P,B,U,ACT,T,J,V eel;
```

The eel robot actually swims under this physical structure:

![Eel physical structure](image2.png)

The cute look is just a zero weight skin to attract you (unfortunately, the most effective model for practical use is always not cute).

### Please refer to [README.md](RL-based-2D-Locomotion/README.md) within the code file to learn how to use our algorithm.


related paper [https://doi.org/10.5281/zenodo.25090718](https://doi.org/10.5281/zenodo.25090718)
