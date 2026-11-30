# MSAI635 robot demo

[Watch or download the two-minute demo](MSAI635_Robot_Demo.mp4).

From the repository root, regenerate the video from the recorded simulator states:

```sh
python -m pip install gymnasium matplotlib numpy pyyaml imageio-ffmpeg
python demo/case_study.py --repo . --out demo_render
```

The first segment uses the same scripted Right command in three actuator contexts.
The ABA segment plays matched greedy DDQN rollouts from a seed-1 rerun at +500
post-switch training steps. The rerun differs numerically from the archived pilot.
Both evaluation charts use the original repository CSVs. The ABD segment shows
archived evaluation curves.
