"""Record real simulator transitions and render the MSAI635 case study."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
CONFIG = "configs/synthetic_v2/learned_replay_recurrence_pilot.yaml"
ABA_CURVE = "results/synthetic_v2/learned_replay_recurrence_pilot/A2_recovery_curve.csv"
ABD_CURVE = "results/synthetic_v2/novelty_support_pilot/D_adaptation_curve.csv"
ACTIONS = ("No-op", "Left", "Right", "Down", "Up")
COLORS = ("#1f77b4", "#cc5500", "#23803b", "#8856a7")
METHODS = {"recent": "Recent Replay", "learned": "Learned Relevance",
           "oracle": "Oracle Relevance", "support": "Support-Aware Replay"}
BACKGROUND = "white"
CHECKPOINT_STEP = 500
EVAL_SEED = 70_010_000


def load_environment(repo):
    sys.path.insert(0, str(repo.resolve()))
    from src.environments.rotated_actuator import HiddenRotatedActuatorEnv
    cfg = yaml.safe_load((repo / CONFIG).read_text(encoding="utf8"))
    return HiddenRotatedActuatorEnv, cfg


def record(environment, cfg, context, seed, controller, label, limit=None):
    env = environment(cfg["contexts"], context_name=context, **cfg["environment"])
    state, _ = env.reset(seed=seed)
    initial = state.tolist()
    steps = []
    try:
        for step in range(1, (limit or env.max_episode_steps) + 1):
            action = controller(state, step)
            next_state, reward, terminated, truncated, _ = env.step(action)
            steps.append(dict(step=step, state=state.tolist(), action=action,
                              next_state=next_state.tolist(), reward=reward,
                              terminated=terminated, truncated=truncated))
            state = next_state
            if terminated or truncated:
                break
    finally:
        env.close()
    return dict(label=label, context=context, rotation=cfg["contexts"][context]["rotation_deg"],
                seed=seed, initial_state=initial, steps=steps)


def right(_state, _step):
    return 2


def noop(_state, _step):
    return 0


def load_controller(checkpoint, repo):
    import torch
    from src.agents.networks import QNetwork
    base = yaml.safe_load((repo / "configs/base.yaml").read_text(encoding="utf8"))
    network = QNetwork(4, 5, base["agent"]["hidden_sizes"])
    network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    network.eval()

    @torch.inference_mode()
    def greedy(state, _step):
        return int(network(torch.as_tensor(state).unsqueeze(0)).argmax(dim=1).item())
    return greedy


def read_curve(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def verified_aba(environment, cfg, repo, reproduction, output):
    historical = {r["method"]: r for r in read_curve(repo / ABA_CURVE)
                  if int(r["phase_step"]) == CHECKPOINT_STEP}
    rerun = {r["method"]: r for r in read_curve(reproduction / "results/A2_recovery_curve.csv")
             if int(r["phase_step"]) == CHECKPOINT_STEP}
    panels = []
    checks = []
    for method in ("recent", "learned", "oracle"):
        controller = load_controller(reproduction / "checkpoints" / f"{method}.pt", repo)
        episodes = [record(environment, cfg, "A", EVAL_SEED + i, controller, METHODS[method])
                    for i in range(cfg["isolation"]["eval_episodes"])]
        returns = [sum(row["reward"] for row in ep["steps"]) for ep in episodes]
        metrics = dict(eval_return_mean=np.mean(returns), eval_return_sd=np.std(returns),
                       eval_safety_termination_fraction=np.mean(
                           [ep["steps"][-1]["terminated"] for ep in episodes]))
        for metric, observed in metrics.items():
            prior = float(historical[method][metric])
            reproduced = float(rerun[method][metric])
            checks.append(dict(method=method, metric=metric, historical=prior,
                               reproduced=reproduced, loaded_policy=float(observed),
                               historical_delta=reproduced - prior))
            if not np.isclose(observed, reproduced, rtol=1e-6, atol=1e-5):
                raise ValueError(f"{method}: loaded policy disagrees with rerun for {metric}")
        panels.append(episodes[0])
        (output / f"aba_{method}_all_episodes.json").write_text(json.dumps(episodes, indent=2))
    (output / "aba_verification.json").write_text(json.dumps(checks, indent=2))
    return panels, checks


def trajectory_panel(ax, run, step, scale, color, *, scripted=False):
    from matplotlib.patches import Circle, FancyBboxPatch

    steps = run["steps"][:step]
    xy = np.asarray([run["initial_state"]] + [row["next_state"] for row in steps])[:, :2]
    x, y = xy[-1]
    ax.set(facecolor="white", xlim=(-scale, scale), ylim=(-scale, scale), aspect="equal")
    ax.tick_params(colors="#404040", labelsize=8)
    ax.grid(color="#cacaca", alpha=.55, linewidth=.6)
    ax.axhline(0, color="#777777", linewidth=.8)
    ax.axvline(0, color="#777777", linewidth=.8)
    ax.scatter(0, 0, marker="+", s=100, color="#222222", linewidth=1.35, zorder=5)
    ax.plot(*xy.T, color=color, linewidth=1.7, alpha=.88, zorder=3)
    ax.scatter(*xy[0], s=20, facecolors="none", edgecolors=color, zorder=4)
    radius = scale * .035
    ax.add_patch(FancyBboxPatch((x-radius, y-radius), radius*2, radius*2,
                               boxstyle=f"round,pad=0,rounding_size={radius*.32}",
                               facecolor=color, linewidth=1, edgecolor="#222222", zorder=6))
    ax.add_patch(Circle((x, y), radius*.28, color="#222222", zorder=7))
    label = (f"Context {run['context']}  /  {run['rotation']:.0f}°" if scripted
             else run["label"])
    ax.set_title(label, color=color, fontsize=12, loc="left", pad=8)
    last = steps[-1] if steps else None
    action = ACTIONS[last["action"]] if last else "—"
    reward = sum(row["reward"] for row in steps)
    noop_fraction = sum(row["action"] == 0 for row in steps) / len(steps) if steps else 0
    stop = ("  ·  Safety stop" if last and last["terminated"] else
            "  ·  Episode limit" if last and last["truncated"] else "")
    ax.text(0, -.12, f"Step {len(steps):03d}   ·   {action}{stop}\n"
            f"Distance {np.hypot(x,y):.2f}   ·   Return {reward:.1f}"
            + (f"\nNo-op {noop_fraction:.0%}" if not scripted else ""), color="#252525",
            transform=ax.transAxes, va="top", fontsize=9, linespacing=1.4)


def draw_comparison(fig, panels, step, title, subtitle, footer, scripted=False):
    if not 1 <= len(panels) <= 4:
        raise ValueError("Expected one to four rollouts")
    fig.clear()
    fig.text(.055, .92, title, fontsize=22, color="#222222", weight="normal")
    fig.text(.055, .86, subtitle, fontsize=11, color="#454545")
    fig.text(.055, .045, footer, fontsize=10, color="#454545")
    all_positions = [value for run in panels for row in run["steps"]
                     for value in row["next_state"][:2]]
    all_positions += [value for run in panels for value in run["initial_state"][:2]]
    scale = max(1.25, max(map(abs, all_positions)) * 1.1)
    if len(panels) == 4:
        boxes = [[.22 + col*.35, .53 - row*.38, .21, .23]
                 for row in range(2) for col in range(2)]
        fig.texts[-1].set_position((.055, .022))
    elif len(panels) == 1:
        boxes = [[.30, .27, .40, .51]]
    else:
        gap = .30 if len(panels) == 3 else .4
        boxes = [[(1-gap*len(panels))/2 + i*gap + .015, .27, gap-.03, .48]
                 for i in range(len(panels))]
    for box, run, color in zip(boxes, panels, COLORS):
        trajectory_panel(fig.add_axes(box), run, step, scale, color, scripted=scripted)


def draw_curve(fig, rows, title, subtitle, footer, highlight=None):
    fig.clear()
    fig.text(.08, .90, title, fontsize=22, color="#222222", weight="normal")
    fig.text(.08, .84, subtitle, fontsize=11, color="#454545")
    ax = fig.add_axes([.12, .23, .76, .52], facecolor="white")
    names = {row["method"] for row in rows}
    ordered = [name for name in METHODS if name in names]
    ordered.extend(sorted(names - METHODS.keys()))
    method_colors = dict(zip(METHODS, COLORS))
    for name in ordered:
        color = method_colors.get(name, "#d2d9e5")
        points = sorted((int(r["phase_step"]), float(r["eval_return_mean"]))
                        for r in rows if r["method"] == name)
        if points:
            ax.plot(*zip(*points), color=color, linewidth=2, label=METHODS.get(
                name, name.replace("_", " ").title()))
    if highlight is not None:
        ax.axvline(highlight, color="#777777", alpha=.65, linestyle="--", linewidth=1)
    ax.grid(alpha=.22)
    ax.tick_params(colors="#333333")
    ax.set_xlabel("Training steps after the switch", color="#222222")
    ax.set_ylabel("Mean episode return", color="#222222")
    ax.legend(facecolor="white", labelcolor="#222222", framealpha=.9, fontsize=9)
    fig.text(.08, .065, footer, fontsize=10, color="#454545")


def export_video(output, demo, aba, aba_rows, abd_rows, checks):
    from imageio_ffmpeg import write_frames
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12.8, 7.2), dpi=100, facecolor=BACKGROUND)
    canvas = FigureCanvasAgg(fig)
    fps = 12
    video = write_frames(str(output), (1280, 720), fps=fps, codec="libx264",
                         pix_fmt_out="yuv420p", macro_block_size=1,
                         output_params=["-movflags", "+faststart"])
    video.send(None)

    def scene(seconds, draw, updates=1):
        frames = seconds * fps
        for index in range(updates):
            draw(index)
            canvas.draw()
            pixels = np.asarray(canvas.buffer_rgba())[:, :, :3].tobytes()
            repeats = (index + 1) * frames // updates - index * frames // updates
            for _ in range(repeats):
                video.send(pixels)

    try:
        scene(28, lambda i: draw_comparison(fig, demo, i, "Actuator rotation",
              "Same initial state and repeated Right command",
              "Scripted input. Cross marks target. Open circle marks start.", True), 19)
        if aba:
            drift = max((abs(row["historical_delta"]) for row in checks), default=float("inf"))
            footer = ("Development seed 1  /  A2 checkpoint at +500 training steps  /  "
                      "matched first evaluation seed  /  one episode per method")
            if drift > .001:
                footer = ("Seed 1 rerun. "
                          "Same evaluation seed for all three policies.")
            scene(46, lambda i: draw_comparison(fig, aba, i*2, "A → B → A: policy playback",
                  "Greedy DDQN at 500 steps after the switch", footer), 101)
        scene(16 if aba else 35, lambda _: draw_curve(fig, aba_rows, "A → B → A: evaluation return",
              "Original pilot, seed 1",
              "Recovery steps: Oracle 300  ·  Learned 400  ·  Recent 1,500", 500))
        scene(30, lambda _: draw_curve(fig, abd_rows, "A → B → D: evaluation return",
              "Original pilot, new actuator rotation of 180°",
              "Recovery steps: Recent 1,500  ·  Learned 8,000"))
    finally:
        video.close()


def live(env, cfg, repo, checkpoints):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.widgets import Button, RadioButtons

    fig = plt.figure(figsize=(10, 6), facecolor=BACKGROUND)
    fig.text(.05, .91, "Rotated actuator live demo", size=22, color="#222222", weight="normal")
    fig.text(.05, .84, "Choose context and controller, then run a matched-seed episode.",
             color="#454545")
    ax = fig.add_axes([.29, .24, .65, .55])
    contexts = RadioButtons(fig.add_axes([.05, .60, .20, .17], facecolor="#dae7f6"), ("A", "B", "D"))
    controllers = {"Right (scripted)": (right, 18), "No-op (scripted)": (noop, 18)}
    if checkpoints:
        for method in METHODS:
            path = checkpoints / f"{method}.pt"
            if path.is_file():
                controllers[METHODS[method]] = (load_controller(path, repo), None)
    options = RadioButtons(fig.add_axes([.05, .30, .20, .25], facecolor="#dae7f6"), tuple(controllers))
    button = Button(fig.add_axes([.05, .19, .20, .065]), "Run episode")
    animation = None

    def start(_event):
        nonlocal animation
        if animation:
            animation.event_source.stop()
        name = options.value_selected
        controller, limit = controllers[name]
        rollout = record(env, cfg, contexts.value_selected, EVAL_SEED, controller, name, limit)
        scale = max(1.25, max(abs(v) for row in rollout["steps"] for v in row["next_state"][:2])*1.1,
                    max(map(abs, rollout["initial_state"][:2]))*1.1)
        scale = max(scale, 12.5 if limit else cfg["environment"]["safety_radius"])

        def frame(step):
            ax.clear()
            trajectory_panel(ax, rollout, step, scale, COLORS[0])
            ax.set_title(f"{name}  /  {rollout['context']} {rollout['rotation']:.0f}°",
                         color=COLORS[0], loc="left")
        animation = FuncAnimation(fig, frame, frames=len(rollout["steps"])+1,
                                  interval=55, repeat=False)
        fig.canvas.draw_idle()

    button.on_clicked(start)
    start(None)
    plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--reproduction", type=Path)
    parser.add_argument("--rollouts", type=Path, default=HERE / "video_rollouts.json")
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    environment, cfg = load_environment(args.repo)
    if args.live:
        live(environment, cfg, args.repo, args.checkpoints)
        return
    args.out.mkdir(exist_ok=True, parents=True)
    demo = [record(environment, cfg, context, EVAL_SEED, right, "Scripted Right", 18)
            for context in ("A", "B", "D")]
    aba, checks = [], []
    if not args.reproduction and args.rollouts.is_file():
        saved = json.loads(args.rollouts.read_text(encoding="utf-8"))
        demo = saved["scripted_actuator_demonstration"]
        aba = saved["aba_policy_demonstration"]
        checks = saved.get("verification", [])
    if args.reproduction:
        aba, checks = verified_aba(environment, cfg, args.repo, args.reproduction, args.out)
    (args.out / "video_rollouts.json").write_text(json.dumps(
        {"scripted_actuator_demonstration": demo, "aba_policy_demonstration": aba, "verification": checks}, indent=2))
    export_video(args.out / "MSAI635_Robot_Demo.mp4", demo, aba,
                 read_curve(args.repo / ABA_CURVE), read_curve(args.repo / ABD_CURVE), checks)


if __name__ == "__main__":
    main()
