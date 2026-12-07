"""Run an ordered experiment, defaulting to mirrored reconstruction."""

from pathlib import Path

from lewm import argument_parser, main, resolve_experiment
from utils.checkpointing import BEST_CHECKPOINT


def _has_external_source(args, phase):
    if args.pretrained_from or phase.get("pretrained_from"):
        return True
    framework = phase["framework"]
    stages = (framework.get(role, {}) for role in ("backbone", "encoder"))
    sources = [stage.get("pretrained_from") for stage in stages if stage.get("Pretrain")]
    return bool(sources) and all(sources)


def run(args):
    """Run phases in order with the first phase as the default transfer source."""
    if args.score_checkpoint or args.resume:
        return main(args)
    experiment = resolve_experiment(args)
    phases = experiment["phases"]
    pretrain, *later = phases.values()
    options = {"minimum_window": experiment["minimum_window"]}
    if args.stage == "pretrain" or (later and args.phase == pretrain["phase"]):
        return main(args, phase_config=pretrain, final_evaluation=False, **options)

    source = Path(pretrain["dir"]) / BEST_CHECKPOINT
    if args.phase or not later or args.resume is not None or args.score or args.stage == "score":
        name = args.phase or (later[-1] if later else pretrain)["phase"]
        if name not in phases:
            raise ValueError(f"unknown phase {name!r}")
        return main(args, phase_config=phases[name], phase_source=source if later else None, **options)

    if not all(_has_external_source(args, phase) for phase in later):
        source = main(args, phase_config=pretrain, final_evaluation=True, **options)
    for phase in later:
        best_path = main(args, phase_config=phase, phase_source=source, **options)
    return best_path


if __name__ == "__main__":
    config = Path(__file__).resolve().parent / "configs/smd_reconstruction.yml"
    run(argument_parser("Multi-phase LeWM experiment", default_config=config).parse_args())
