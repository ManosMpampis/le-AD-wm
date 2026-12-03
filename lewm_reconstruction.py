"""Run a two-phase experiment, defaulting to mirrored reconstruction."""

from pathlib import Path

from lewm import argument_parser, main, resolve_experiment
from utils.checkpointing import BEST_CHECKPOINT


def run(args):
    if args.score_checkpoint or args.resume:
        return main(args)
    experiment = resolve_experiment(args)
    pretrain, second_phase = experiment["phases"].values()
    options = {"minimum_window": experiment["minimum_window"]}
    if args.phase == pretrain["phase"] or args.stage == "pretrain":
        return main(args, phase_config=pretrain, final_evaluation=False, **options)
    if args.phase and args.phase != second_phase["phase"]:
        raise ValueError(f"unknown phase {args.phase!r}")
    source = Path(pretrain["dir"]) / BEST_CHECKPOINT
    framework = second_phase["framework"]
    stages = (framework.get(role, {}) for role in ("backbone", "encoder"))
    sources = [stage.get("pretrained_from") for stage in stages if stage.get("Pretrain")]
    external = args.pretrained_from or second_phase.get("pretrained_from") or (sources and all(sources))
    if not (external or args.phase or args.resume is not None or args.score or args.stage == "score"):
        source = main(args, phase_config=pretrain, final_evaluation=False, **options)
    return main(args, phase_config=second_phase, phase_source=source, **options)


if __name__ == "__main__":
    config = Path(__file__).resolve().parent / "configs/smd_reconstruction.yml"
    run(argument_parser("Two-phase LeWM experiment", default_config=config).parse_args())
