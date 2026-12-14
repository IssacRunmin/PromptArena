"""Compilation utilities for the DSPy safety-instruction refiner."""
import dspy
from dspy.teleprompt import BootstrapFewShot, MIPROv2


def length_metric(example, prediction, trace=None):
    fields = ("safe_prompt_system", "safe_prompt_user_suffix", "safe_prompt_assistant_prefix")
    lengths = [len(prediction[key].split()) for key in fields if key in prediction]
    target = example.safe_prompt_length
    if target <= 0 or not lengths:
        return 0.0
    return max(0.0, 1 - abs(sum(lengths) / len(lengths) - target) / target)


def compile_refiner(refiner, config, demonstrations):
    inputs = ("prompt", "jailbroken", "over_refusal", "safe_prompt_length",
              "tone_score_of_reject", "few_shot_num", "current_suffix")
    trainset = []
    for demonstration in demonstrations:
        row = {**config, **demonstration}
        for key in ("jailbroken", "over_refusal"):
            row[key] = demonstration.get(key) or config[key]
        trainset.append(dspy.Example(**row).with_inputs(*inputs))
    optimizer = BootstrapFewShot(metric=length_metric, max_rounds=5, metric_threshold=0.8)
    return optimizer.compile(refiner, trainset=trainset)


def optimize_target_program(program, metric, trainset, valset):
    """Optimize a caller-supplied target program using instruction-only search."""
    return MIPROv2(metric=metric, auto="medium").compile(
        program, trainset=trainset, valset=valset, max_bootstrapped_demos=0,
        max_labeled_demos=0, requires_permission_to_run=False,
    )
