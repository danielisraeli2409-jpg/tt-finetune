"""The existing source-typed, zero-safe scheduled TT AdamW expression.

Do not replace it with epsilon/LR transforms: zero LR still evolves moments
and counters and performs the original signed parameter update expression.
"""


def scheduled_adamw_parameter_step(parameter, gradient, exp_avg, exp_avg_sq, step,
                                 learning_rate_field, *, beta1, beta2, epsilon, weight_decay):
    step.add_(1)
    if weight_decay != 0:
        parameter.mul_(1 - learning_rate_field * weight_decay)
    exp_avg.lerp_(gradient, 1 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
    bias_correction1 = 1 - beta1**step
    bias_correction2 = 1 - beta2**step
    normalized_update = (exp_avg / bias_correction1) / ((exp_avg_sq / bias_correction2).sqrt() + epsilon)
    parameter.add_(learning_rate_field * normalized_update, alpha=-1.0)
