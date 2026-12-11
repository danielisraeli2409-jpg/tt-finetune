"""Arguments for the unchanged historical audit-worker frontend.

Kept free of the installed library's imports so the original qualified source
environment can still execute its already prepared numerical programs.
"""


def worker_arguments(context, operation, mode, stage, card):
    arguments = [operation, mode, '--controller', context.controller_name,
                 '--stage', str(stage), '--card', str(card)]
    if context.prepared_execution is not None:
        arguments += ['--prepared-execution', str(context.prepared_execution)]
    return arguments
