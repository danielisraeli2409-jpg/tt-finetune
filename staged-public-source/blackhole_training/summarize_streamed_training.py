"""Validate internal evolving evidence without claiming public API acceptance."""
import argparse
import json
from pathlib import Path


FIELDS = ('raw_gradients','clipped_gradients','parameters','first_moment','second_moment')


def summarize(report, *, minimum_steps=20):
    if minimum_steps < 1:
        raise ValueError('minimum_steps must be positive')
    if report.get('scope') != 'internal_streamed_training_not_public_acceptance':
        raise ValueError('unexpected qualification scope')
    if report.get('comparison_contract') != 'byte_identical_with_finite_values':
        raise ValueError('value equality alone does not establish byte identity')
    if report.get('candidate_only') is not False:
        raise ValueError('candidate-only smoke is not exactness evidence')
    if report.get('completed') is not True or report.get('stage') != 'complete':
        raise ValueError('training did not complete; partial rows are not completed steps')
    steps = report.get('steps',[])
    if len(steps) < minimum_steps:
        raise ValueError('too few evolving steps')
    authority_names = None
    def exact(value):
        return value.get('exact') is True and value.get('bit_exact') is True and value.get('finite') is True and value.get('mismatches') == 0
    for index,row in enumerate(steps,1):
        if row.get('step') != index or not exact(row.get('loss_comparison',{})):
            raise ValueError(f'nonconsecutive or inexact loss at step {index}')
        sequence = row.get('selected_sequence_bucket')
        allowed = report.get('physical_sequence_buckets',[report['physical_sequence']])
        if sequence not in allowed:
            raise ValueError(f'physical sequence mismatch at step {index}')
        if 'physical_sequence_buckets' in report and (
            row.get('worker_input_shape') != [1,sequence] or
            row.get('native_sequence_bucket') != sequence or
            row.get('physical_tokens') != sequence
        ):
            raise ValueError(f'selected bucket and native worker shape differ at step {index}')
        comparisons = row.get('comparisons',{})
        if set(comparisons) != set(FIELDS):
            raise ValueError(f'incomplete comparison categories at step {index}')
        for field in FIELDS:
            values = comparisons[field]
            names = set(values)
            if authority_names is None:
                authority_names = names
            if not names or names != authority_names or not all(exact(v) for v in values.values()):
                raise ValueError(f'incomplete or inexact {field} at step {index}')
    return dict(scope=report['scope'],public_api_accepted=False,model=report['model'],
        rank=report['rank'],alpha=report['alpha'],use_rslora=report['use_rslora'],
        physical_sequence=None if 'physical_sequence_buckets' in report else report['physical_sequence'],
        executed_sequence_buckets=sorted({s['selected_sequence_bucket'] for s in steps}),
        dataset=report['dataset'],
        exact_steps=len(steps),exact_tensors_per_category=len(authority_names),
        categories=list(FIELDS),losses=[s['loss'] for s in steps])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path)
    parser.add_argument('--minimum-steps',type=int,default=20)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.report.read_text()),minimum_steps=args.minimum_steps),indent=2))


if __name__ == '__main__':
    main()
