"""Literal original Reader recognition; only its page dispatch changes."""
from pathlib import Path
source = Path(__file__).with_name('batched_nll_alias_selector13450.py').read_text()
source = source.replace('batched_nll_alias_pages13446', 'batched_nll_compact_pages13526')
source = source.replace('SKIP_UNCHANGED_PAGES_ONLY_WHEN_ACTUAL_PREVIOUS_EQUALS_OUTPUT',
                        'COMPACT_PAGE_DISPATCH_ONLY_WHEN_ACTUAL_PREVIOUS_EQUALS_OUTPUT')
exec(compile(source, str(Path(__file__).resolve()), 'exec'))
