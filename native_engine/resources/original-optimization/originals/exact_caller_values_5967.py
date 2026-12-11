"""HOST value propagation through source-bound functions, separate from aliasing."""
from caller_value_generations_5927 import CallerValues
from full_word_value_contracts_5964 import contract
from full_writer_value_graph_5965 import graph
from decoder_retention_effects_4068 import generic_key
from inspect_shared_backward_model_5829 import summarize


class ExactCallerValues(CallerValues):
    def __init__(self, program, docs):
        super().__init__(program, docs)
        for bid, doc in docs.items():
            for root in doc['programs']:
                for op in root['operations']:
                    c = contract(op)
                    if c:
                        self.known[generic_key(op)] = {k: c[k] for k in ('reads', 'writes', 'unused_ports')}
        for bid, doc in docs.items():
            for index, root in enumerate(doc['programs']):
                if not root.get('private', False):
                    self.effects[bid, index] = summarize(root, self.known)

    def execute(self, event, scope, inject_write_to=None):
        captured = self.snapshot(event) if event['kind'] == 'submit' else None
        super().execute(event, scope, inject_write_to=inject_write_to)
        if captured is None or (event['binary_id'], event['program']) in self.functions:
            return
        root = self.docs[event['binary_id']]['programs'][event['program']]
        values = graph(root, event['inputs'], scope, overrides=captured)
        # Alias invalidation has already run above. Publishing a returned value
        # conveys data equality only, never storage identity or early retirement.
        for ref, cell in zip(root['outputs'], event['outputs'], strict=True):
            gid = ref['global_id']
            if gid in values['values']:
                self.values[cell] = values['values'][gid]
