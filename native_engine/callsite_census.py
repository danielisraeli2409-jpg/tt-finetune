"""Read the original exact-callsite census one proposal at a time."""

import json
from pathlib import Path


_PAIR_HEADER = b'  "pairs": [\n'


def callsite_index(path):
    """Retain ordered callsite identities and offsets into the complete report."""
    with Path(path).open('rb') as stream:
        header = bytearray()
        while line := stream.readline():
            if line == _PAIR_HEADER:
                break
            if line.startswith(b'  "pairs": []'):
                return json.loads(header + line + stream.read()), {}
            header.extend(line)
        else:
            raise ValueError('Original exact-callsite report has no pair roster')

        pairs, offsets = [], {}
        while line := stream.readline():
            if line == b'  ],\n':
                break
            if line != b'    {\n':
                raise ValueError('Unexpected original callsite pair boundary')
            start = stream.tell() - len(line)
            identity = bytearray(line)
            while (line := stream.readline()) != b'      "proposal": {\n':
                if not line:
                    raise ValueError('Original callsite identity is incomplete')
                identity.extend(line)
            while (line := stream.readline()) not in (b'    },\n', b'    }\n'):
                if not line:
                    raise ValueError('Original callsite proposal is incomplete')
            pair = json.loads(identity.rstrip().removesuffix(b',') + b'}')
            pairs.append(pair)
            offsets[id(pair)] = start, stream.tell() - start - (2 if line.endswith(b',\n') else 1)
        else:
            raise ValueError('Original exact-callsite pair roster is incomplete')
        report = json.loads(header + b'  "pairs": [],\n' + stream.read())
    report['pairs'] = pairs
    return report, offsets


def selected_callsite_pairs(path, pairs, offsets):
    """Recover the complete original proposal for each selected callsite pair."""
    with Path(path).open('rb') as stream:
        for identity in pairs:
            start, size = offsets[id(identity)]
            stream.seek(start)
            pair = json.loads(stream.read(size))
            if {name: value for name, value in pair.items() if name != 'proposal'} != identity:
                raise ValueError('Original callsite proposal disagrees with its indexed identity')
            yield pair
