"""Original query-group arithmetic reading sequence-linear shared statistics.

The Q/dY inputs, output ownership, ordered reductions, masks, CBs and precision
remain those of the qualified query group. Only three read-only NoC page IDs
and their external full-statistics port extents change.
"""
import copy,hashlib
from dataclasses import dataclass
from pathlib import Path
from .query_reader_invariant_L1_3111 import ReaderTransportBackward

@dataclass(frozen=True)
class FullStatisticsQueryBackward(ReaderTransportBackward):
    def __post_init__(self):
        super().__post_init__()
        if self.phase not in('dq','dkdv'):
            raise ValueError('FULL_STATISTICS_ONLY_FOR_EXISTING_QUERY_ADJOINTS')

    @property
    def statistics_shape(self):
        g=self.geometry
        return(g.batch_size*g.heads*g.tokens,32)

    def program(self):
        original=super().program();result=copy.deepcopy(original);g=self.geometry
        body=result['kernels'][0]['cpp_source']
        for source in('maxima','inverses','corrections'):
            lines=[line for line in body.splitlines()if f'noc.async_read({source},'in line]
            assert len(lines)==1 and lines[0].count('{.page_id=qrow}')==1,'STATISTICS_READ_OWNER_CHANGED'
            line,=lines
            updated=line.replace('{.page_id=qrow}',f'{{.page_id=group*st+{g.query_start//32}u+qi}}')
            assert body.count(line)==1;body=body.replace(line,updated)
        result['kernels'][0]['cpp_source']=body
        assert result['kernels'][1:]==original['kernels'][1:]
        assert {k:v for k,v in result.items()if k!='kernels'}=={k:v for k,v in original.items()if k!='kernels'}
        # Q-last-pop and all NoC barriers/cache-address ownership stay literal.
        for token in('noc.async_read(', 'noc.async_read_barrier();','reserve_back(','push_back(','pop_front(','wait_front('):
            assert body.count(token)==original['kernels'][0]['cpp_source'].count(token)
        return result

    def identity(self):
        return hashlib.sha256((super().identity()+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()+
            'FULL_STATISTICS_READ_ONLY_PAGE_OFFSET_V1').encode()).hexdigest()
