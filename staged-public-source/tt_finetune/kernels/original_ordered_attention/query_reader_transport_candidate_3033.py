"""Compose two reader-only candidates; all arithmetic and resources fixed."""
import hashlib
from pathlib import Path
from .query_chunk_output_schedule_2944 import OutputQueryChunkForward, OutputQueryChunkBackward
from .query_chunk_boolean_mask_cache_3001 import transform as cached
from .query_reader_complete_overwrite_3014 import transform as complete_overwrite


class ReaderTransportForward(OutputQueryChunkForward):
    def program(self):
        return complete_overwrite(self,cached(self,super().program()))

    def identity(self):
        return hashlib.sha256((super().identity()+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()).encode()).hexdigest()


class ReaderTransportBackward(OutputQueryChunkBackward):
    def program(self):
        return complete_overwrite(self,cached(self,super().program()))

    def identity(self):
        return hashlib.sha256((super().identity()+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()).encode()).hexdigest()
