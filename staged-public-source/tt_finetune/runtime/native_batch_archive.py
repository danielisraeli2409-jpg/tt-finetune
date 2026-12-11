"""Bounded immutable final batches for one-shot Native training inputs.

This is input staging, not another execution backend or unrestricted streaming.
No tokenization, packing, masking or optimizer arithmetic is repeated on replay.
"""
from copy import deepcopy
import fcntl,itertools,json,shutil,uuid
from pathlib import Path
from types import SimpleNamespace

from ..text_data.core import DataContractError,atomic_file,dumps,identity
from ..text_data.planning import BatchCursor,TextBatch
from ..text_data.tokenization import tokenizer_identity
from .native_input_tape import digest


class ArchiveCursor(BatchCursor):
    def actual_epoch_end(self):
        if not self.at_epoch_end():return False
        receipt=self.plan.metadata.get('origin_epoch_boundary')
        if receipt is not None:
            if (receipt.get('contract')!='ACTUAL_ORIGIN_EPOCH_END_AFTER_ARCHIVE_V1'
                    or type(receipt.get('complete'))is not bool):
                raise DataContractError('Prepared archive origin epoch-boundary receipt changed')
            return receipt['complete']
        if self.plan.metadata.get('bound',{}).get('source_exhausted')is True:return True
        raise DataContractError('A truncated batch archive EOF is not an observed original epoch boundary')

    def state_dict(self):
        value=super().state_dict();value['prepared_batch_archive']=dict(self.plan.archive_identity)
        return value


class PreparedBatchArchive:
    """Replay only the sealed recorded epoch; never recycle a truncated stream."""
    def __init__(self,archive_identity,tokenizer):
        self.archive_identity=dict(archive_identity)
        path=Path(archive_identity['path']).resolve(strict=True)
        if digest(path)!=archive_identity['sha256']:
            raise DataContractError('Prepared batch archive manifest changed')
        metadata=json.loads(path.read_text());self.metadata=metadata
        if metadata.get('schema')!='tt-prepared-batch-archive-v1':
            raise DataContractError('Unknown prepared batch archive schema')
        relative=Path(metadata['payload']['path'])
        if relative.is_absolute()or'..'in relative.parts:
            raise DataContractError('Prepared batch archive payload escapes its root')
        payload=(path.parent/relative).resolve(strict=True)
        if not payload.is_relative_to(path.parent):
            raise DataContractError('Prepared batch archive payload escapes through a symlink')
        if payload.stat().st_size!=metadata['payload']['bytes']or digest(payload)!=metadata['payload']['sha256']:
            raise DataContractError('Prepared batch archive payload changed')
        self._tokenizer_identity=tokenizer_identity(tokenizer)
        if self._tokenizer_identity!=metadata['tokenizer_identity']:
            raise DataContractError('Prepared batch archive tokenizer changed')
        self.tokenizer=tokenizer;self.payload=payload;self.manifest=path
        self.max_seq_length=metadata['geometry']['max_seq_length']
        self.batch_size=metadata['geometry']['batch_size'];self.accumulation=metadata['geometry']['accumulation']
        self.config=SimpleNamespace(**metadata['input_configuration'])
        self.sample_limit=self.token_limit=None
        self.dataset=SimpleNamespace(replayable=True,finite=True,count=None,
            original_source_replayable=metadata['origin_source_replayable'])
        self.fingerprint=identity(dict(archive=self.archive_identity,origin=metadata['origin_plan_fingerprint']))
        self.contract=dict(schema='tt-prepared-batch-archive-v1',origin=metadata['origin_plan_contract'],
            archive=self.archive_identity,scope='bounded_staged_training',batch_count=metadata['batch_count'])

    def _verify_seal(self):
        if digest(self.manifest)!=self.archive_identity['sha256']:
            raise DataContractError('Prepared batch archive manifest changed')
        if (self.payload.stat().st_size!=self.metadata['payload']['bytes']
                or digest(self.payload)!=self.metadata['payload']['sha256']):
            raise DataContractError('Prepared batch archive payload changed')
        if tokenizer_identity(self.tokenizer)!=self._tokenizer_identity:
            raise DataContractError('Prepared batch archive tokenizer changed')

    def _batches(self,epoch):
        self._verify_seal()
        if type(epoch)is not int or epoch!=self.metadata['epoch']:
            raise DataContractError('Prepared batch archive has no recorded next epoch; truncated inputs cannot be recycled')
        prefix='0'*64;count=0
        with self.payload.open()as source:
            for line in source:
                row=json.loads(line);count+=1
                if row['epoch']!=epoch or row['batch_cursor']!=count:
                    raise DataContractError('Prepared batch archive order changed')
                batch=TextBatch(**row['batch']);prefix=identity([prefix,batch.to_dict()])
                if row['prefix_sha256']!=prefix:
                    raise DataContractError('Prepared batch archive prefix changed')
                yield batch
        if count!=self.metadata['batch_count']or prefix!=self.metadata['final_prefix_sha256']:
            raise DataContractError('Prepared batch archive extent/prefix is incomplete')

    def batches(self,*,epoch=None,state=None):
        self._verify_seal()
        if state is not None:
            if state.get('prepared_batch_archive')!=self.archive_identity:
                raise DataContractError('Saved data cursor belongs to another batch archive')
            epoch=state['epoch']if epoch is None else epoch
        return ArchiveCursor(self,epoch=self.metadata['epoch']if epoch is None else epoch,state=state)

    def native_inputs(self,contract,**kwargs):
        from .native_prepared_data import PreparedNativeInputs
        return PreparedNativeInputs(self,contract,**kwargs)

    def inspect(self,*,max_records=1000,preview=2,preview_tokens_limit=64,**_):
        from ..text_data.tokenization import TokenizedSample,preview_tokens
        if max_records<1 or preview<0 or preview_tokens_limit<0:
            raise DataContractError('Invalid bounded prepared-batch inspection limits')
        examples=[];seen=useful=physical=supervised=0
        for batch in self._batches(self.metadata['epoch']):
            for index,ids in enumerate(batch.input_ids):
                if seen==max_records:break
                seen+=1;physical+=len(ids);useful+=sum(batch.attention_mask[index])
                supervised+=sum(value!=-100 for value in batch.labels[index][1:])
                if len(examples)<preview:
                    sample=TokenizedSample(ids,batch.labels[index],batch.attention_mask[index],
                        batch.position_ids[index],batch.segment_ids[index],batch.provenance[index])
                    examples.append(dict(source=sample.provenance,format='prepared_batch',
                        rendered=self.tokenizer.decode(ids[:batch.lengths[index]],skip_special_tokens=False),
                        processing=dict(scope='actual_staged_batch_row',boundary=batch.boundary,
                            original_raw_record_reconstruction_claimed=False),
                        tokens=preview_tokens(sample,self.tokenizer)[:preview_tokens_limit]))
            if seen==max_records:break
        return dict(scope='bounded_staged_training',batch_count=self.metadata['batch_count'],
            geometry=deepcopy(self.metadata['geometry']),origin_source_replayable=self.metadata['origin_source_replayable'],
            archive=dict(self.archive_identity),unrestricted_streaming=False,examples=examples,
            records_inspected=seen,record_scope='actual_staged_batch_rows',
            useful_tokens=useful,physical_tokens=physical,supervised_tokens=supervised,
            plan_fingerprint=self.fingerprint,raw_source_records_recreated=False)


def stage_batches(plan,directory,*,max_batches,max_bytes,allow_short=False,purpose='training',observe_epoch_end=False):
    """Read final batches once, bounding worker jobs before a one-shot source."""
    finite_bound=(plan.dataset.finite or getattr(plan,'sample_limit',None)is not None
                  or getattr(plan,'token_limit',None)is not None)
    if ((max_batches is None and not (allow_short and finite_bound))
            or (max_batches is not None and (type(max_batches)is not int or max_batches<1))
            or type(max_bytes)is not int or max_bytes<1 or type(allow_short)is not bool
            or purpose not in ('training','evaluation')or type(observe_epoch_end)is not bool):
        raise DataContractError('Batch archive needs explicit positive batch/byte bounds')
    origin_tokenizer=tokenizer_identity(plan.tokenizer)
    if origin_tokenizer!=plan._tokenizer_identity:
        raise DataContractError('Tokenizer changed after the original preparation plan')
    origin_fingerprint=plan.fingerprint
    origin_contract=deepcopy(plan.contract)
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    with (directory.parent/'.batch-archive-writer.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        payload=directory/'batches.jsonl';prefix='0'*64;count=0;total=0;exhausted=False
        bounded=getattr(plan,'_bounded_batches',None)
        origin_end=None;read_ahead=0
        batch_bound=max_batches+1 if observe_epoch_end and max_batches is not None else max_batches
        stream=iter(bounded(0,max_batches=batch_bound)if callable(bounded)else plan._batches(0))
        try:
            with atomic_file(payload,overwrite=False)as output:
                for index in (itertools.count(1)if max_batches is None else range(1,max_batches+1)):
                    try:batch=next(stream)
                    except StopIteration as error:
                        if allow_short:exhausted=True;break
                        raise DataContractError('One-shot source ended before the requested bounded training inputs')from error
                    count=index
                    document=batch.to_dict();prefix=identity([prefix,document])
                    line=dumps(dict(epoch=0,batch_cursor=count,batch=document,prefix_sha256=prefix))+'\n'
                    size=len(line.encode());total+=size
                    if total>max_bytes:
                        raise DataContractError('Prepared batch archive exceeds its explicit disk byte budget')
                    if shutil.disk_usage(directory).free<size+1024**3:
                        raise OSError('HOST RESOURCE LIMIT: prepared input archive needs its data plus 1 GiB free disk reserve')
                    output.write(line)
                if observe_epoch_end:
                    if exhausted:origin_end=True
                    else:
                        try:next(stream)
                        except StopIteration:origin_end=True;exhausted=True
                        else:origin_end=False;read_ahead=1
        finally:
            close=getattr(stream,'close',None)
            if close is not None:close()
        if plan.fingerprint!=origin_fingerprint or tokenizer_identity(plan.tokenizer)!=origin_tokenizer:
            raise DataContractError('Source/tokenizer identity changed during batch staging')
        if count==0:raise DataContractError('Prepared batch archive has no actual batches')
        metadata=dict(schema='tt-prepared-batch-archive-v1',scope='bounded_staged_'+purpose,
            origin_plan_fingerprint=origin_fingerprint,origin_plan_contract=origin_contract,
            origin_source_replayable=plan.dataset.replayable,tokenizer_identity=origin_tokenizer,
            geometry=dict(max_seq_length=plan.max_seq_length,batch_size=plan.batch_size,accumulation=plan.accumulation),
            input_configuration=dict(prefetch_batches=plan.config.prefetch_batches,pad_to_multiple_of=plan.config.pad_to_multiple_of),
            payload=dict(path=payload.name,sha256=digest(payload),bytes=payload.stat().st_size),
            epoch=0,batch_count=count,final_prefix_sha256=prefix,
            bound=dict(requested_microbatches=max_batches,stop_reason=('source_exhausted'if exhausted else'requested_scope_staged'),source_exhausted=exhausted),
            original_external_stream_recreation_supported=False)
        if observe_epoch_end:
            metadata['origin_epoch_boundary']=dict(contract='ACTUAL_ORIGIN_EPOCH_END_AFTER_ARCHIVE_V1',
                complete=origin_end,extra_prepared_source_batches_read=read_ahead,
                read_ahead_is_NOT_cursor_or_training_progress=True)
        path=directory/'archive.json'
        manifest_text=dumps(metadata)+'\n'
        manifest_bytes=len(manifest_text.encode())
        if total+manifest_bytes>max_bytes:
            raise DataContractError('Prepared batch archive manifest exceeds its explicit disk byte budget')
        if shutil.disk_usage(directory).free<manifest_bytes+1024**3:
            raise OSError('HOST RESOURCE LIMIT: prepared archive manifest needs 1 GiB free disk reserve')
        with atomic_file(path,overwrite=False)as output:output.write(manifest_text)
    return PreparedBatchArchive(dict(path=str(path.resolve()),sha256=digest(path)),plan.tokenizer)


def prepare_bounded_native_source(trainer,plan):
    if plan.dataset.replayable:return plan
    from .native_launch import cache_root,launch_profile
    if trainer._backend_name=='blackhole_xla'or launch_profile(trainer.args)is None:return plan
    directory=cache_root(trainer.args)/'native/data-archives'/uuid.uuid4().hex
    directory.parent.mkdir(parents=True,exist_ok=True)
    budget=shutil.disk_usage(directory.parent).free-1024**3
    if budget<1:raise OSError('HOST RESOURCE LIMIT: no safe disk headroom for bounded input staging')
    if trainer.args.max_steps is None:
        from .native_finite_source import seal_finite_source
        return seal_finite_source(plan,directory,max_bytes=budget)
    if type(trainer.args.max_steps)is not int or trainer.args.max_steps<1:
        raise DataContractError('A one-shot source needs a finite update horizon for bounded Native input staging')
    return stage_batches(plan,directory,max_batches=trainer.args.max_steps*plan.accumulation,max_bytes=budget,
        observe_epoch_end=(trainer.args.eval_strategy=='epoch'or trainer.args.save_strategy=='epoch'))


def prepare_bounded_native_evaluation(trainer,plan):
    """Seal a one-shot held-out source once, separate from training archives."""
    if plan.dataset.replayable:return plan
    from .native_launch import cache_root
    directory=cache_root(trainer.args)/'native/evaluation-archives'/uuid.uuid4().hex
    directory.parent.mkdir(parents=True,exist_ok=True)
    budget=shutil.disk_usage(directory.parent).free-1024**3
    if budget<1:raise OSError('HOST RESOURCE LIMIT: no safe disk headroom for held-out staging')
    return stage_batches(plan,directory,max_batches=trainer.args.max_eval_batches,max_bytes=budget,
                         allow_short=True,purpose='evaluation')
