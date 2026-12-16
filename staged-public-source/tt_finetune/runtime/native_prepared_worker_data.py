"""Original prepared-frame binding for the native training worker."""


def bind_prepared_worker_data(original_dataset, *, frames, epoch_frames, windows, window_data,
                              data_plan, eval_frames, evaluation, planned_sequences=()):
    class SourcePreparedDataset:
        def __init__(self, base, *, validation=False):
            self.base = base
            self.validation = validation
            self.frames = eval_frames if validation else frames
            self.epochs = {0: tuple(range(len(eval_frames)))} if validation else epoch_frames

        def __getattr__(self, name):
            return getattr(self.base, name)

        def get_dataloader(self):
            return self.get_dataloader_for_epoch(0)

        def get_dataloader_for_epoch(self, epoch):
            return [{k: v.clone() for k, v in self.frames[index].items()}
                    for index in self.epochs.get(epoch, ())]

        def batch_count_for_epoch(self, epoch):
            return len(self.epochs.get(epoch, ()))

        def _prepared_dense_frame_windows(self):
            if self.validation or not windows or any(
                    len(w.frame_indices) != w.divisor or w.divisor <= 0 for w in windows):
                raise ValueError("Dense retirement requires verified microbatch windows")
            return tuple(tuple(tuple(self.frames[i]["input_ids"].shape) for i in w.frame_indices)
                         for w in windows)

        def _prepared_single_frame_update_geometries(self):
            if self.validation or any(window.divisor != 1 for window in windows):
                raise ValueError('Dense scratch retirement requires one prepared training frame per update')
            return tuple(tuple(self.frames[window.frame_indices[0]]['input_ids'].shape)
                         for window in windows)

        def pipeline_report(self, epoch=0):
            value = self.base.pipeline_report(epoch=epoch)
            # Legacy rows are metadata only. Describe the literal batches
            # actually consumed, including real smaller tails and S variants.
            value['batching']={**value.get('batching',{}),
                'batch_sizes':sorted({int(frame['input_ids'].shape[0])for frame in self.frames})}
            observed = sorted({int(frame['input_ids'].shape[1]) for frame in self.frames})
            value['bucketing']={**value['bucketing'], 'planned_physical_sequence_buckets':observed}
            if planned_sequences:
                # A bounded resume may use only a suffix of the admitted
                # geometry plan. Keep its canonical optimizer ABI and budget.
                if not self.validation:
                    value['bucketing']['planned_physical_sequence_buckets'] = list(planned_sequences)
                value['bucketing']['boundaries'] = list(planned_sequences)
            value["native_compiler_input_transport"] = dict(
                literal_prepared_batches=True, legacy_shuffle_not_consumed=True,
                prepared_plan=(evaluation['data_plan'] if self.validation else data_plan),
                split=('validation' if self.validation else 'train'),
                steps=(0 if self.validation else len(windows)),
                microbatches=len(self.frames),
                update_windows=(None if self.validation else window_data))
            return value

    def dataset(*args, **kwargs):
        validation = kwargs.get('split', 'train') == 'validation'
        if validation and evaluation is None:
            raise ValueError('Source requested undeclared held-out data')
        return SourcePreparedDataset(original_dataset(*args, **kwargs), validation=validation)

    return dataset
