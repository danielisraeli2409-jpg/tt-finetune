"""Installed safe-reference primals: reported inputs, one local joint layer.

Reuse the existing typed checkpoint lease and reverse-order rematerialization.
No local replay output becomes a neighboring layer input or the head input.
The accepted short SDPA/global-JOINT numerical contract remains separate.
"""
import torch
from .dense_centered_compiled_replay import CenteredCompiledReplay,CenteredReplaySelection
from .dense_joint_checkpoint_lifetime import DenseJointCheckpointLifetime,REPORTED_INPUT_REPLAY_SCHEDULE


class CenteredSafeReportedInputLifetime(DenseJointCheckpointLifetime):
    _forward_phase='reported'
    _checkpoint_schedule=REPORTED_INPUT_REPLAY_SCHEDULE
    _ready_at_finish=False

    def __init__(self,replay):
        selection=replay.profile.selection
        if (not isinstance(replay,CenteredSafeReportedReplay)
                or not isinstance(selection,CenteredReplaySelection)
                or selection.reference_attention_family!='safe_streamed'
                or selection.attention_memory_policy!='two_axis_native_loop_candidate'
                or not isinstance(selection.physical_memory,dict)
                or selection.physical_memory.get('replay_checkpoint_schedule')!=REPORTED_INPUT_REPLAY_SCHEDULE):
            raise ValueError('reported centered lifetime requires its actual selected safe replay')
        super().__init__(replay)

    def provenance(self):
        result=super().provenance()
        result['contract']=REPORTED_INPUT_REPLAY_SCHEDULE
        result['captured_reported_inputs']=result.pop('captured_joint_inputs')
        result['retained_reported_inputs']=result.pop('retained_joint_inputs')
        result.pop('inputs_are_original_joint_NOT_reported_SDK')
        result.pop('original_joint_final_hidden_preserved')
        result.update(inputs_are_actual_reported_NOT_global_joint=True,
            reported_final_hidden_preserved=True,local_joint_outputs_propagated_to_neighbors=False)
        return result


class CenteredSafeReportedReplay(CenteredCompiledReplay):
    def build_checkpoint_lifetime(self,memory):
        if memory.get('replay_checkpoint_schedule')!=REPORTED_INPUT_REPLAY_SCHEDULE:
            raise ValueError('safe centered reference requires its reported-input physical lifetime')
        return CenteredSafeReportedInputLifetime(self)

    @torch.no_grad()
    def forward_hidden(self,hidden):
        e=self.engine;shape=tuple(hidden.shape);physical=e.packed.shape
        batch=physical.batch_size;expected=(batch*physical.sequence_length,physical.hidden_features)
        if (shape not in (expected,(batch,physical.sequence_length,expected[-1]))
                or hidden.device!=e.device or hidden.dtype!=e.optimizer_state.dtype
                or self.profile.phase!='reported' or e._pending_shape is not None
                or e._pending_gradients is not None or e.chain._pending or e.chain._failed
                or self.ready or self.head_ready or self.float_top is not None):
            raise RuntimeError('safe centered reported forward requires a healthy idle generation')
        self.input_hidden=hidden;self.parameters=e.optimizer_state
        lifetime=self.joint_checkpoint_lifetime
        lifetime.begin(hidden)
        try:
            rows=e.packed.trainable_pages.shape[0]
            result=e.chain.forward_hidden(hidden.reshape(expected),e.optimizer_state[:rows],save_backward=True)
            e._pending_shape=shape
            self.replay_hidden=result.reshape(shape)
            lifetime.finish(self.replay_hidden)
            return self.replay_hidden
        except BaseException:
            e.chain._failed=True;e._pending_shape=None;self.ready=False
            raise

    @torch.no_grad()
    def recompute_hidden(self,hidden):
        e=self.engine;lifetime=self.joint_checkpoint_lifetime
        if (hidden is not self.input_hidden or self.ready or self.head_ready
                or self.profile.phase!='reported' or self.parameters is not e.optimizer_state
                or self.replay_hidden is None or e._pending_shape is None
                or not e.chain._pending or e.chain._failed or lifetime.state!='ready'
                or lifetime.active is not None or lifetime.parameters is not self.parameters):
            raise RuntimeError('safe centered head requires its complete unchanged reported inputs')
        self.ready=True;self.replay_calls+=1
        return self.replay_hidden

    def provenance(self):
        result=super().provenance()
        result['reported_input_checkpoint_lifetime']=result.pop('joint_checkpoint_lifetime')
        result.update(reported_final_hidden_preserved=True,global_joint_decoder_forward_calls=0,
            local_joint_outputs_propagated_to_neighbors=False)
        return result
