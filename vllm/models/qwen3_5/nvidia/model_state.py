# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.5's model runner state when `decode_backend=latency_specialized`
selects the specialized decode: the hybrid (GDN + attention) state, unchanged,
plus the lifecycle of the specialized decode."""

from vllm.logger import init_logger
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

from .specialized_decode.runtime import fault, take_drafts
from .specialized_decode.runtime.decode import bind_kv, check_model

logger = init_logger(__name__)


class Qwen3_5ModelState(MambaHybridModelState):
    """Builds the specialized decode once the weights are loaded (before memory
    profiling and CUDA graph capture), and binds it to the KV cache after the
    hybrid state has set up its own (ReplaySSM planners, prefix-cache state
    copies)."""

    # The fused head (`hopper/head`), when the policy selects it.
    _fused_head = None

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        language_model = (
            model.get_language_model()
            if hasattr(model, "get_language_model")
            else model
        )
        self.backbone = language_model.model
        # The MTP drafter, loaded before the model state, plans its FULL
        # graphs with the target's policy: both are checked, then built.
        drafters = take_drafts()
        check_model(
            self.backbone, self.backbone.specialized_decode_config, drafters, model
        )
        decode = self.backbone.build_specialized_decode()
        self.drafts = [draft.build_specialized_decode(decode) for draft in drafters]

    def custom_sampler(self, sampler):
        """The fused lm_head + top-k + sampling/verification on the steps its
        policy entry (`head`) selects; the stock samplers otherwise. Runs
        before memory profiling, so its kernels are compiled by then."""
        from .specialized_decode.hopper.head.runner import install_fused_head

        custom = install_fused_head(
            self.vllm_config,
            self.model,
            self.device,
            sampler,
            policy=self.backbone.specialized_decode.policy,
        )
        if custom is None:  # the policy keeps the stock head
            return super().custom_sampler(sampler)
        self._fused_head = custom[0].fused_head
        return custom

    def select_sample_hidden_states(self, hidden_states, input_batch):
        if self._fused_head is not None:
            self._fused_head.begin(input_batch)
        return super().select_sample_hidden_states(hidden_states, input_batch)

    def compute_sample_logits(self, hidden_states):
        head = self._fused_head
        if head is not None and head.serve(hidden_states):
            # The head keeps the step's top-k keys; the samplers it installed
            # read them instead of logits.
            return hidden_states.new_empty((hidden_states.shape[0], 0))
        return super().compute_sample_logits(hidden_states)

    def check_fault(self):
        # Once per step, after its outputs were copied: a specialized decode
        # kernel that gave up a wait has written the fault record. The record
        # stays set, so a fault in this step's drafter (which runs after the
        # output copy is enqueued) raises at the next step's check, before
        # any token verified against its drafts is returned.
        fault.check()

    def initialize_kv_cache(self, kv_cache_config, block_tables):
        super().initialize_kv_cache(kv_cache_config, block_tables)
        bind_kv(self.backbone.specialized_decode, self.drafts)

    def capture_inner_cudagraphs(self, *args, **kwargs):
        super().capture_inner_cudagraphs(*args, **kwargs)
        # Runs after the model's decode graphs are captured.
        decode = self.backbone.specialized_decode
        logger.info("Qwen3.5 specialized decode: %s", decode.coverage())
        for line in decode.stage_coverage():
            logger.info("Qwen3.5 specialized decode: %s", line)
