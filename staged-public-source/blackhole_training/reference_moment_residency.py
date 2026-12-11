"""Optional diagnostic-only reference moment residency; not a native optimizer.

Only AdamW first/second moments move. The capturable step, parameters, gradients,
native packed state and optimizer mathematics are never changed here. Call only
at an ALREADY synchronized step boundary; restore before optimizer use. No
silicon equivalence or allocation improvement is implied by CPU tests.
"""
import torch


class ReferenceMomentResidency:
    def __init__(self, optimizer, *, transfer=None):
        self.optimizer = optimizer
        self.transfer = transfer or (lambda value, device: value.detach().to(device=device, copy=True))
        self._pending = None

    def evict(self):
        if self._pending is not None:
            raise ValueError("reference moments already offloaded")
        prepared = []
        seen = set()
        for group in self.optimizer.param_groups:
            if group.get("amsgrad", False):
                raise ValueError("only two-moment AdamW is supported")
            for parameter in group["params"]:
                if id(parameter) in seen:
                    raise ValueError("duplicate optimizer parameter")
                seen.add(id(parameter))
                state = self.optimizer.state.get(parameter)
                if not state:
                    raise ValueError("moments must be initialized before offload")
                if set(state) != {"step", "exp_avg", "exp_avg_sq"}:
                    raise ValueError("unexpected reference optimizer state")
                for key in ("exp_avg", "exp_avg_sq"):
                    value = state[key]
                    if not isinstance(value, torch.Tensor) or value.requires_grad:
                        raise ValueError("moments must be non-autograd tensors")
                    if value.shape != parameter.shape or value.dtype != parameter.dtype:
                        raise ValueError("reference moment geometry or dtype differs")
                    if value.device != parameter.device:
                        raise ValueError("reference moments are not on parameter device")
                    host = self.transfer(value, torch.device("cpu"))
                    if host.device.type != "cpu" or host.dtype != value.dtype or host.shape != value.shape:
                        raise ValueError("host transfer changed moment metadata")
                    prepared.append((state, key, state["step"], value.device, host))
        if not prepared:
            raise ValueError("empty reference optimizer")
        # Stage all transfers before mutating mappings. A failed transfer leaves
        # the existing optimizer mappings intact; it is not a partial eviction.
        for state, key, step, device, host in prepared:
            state[key] = host
        self._pending = prepared
        return dict(moment_tensors=len(prepared),
                    host_bytes=sum(host.numel()*host.element_size() for *_, host in prepared),
                    scope="reference_moment_residency_not_native_optimizer")

    def restore(self):
        if self._pending is None:
            raise ValueError("reference moments have not been offloaded")
        restored = []
        for state, key, step, device, host in self._pending:
            if state.get(key) is not host or state.get("step") is not step:
                raise ValueError("offloaded reference optimizer state was replaced")
            value = self.transfer(host, device)
            if value.device != device or value.dtype != host.dtype or value.shape != host.shape:
                raise ValueError("device transfer changed moment metadata")
            restored.append((state, key, value))
        # Restoration is likewise transactional with respect to state mappings.
        for state, key, value in restored:
            state[key] = value
        self._pending = None
