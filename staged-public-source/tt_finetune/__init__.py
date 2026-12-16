"""Public training and CPU text-data APIs, loaded only when requested.

Importing text preparation never imports torch, PJRT or a device runtime.
Historical engine entry points still activate their bundled runtime lazily.
"""

from importlib import import_module

__version__ = "0.3.1"
_EXPORTS = {
    "APICompatibilityWarning": ("api_config", "APICompatibilityWarning"),
    "AdapterConfig": ("config", "AdapterConfig"),
    "CompileBucket": ("config", "CompileBucket"),
    "DataConfig": ("config", "DataConfig"),
    "IA3Config": ("config", "IA3Config"),
    "LoRAConfig": ("config", "LoRAConfig"),
    "TokenRowsConfig": ("config", "TokenRowsConfig"),
    "token_row_training_model": ("token_rows", "token_row_training_model"),
    "load_token_row_model": ("token_rows", "load_token_row_model"),
    "PEFTAdapterConfig": ("config", "PEFTAdapterConfig"),
    "SFTConfig": ("config", "SFTConfig"),
    "TrainingArguments": ("config", "TrainingArguments"),
    "EpochSchedule": ("training_control", "EpochSchedule"),
    "SupportResult": ("capabilities", "SupportResult"),
    "AdapterInfo": ("adapters", "AdapterInfo"),
    "inspect_adapter": ("adapters", "inspect_adapter"),
    "merge_adapter": ("adapters", "merge_adapter"),
    "DatasetSource": ("data", "DatasetSource"),
    "RuntimeEnvironment": ("environment", "RuntimeEnvironment"),
    "AdapterPlan": ("model", "AdapterPlan"),
    "BlackholeModel": ("model", "BlackholeModel"),
    "FastLanguageModel": ("model", "FastLanguageModel"),
    "FastTTModel": ("model", "FastTTModel"),
    "TokenizerHandle": ("model", "TokenizerHandle"),
    "TTCompileError": ("errors", "TTCompileError"),
    "TTDependencyError": ("errors", "TTDependencyError"),
    "TTDeviceError": ("errors", "TTDeviceError"),
    "TTFinetuneError": ("errors", "TTFinetuneError"),
    "TTInvalidLoRATargetError": ("errors", "TTInvalidLoRATargetError"),
    "TTOutOfMemoryError": ("errors", "TTOutOfMemoryError"),
    "TTRuntimeError": ("errors", "TTRuntimeError"),
    "TTUnsupportedGeometryError": ("errors", "TTUnsupportedGeometryError"),
    "TTUnsupportedModelError": ("errors", "TTUnsupportedModelError"),
    "build_token_foundation": ("foundation", "build_token_foundation"),
    "AdapterStage": ("multi_adapter", "AdapterStage"),
    "MultiAdapterSFTTrainer": ("multi_adapter", "MultiAdapterSFTTrainer"),
    "MultiAdapterTrainResult": ("multi_adapter", "MultiAdapterTrainResult"),
    "TokenWarmupConfig": ("multi_adapter", "TokenWarmupConfig"),
    "SFTTrainer": ("trainer", "SFTTrainer"),
    "TTTrainer": ("trainer", "TTTrainer"),
    "TextDataset": ("text_data", "TextDataset"),
    "load_dataset": ("text_data", "load_dataset"),
    "register_reader": ("text_data", "register_reader"),
    "concatenate": ("text_data", "concatenate"),
    "interleave": ("text_data", "interleave"),
    "TextRecord": ("text_data", "TextRecord"),
    "Message": ("text_data", "Message"),
    "normalize_record": ("text_data", "normalize_record"),
    "detect_format": ("text_data", "detect_format"),
    "convert_record": ("text_data", "convert_record"),
    "combine_conversations": ("text_data", "combine_conversations"),
    "get_chat_template": ("text_data", "get_chat_template"),
    "list_chat_templates": ("text_data", "list_chat_templates"),
    "render_record": ("text_data", "render_record"),
    "prepare_data": ("text_data", "prepare_data"),
    "PreparedData": ("text_data", "PreparedData"),
    "inspect_dataset": ("text_data", "inspect_dataset"),
    "measure_batches": ("text_data", "measure_batches"),
    "split_leakage": ("text_data", "split_leakage"),
    "preview_tokens": ("text_data", "preview_tokens"),
    "documents_dataset": ("text_data", "documents_dataset"),
    "extract_documents": ("text_data", "extract_documents"),
    "chunk_document": ("text_data", "chunk_document"),
    "DataRecipe": ("text_data", "DataRecipe"),
    "SyntheticConfig": ("text_data", "SyntheticConfig"),
    "generate_synthetic": ("text_data", "generate_synthetic"),
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attribute = _EXPORTS[name]
    if module in {"environment", "foundation", "multi_adapter"}:
        from ._runtime_bootstrap import activate_bundled_runtime

        activate_bundled_runtime()
    value = getattr(import_module("." + module, __name__), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
