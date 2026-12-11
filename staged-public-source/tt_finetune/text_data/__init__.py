"""CPU-only text ecosystem. Optional formats are imported on first use."""

from .core import DataError, DataContractError, EngineIntegrationError
from .sources import TextDataset, load_dataset, register_reader, concatenate, interleave
from .schema import (
    Message,
    TextRecord,
    normalize_record,
    detect_format,
    convert_record,
    combine_conversations,
)
from .templates import (
    ChatTemplate,
    get_chat_template,
    list_chat_templates,
    render_record,
)
from .tokenization import (
    TokenizedSample,
    tokenize_record,
    preview_tokens,
    tokenizer_identity,
)
from .planning import PreparedData, TextBatch, prepare_data
from .inspection import inspect_dataset, measure_batches, split_leakage
from .documents import (
    Document,
    extract_documents,
    documents_dataset,
    chunk_document,
    clean_text,
)
from .recipes import DataRecipe
from .synthetic import SyntheticConfig, generate_synthetic, HTTPTextProvider

__all__ = [
    "DataError",
    "DataContractError",
    "EngineIntegrationError",
    "TextDataset",
    "load_dataset",
    "register_reader",
    "concatenate",
    "interleave",
    "Message",
    "TextRecord",
    "normalize_record",
    "detect_format",
    "convert_record",
    "combine_conversations",
    "ChatTemplate",
    "get_chat_template",
    "list_chat_templates",
    "render_record",
    "TokenizedSample",
    "tokenize_record",
    "preview_tokens",
    "tokenizer_identity",
    "PreparedData",
    "TextBatch",
    "prepare_data",
    "inspect_dataset",
    "measure_batches",
    "split_leakage",
    "Document",
    "extract_documents",
    "documents_dataset",
    "chunk_document",
    "clean_text",
    "DataRecipe",
    "SyntheticConfig",
    "generate_synthetic",
    "HTTPTextProvider",
]
