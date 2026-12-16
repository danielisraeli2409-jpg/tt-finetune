"""The same literal loss region must be bound before discovery and physical dispatch."""
import json
from pathlib import Path

import pytest

from native_engine import original_head_loss_owner as owner
from native_engine.stock_metadata_workspace import (
    DEFERRED_RESHAPE_LIBRARIES, RESHAPE_CACHE_LIBRARIES, WORKER_RESHAPE_LIBRARIES,
)
from tt_finetune.runtime.native_portable_elf import sdk_pin


KEY = "lib64/_ttnncpp.so"


def recipes():
    # Both the original single-image and the compiled multi-image routes
    # carry this immutable predecessor hash, even when the SDK is relocated.
    catalog = json.loads((Path(owner.__file__).parent / "resources/original-head-loss-owner.json").read_bytes())
    return [({"sdk_library_sha256": catalog["sdk_library_sha256"]}, {}) for _ in range(2)]


def test_primary_recipe_uses_only_the_relocated_predecessor():
    assert owner.multiply_provider(recipes()) == sdk_pin(KEY, RESHAPE_CACHE_LIBRARIES[KEY])


@pytest.mark.parametrize("group", [DEFERRED_RESHAPE_LIBRARIES, WORKER_RESHAPE_LIBRARIES])
def test_the_whole_recording_group_must_match(group):
    assert owner.multiply_provider(recipes(), recording_libraries=group) == group[KEY]
    for invalid in ({KEY: group[KEY]}, {**group, "lib64/libTTMLIRRuntime.so": "a" * 64},
                    {**group, KEY: RESHAPE_CACHE_LIBRARIES[KEY]}):
        with pytest.raises(ValueError, match="Unqualified recording SDK"):
            owner.multiply_provider(recipes(), recording_libraries=invalid)


@pytest.mark.parametrize("group", [None, DEFERRED_RESHAPE_LIBRARIES])
def test_one_untrusted_recipe_rejects_the_whole_batch(group):
    rows = recipes()
    rows[-1][0]["sdk_library_sha256"] = DEFERRED_RESHAPE_LIBRARIES[KEY]
    with pytest.raises(ValueError, match="proven multiply predecessor"):
        owner.multiply_provider(rows, recording_libraries=group)
