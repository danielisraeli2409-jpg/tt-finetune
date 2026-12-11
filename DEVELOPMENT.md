# TT-Finetune Native engine development

This Git worktree is the sole development baseline for the Native engine. The engine code lives in `native_engine/` and its Python package and runtime resources live in `staged-public-source/`. Use commits on this worktree to integrate, compare, and revert changes.

Historical engine directories, successful programs, and failed attempts are preserved as read-only evidence. Extract proven changes into this worktree with their numerical, lifetime, resource, compiler, and runtime dependencies. A whole historical tree cannot become the executable baseline for another case.

## Consolidation and validation

- Follow evidence across the complete engine history. The source inventory in `verification/source_history.py` hashes source variants across the original and memory branches, including early snapshots. Case acceptance and compiler artifacts identify which variant was used. Experimental changes are catalogued by evidence.
- Keep automatic execution selection in `NativeEngine.fit`. Full Resident, bounded Resident, and Layerwise retain their execution and completion semantics. Share resource planning, ownership, and optimization selection wherever the original typed contracts allow.
- Recheck saved graphs with the canonical compiler before a real run. Compare kernel identities, program order, phase owners, memory placement, and the exact applicability of each selected pass. Make pass rejection and conflicts explicit.
- Once consolidation passes the HOST checks, freeze one Git commit and its environment and runtime inputs. Use the existing `python -m native_engine --request …` frontend or its identical `NativeEngine.fit` invocation for all 75 original accepted configurations. Record the same engine commit for every row. If a correction changes the engine commit during verification, the final 75 results must be collected on the final common commit.
- Compare all 24 evolving updates, the required signed numerical and terminal optimizer state, physical scope, route, and matched performance for each case. Use existing hash-bound evidence as the comparison authority wherever its contracts match. Enforce per-card leases, the shared reset guard, 10 GiB HOST reserve, and isolated clean timing.
- Hold new geometries and Source-free implementation while consolidation is open. A HOST compiler check never closes a device qualification row.

## Current integration boundary

The initial import copied the Fit264 source bytes, excluding Python bytecode, into the canonical worktree. Git commits integrate changes from the other original branches without altering their records. This initial source layout still uses the separately preserved original compiler tools and artifact dependencies. Identifying and integrating the active tool code is part of consolidation. The supported runtime and SDK are external dependencies.
