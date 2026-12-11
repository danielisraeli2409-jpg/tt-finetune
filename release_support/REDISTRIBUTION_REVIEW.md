# Third-party redistribution review

**Status: OPEN — not cleared.**

The immutable [0.3 release manifest](release-0.3-manifest.json) explicitly records `redistribution_clearance: false`. The project's Apache 2.0 license applies only to rights held by its copyright holders; see [the notice](../NOTICE-tt-finetune.txt). It does not establish permission to redistribute all bundled components. This record does not conclude that a violation exists or that redistribution is permitted.

Before further public publication or redistribution, obtain and document review of the exact release hashes and bundled component inventory with the applicable rights holders. In particular:

- Identify the exact TT-Metal, TTNN, TT-XLA/PJRT, SDK and SFPI components, versions, binaries, incorporated sources and license terms.
- Confirm permission for redistribution of those precise versions and binary forms on GitHub and PyPI.
- Inventory all other third-party libraries and their license notices, attribution, corresponding-source and other obligations. The historical packaging review recorded an unresolved exact libzstd source-retrieval task; check the retained records and resolve it where required.
- Include all required notices and source/provenance materials in an approved distribution.
- Review the status of already published assets with the rights holders and take any required corrective action.
- Preserve the original manifest and evidence. Record clearance, scope, reviewer and applicable release hashes in a separate dated decision document; never change a historical `false` into `true` without evidence.

No publication automation is authorized by this document. Ask the Tenstorrent project contact to connect the maintainer with the appropriate SDK/licensing team. For a binding licensing assessment, seek qualified advice.
