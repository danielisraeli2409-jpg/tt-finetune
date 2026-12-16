# Third-party redistribution review

## Version 0.3.1

The [release manifest](release-0.3.1.json) pins the 13 wheel hashes, SDK revisions and downloadable materials. The [release](https://github.com/danielisraeli2409-jpg/tt-finetune/releases/tag/v0.3.1) includes the notice archive, corresponding sources and separate SDK build inputs. See also the [in-tree notices](../tools/wheel_release/notices/third-party/). The source tree retains the original build-time review records.

These materials establish provenance and file identity. They do not establish blanket redistribution clearance. Review the applicable component terms before further redistribution. The manual installed CI job retains its review gate.

## Version 0.3

**Status remains open.**

The immutable [0.3 release manifest](release-0.3-manifest.json) explicitly records `redistribution_clearance: false`. The project's Apache 2.0 license applies only to rights held by its copyright holders; see [the notice](../NOTICE-tt-finetune.txt). It does not establish permission to redistribute all bundled components. This record does not conclude that a violation exists or that redistribution is permitted.

Before further public publication or redistribution, obtain and document review of the exact release hashes and bundled component inventory with the applicable rights holders. In particular:

- Identify the exact TT-Metal, TTNN, TT-XLA/PJRT, SDK and SFPI components, versions, binaries, incorporated sources and license terms.
- Confirm permission for redistribution of those precise versions and binary forms on GitHub and PyPI.
- Inventory all other third-party libraries and their license notices, attribution, corresponding-source and other obligations. The later maintainer-provided provenance record reports that the exact libzstd, ncurses and xz-utils source archives were downloaded and their checksums verified. Publication, upstream SDK dependency provenance and the full license review remain open. See [recorded input identities](https://github.com/danielisraeli2409-jpg/tt-finetune/blob/35f7813fe22ba2d5198ec7a1bb86b695dbf69df7/tools/wheel_release/source-build-inputs.json).
- Include all required notices and source/provenance materials in an approved distribution.
- Review the status of already published assets with the rights holders and take any required corrective action.
- Preserve the original manifest and evidence. Record clearance, scope, reviewer and applicable release hashes in a separate dated decision document; never change a historical `false` into `true` without evidence.

No publication automation is authorized by this document. Ask the Tenstorrent project contact to connect the maintainer with the appropriate SDK/licensing team. For a binding licensing assessment, seek qualified advice.
