# Source layout

| Path | Contents |
| --- | --- |
| [staged-public-source/tt_finetune](staged-public-source/tt_finetune) | Public trainers, configuration, data pipeline, CLI and runtime integration |
| [native_engine](native_engine) | Numerical preparation, optimization, execution strategies and memory planning |
| [tools/sdk_deferred_resources](tools/sdk_deferred_resources) | Deferred-resource interfaces, source patches and matmul integration |
| [tools/release_sdk](tools/release_sdk) | Pinned inputs, isolated SDK build and verification |
| [tools/wheel_release](tools/wheel_release) | Product assembly, notices and [executable example](tools/wheel_release/release_bundle/examples/train.py) |
| [verification](verification) | Focused engine, API and release checks |
| [release_support](release_support) | Public manifests, evidence, dependency lock and preserved 0.3 records |

See [build instructions](SOURCE_BUILD.md) and [development guidance](DEVELOPMENT.md).
