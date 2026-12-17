# Contributing to qml-engine

Thank you for your interest in qml-engine.

## License of contributions and the CLA

qml-engine is dual-licensed: AGPL-3.0-only (see [LICENSE](LICENSE)) or a commercial license
(see [LICENSE-COMMERCIAL.md](LICENSE-COMMERCIAL.md)). To keep offering both, the copyright
holder, Korea Platform Service Technology Co., Inc., must be able to license every part of the
code under both terms.

For that reason a pull request can be merged only after its author has signed a contributor
license agreement (CLA). The CLA lets the copyright holder distribute the contribution under
AGPL-3.0-only and under the commercial license; the contributor keeps the copyright of the
contribution. Ask for the CLA in an issue before you open a pull request with code.
Issues and bug reports need no CLA.

## Reporting bugs and asking questions

Open an issue with:

- what you ran (qml-engine version or commit, model and quantization, GPU and driver, the
  command or request),
- what you expected and what happened, with the relevant log lines.

Report security problems privately through GitHub's private vulnerability reporting (the repository's
Security tab), not in an issue.

## Pull requests

- Keep a pull request to one change, and describe what it changes and why.
- Every new source file starts with an SPDX line (`SPDX-License-Identifier: AGPL-3.0-only`) and
  the copyright line used in the existing files. Third-party code keeps its own license and is
  listed in NOTICE and src/third_party/SOURCES.txt.
- Do not include model files, datasets, credentials, host names or internal addresses.
- Build your change and check it on a GPU before you submit.
- A change that affects a measured result states the conditions it was measured under (model,
  GPU, settings) and keeps the earlier result for comparison.
