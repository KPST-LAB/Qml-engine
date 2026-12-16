# qml-engine architecture

qml-engine serves language models to many users with conversations that persist. Its core rule: **a session's token log
is its state**. The KV cache, the archive search rows and every stored copy are derived from that log, are checked when
they are used, and are rebuilt from the log when a check fails.

The diagrams are drawn by `tools/diagrams/make_diagrams.py` (`python3 tools/diagrams/make_diagrams.py`).

## 1. Layers

![Layers of the engine](images/architecture.png)

| Layer | What it does | Where |
|---|---|---|
| API and access | OpenAI-compatible chat and completions, session API, identity from API keys, JWTs or signed gateway headers, tenant policy, audit log | `src/server`, `docs/API.md`, `docs/AUTH.md` |
| Runtime | continuous batching, session locks, TAWT (turns past the window to the archive), RIG (archived turns back on demand), shared prefixes | `src/engine/runtime`, `src/retrieval` |
| Execution | step table, CUDA graphs per step size, the engine's own prefill and decode paths | `src/engine/dec`, `src/engine/exec` |
| Kernels | split-wide attention (one definition for prefill and decode), expert blocks and matrix-vector products on tensor cores, per GPU generation | `src/engine/tensor`, `src/engine/attention`, `src/engine/device`, `src/engine/gpu` |
| GPU memory | KV pool on CUDA virtual memory, 256-position identity blocks, owner-checked prefix mapping, weight arena | `src/engine/kvsched` |
| Persistence | token log and metadata in SQLite or PostgreSQL, KV payloads in LMDB, host tier, recompute from the log | `src/store`, `docs/QML-TENSOR-FORMAT.md` |
| Security | key hierarchy, per-piece MAC or AEAD, rollback anchor, crypto-erasure | `docs/SECURITY.md` |

## 2. One chat turn

![Request flow](images/request-flow.png)

1. **Identity**: the server derives tenant, user and agent from verified credentials; the session belongs to that
   identity.
2. **Policy**: tenant limits (sessions, context, generation caps), tool policy, rate limits.
3. **Scheduler and lock**: the request waits for a slot; one writer per session (a fenced lock epoch).
4. **Restore**: the cheapest source that verifies, chosen by measured cost: the GPU slot, the host tier, stored KV
   pieces, or recomputation from the token log (always possible).
5. **RIG**: archived turns the question needs are put back into the conversation as they were said.
6. **Prefill and decode** on the engine's kernels; logits are checked to be finite before sampling.
7. **Commit**: the token log is written durably, then the KV is captured as identity-block pieces, the turn is
   indexed for retrieval, and TAWT archives the oldest turns when the window is full.

## 3. Long conversations: TAWT and RIG

![TAWT and RIG](images/memory-flow.png)

- **TAWT** cuts the context at turn boundaries when it fills and moves the oldest turns to the session archive,
  verbatim. The KV of the remaining rows stays exact (recomputed or shifted to the new positions).
- **RIG** searches the user's archived turns (embedding and word index, identifiers matched) for the question and puts
  the selected turns back between the history and the question, as the original user and assistant turns: no
  summaries, headers or instructions are added.

## 4. Stored state and verification

![Stored state](images/state-verification.png)

- A session's KV is divided into 256-position **identity blocks**; the attention split uses the same 256 positions, so
  a block is one unit for computation, storage and verification.
- Each stored piece carries associated data: owner, session version, block and position range, model / adapter /
  state-contract fingerprints, and a digest chain of the tokens it covers, sealed with a MAC (AEAD for sessions with
  encryption).
- On restore every piece must match the requester, the version anchor, the model and tokenizer, and the token log;
  otherwise it is not used and the state is recomputed from the log.
- Deleting a session's key makes its stored pieces unreadable; freed GPU pages are zeroed before reuse.

## 5. Determinism

Every derived state is a function of the token log and the model description: fixed reduction order, batch-invariant
kernels, and one attention definition shared by prefill and decode. The same session gives the same bits whether it was
computed in one pass, in several, or restored from storage, which is what makes verification by recomputation possible.

## 6. Deployment notes

- The store directory (SQLite and LMDB) must be on local disk. On network file systems every read takes a file lock
  over the network and requests slow down by orders of magnitude.
- Key authentication trusts the caller to name the user; for many users put the engine behind a gateway that signs
  identity headers, or use JWTs (`docs/AUTH.md`).
