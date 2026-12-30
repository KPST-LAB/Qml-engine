// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// server/qml_serve_main.cpp — qml_serve: engine + HTTP server process
//
//   qml_serve --model M.gguf --store DIR [--host 127.0.0.1] [--port 8080]
//             [--slots 4] [--ctx N (0 = model's trained length)] [--batch 512] [--io-threads 2]
//             [--system "text"] [--api-key-file FILE] [--tenant default]
//             [--max-queued 64] [--n-predict N (0 = until the end of the turn)] [--window N] [--tawt-keep N]
// The API key is read from a file (never from the command line, which other
// users of the host can see). SIGINT / SIGTERM: graceful stop (running turns
// are closed and captured, sessions unlocked).

#include "server/qml_server.h"
#include "server/qml_db_server.h"
#include "qml/qml_control.h"
#include "security/qml_keyring.h"
#include "gen/qml_gen_video.h"

#include <fcntl.h>
#include <fstream>
#include <ctime>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <string>
#include <vector>
#include <unistd.h>
#include <arpa/inet.h>
#include <cerrno>
#include <set>

static volatile sig_atomic_t g_stop = 0;

//------------------------------------------------------------
//Func : on_signal
//  in: sig — signal
// out: none
//------------------------------------------------------------
static void on_signal(int)
{
    g_stop = 1;
}

//------------------------------------------------------------
//Func : is_loopback
//  in: host — the --host value
// out: true for an address only this machine reaches (127.0.0.0/8, ::1, localhost)
//------------------------------------------------------------
static bool is_loopback(const std::string & host)
{
    in_addr a4;                                               // 127.0.0.0/8 as a numeric address only: "127.example.com" is a name
    return host == "localhost" || host == "::1" || host == "[::1]" ||
           (host.compare(0, 4, "127.") == 0 && inet_pton(AF_INET, host.c_str(), &a4) == 1);
}

//------------------------------------------------------------
//Func : whole
//a whole number option value, all of it (atoi took "on" as 0 and "70000" past a port's range)
//  in: v — value; lo, hi — accepted range; out (out) — the number
// out: true when v is a whole number in [lo, hi]
//------------------------------------------------------------
static bool whole(const char * v, long lo, long hi, int * out)
{
    char * end = nullptr;
    errno = 0;
    const long n = strtol(v, &end, 10);
    if (end == v || *end || errno || n < lo || n > hi)
        return false;
    *out = QML_CAST(int, n);
    return true;
}

//------------------------------------------------------------
//Func : refuse
//  in: what — the reason, printed after "qml_serve: "
// out: 2 (the exit status)
//------------------------------------------------------------
static int refuse(const std::string & what)
{
    fprintf(stderr, "qml_serve: %s\n", what.c_str());
    return 2;
}

//------------------------------------------------------------
//Type : opt_t — one command-line option (every option is in k_opts; the usage text, the
//       parsing check, --options and the start log come from it)
//------------------------------------------------------------
enum opt_kind_t { OPER, EXPER, REPRO, COMPAT, DEVEL };
struct opt_t
{
    const char * name;      // "--port"
    const char * value;     // value form, "" = a flag without a value
    const char * def;       // what applies without it
    opt_kind_t   kind;      // operation, experiment, paper reproduction, old-behaviour compatibility, development
    const char * about;     // what it does
    const char * example;   // a value the parser accepts
};

const opt_t k_opts[] = {
    {"--model", "M.gguf|HF_DIR", "required", OPER, "the model: a GGUF file or a Hugging Face folder", "m.gguf"},
    {"--store", "DIR", "required", OPER, "the session store (SQLite meta and LMDB payload)", "st"},
    {"--host", "H", "127.0.0.1", OPER, "address to listen on", "127.0.0.1"},
    {"--interface", "rest|db|rest,db", "rest", OPER, "how clients reach the engine: rest = HTTP, db = rows of the store's own database (qml_udf.so, PostgreSQL procedures; docs/manual/db-interface.md)", "rest,db"},
    {"--port", "P", "8080", OPER, "port, 1..65535", "18080"},
    {"--slots", "N", "4", OPER, "sessions resident on the GPU at once", "4"},
    {"--ctx", "N", "the model's trained length", OPER, "context length of a session", "8192"},
    {"--batch", "N", "8192 on GPUs of 80 GiB or more (--prefill-batch when given, at least 512), else 512", OPER, "tokens per pass while sessions decode", "512"},
    {"--prefill-batch", "N", "8192 on GPUs of 80 GiB or more, else 4096 with --expert-host, else 2048", OPER, "tokens per pass while nothing decodes", "2048"},
    {"--io-threads", "N", "2", OPER, "HTTP threads", "2"},
    {"--system", "TEXT", "none", OPER, "system text of sessions whose requests bring none (up to 1023 bytes)", "be brief"},
    {"--price-file", "F", "none", OPER, "prices of GET /v1/qml/sessions/{id}/cost: a JSON file {in_per_mtok, out_per_mtok, gpu_per_hour} (per million input / output tokens, per GPU hour); without it the cost is null", "price"},
    {"--api-key-file", "F", "none", OPER, "API keys: lines KEY, TENANT KEY or TENANT KEY ROLE (a key bound to a tenant fixes it; ROLE tenant / service / root fixes an administrator key's role, * as the tenant of a service / root key)", "keys"},
    {"--tenant", "T", "default", OPER, "tenant of requests that name none", "default"},
    {"--max-queued", "N", "64", OPER, "queued requests per tenant at most, 0 = no limit", "64"},
    {"--n-predict", "N", "0", OPER, "tokens per answer when the request names none; 0 or -1 = until the end of the turn or the context", "0"},
    {"--grammar-ms", "N", "5000", OPER, "grammar processing time per request, 0 = no limit", "5000"},
    {"--stall-ms", "N", "0", OPER, "a streamed chat whose round generated a token and then none for N ms (slot wait, prompt and server tools never count) is stopped (finish_reason error), 0 = off", "120000"},
    {"--router-store", "DIR", "none", COMPAT, "a qml-router store: /v1/completions with session_id continues its sessions", "rs"},
    {"--router-tenant", "T", "router", COMPAT, "tenant of the router store's turns (with --router-store)", "router"},
    {"--kv-store", "raw|int8", "raw", OPER, "stored session KV: raw = as computed (restores bit-identical); int8 = int8 + a scale per head, about half the bytes, restored values differ slightly", "raw"},
    {"--kv-dtype", "f16|int8", "f16", OPER, "K and V rows on the GPU: f16; int8 = one byte per value + a scale per head (about 0.56 of the KV memory; values differ slightly from f16, so check the answers of the model in use). int8: sm90 GPUs, models of head width 128 with at most 8 KV heads and plain attention layers, with --batch-invariant off and --kv-store raw (other models and devices are refused at start)", "f16"},
    {"--restore-cost", "on|off", "on", OPER, "a restore that would read stored KV slower than the measured prefill computes the session from the token log instead", "on"},
    {"--restore-min-ms", "N", "150", OPER, "no stored KV for a session the measured prefill computes within N ms, 0 = every session keeps its KV", "150"},
    {"--store-budget-mb", "N", "0", OPER, "stored session KV in the store at most N MiB (the store's blob budget): past it the KV of the sessions used least recently and not in use is removed, their token log, archive and keys kept; such a session's next turn computes it again from its log; 0 = no limit (0..67108864)", "204800"},
    {"--window", "N", "at --ctx and when KV memory runs short", OPER, "TAWT: archive past N tokens, 0 = off", "8192"},
    {"--tawt-keep", "N", "0 = half the window", OPER, "TAWT: tokens kept in the context after archiving", "0"},
    {"--tawt-repair-first", "0|1", "1", OPER, "TAWT: repair the context before the turn", "1"},
    {"--tawt-archive-first", "0|1", "1", OPER, "TAWT: a session about to cross the window is archived after its turn, before the next one comes (needs --tawt-repair-first 1)", "1"},
    {"--embed-model", "F|none", "bge-m3-f16.gguf next to the model", OPER, "embedding model of RIG (conversation memory search); none = RIG off", "none"},
    {"--rig-k", "N", "3", OPER, "RIG: recalled turns per turn at most, 1..32", "3"},
    {"--rig-budget", "N", "1024", OPER, "RIG: tokens of recalled turns per turn at most", "1024"},
    {"--conv-branch", "on|off", "off", OPER, "standard clients (whole messages each request): a request whose earlier messages are where a session stood before another request went on in it (an app's helper call) reads that session's stored KV up to there in a new session instead of computing the history again", "on"},
    {"--rig-long-turn", "skip|part|whole", "part", OPER, "RIG: a recalled turn longer than --rig-budget: left out; its budget-sized part that shares the most with the question; or whole when the window has room", "whole"},
    {"--rig-trigger", "TEXT", "every turn", REPRO, "RIG: search only turns containing TEXT (case-sensitive; a session RIG policy wins)", "recall"},
    {"--rig-cache-mb", "N", "1024", OPER, "RIG vectors kept in memory", "1024"},
    {"--mtp-tokens", "N", "0", OPER, "tokens the model's own MTP layer proposes per decode step (0 = off; 1: Qwen4; 5: DeepSeek-V4.1 DSpark drafts, with --expert-store and --gpus 2, one greedy request at a time); with --draft-model: the drafter's proposals a step (2 .. 15)", "0"},
    {"--draft-model", "FILE", "", OPER, "a DFlash-2 drafter GGUF (arch dflash) beside the model (Muse Glimmer 1.5 GGUF: dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf); with --mtp-tokens N a request checks N proposed tokens a step in one pass (--batch-invariant on: with any temperature, top-k, top-p, min-p and --block-char-*, the token and the proposals as rows of one decode step, each with its decode bits: the tokens of decoding without the drafter; off: temperature 0 without --block-char-* only, the greedy ids of one prefill pass, which can differ where two logits nearly tie, 0.03 on RTX 4090 Muse Glimmer)", ""},
    {"--draft-lookup", "on|off", "off", OPER, "an answer that repeats text of its conversation (a file with one name changed, a corrected letter): the tokens that followed there are checked, up to 15 in one decode step; the answer is the one without it, text that repeats nothing gains nothing. With --mtp-tokens 1 the model's MTP layer proposes the rest. One GPU, --batch-invariant on; not Mistral 5 or Nemotron", "on"},
    {"--warm-up", "on|off", "off", OPER, "on: before the server takes requests, two requests that store nothing (about 1,200 and 40 tokens, two tokens generated each) load the GPU kernels and make the plans the first requests would otherwise wait for (RTX 4090 Qwen3.5-35B-A3B: first request after start 496 -> about 100 ms; the start takes that much longer)", "off"},
    {"--expert-host", "on|off|lend|hybrid", "off", OPER, "the experts of the MoE layers in pinned host memory and a GPU cache of the experts used last in the device memory left after the KV pool: a MoE model larger than the GPU runs (same answers; decode speed then follows the cache hits and PCIe); lend: the same, and the prefill buffers (of --prefill-batch rows) live in that cache's memory, which a prefill pass borrows and the next decode step takes back; hybrid: as on within one host memory budget (the smaller of the container's limit and the memory available at the start, less min(48 GiB, a quarter of the machine's)): the n-gram tables (Qwen4) in pinned host memory when they and the experts fit it, else their rows read from the model file into a 1 GiB row cache, the file's pages let go after each read, the experts in pinned host memory while they fit the rest, else GPU / RAM tiers (same answers; not with --ple-host)", "off"},
    {"--expert-host-cpu", "N", "0", OPER, "with --expert-host: N CPU threads (on the GPU's NUMA node) compute the experts the GPU cache lacks where they are in host memory, and a decode step copies at most two of them a layer into the cache (only activations cross PCIe; answers nearly the same: the CPU's sums follow the GPU's order, its exp / tanh may differ in the last bit); 0 = off", "22"},
    {"--expert-store-cpu", "N", "0", OPER, "with --expert-store (DeepSeek-V4.1): N CPU workers compute the routed experts its executor keeps in the pinned RAM tier instead of swapping them over PCIe in decode passes (answers not the same bits: the CPU's sums; needs AVX-512 BF16); 0 = off", "22"},
    {"--gpus", "N", "1", OPER, "GPUs the model's layers are split over (0 .. N - 1; each GPU the weights, KV and buffers of its layers, the hidden state handed on over NVLink at the boundary); 1 = one GPU as before; DeepSeek-V4.1 (--expert-store): 2 = tensor parallel over GPUs 0 and 1, every expert on the GPUs", "2"},
    {"--expert-peer", "on|off", "off", OPER, "with --expert-host and --gpus 2 or more: the next GPU reads half of the experts a GPU's cache lacks from host memory over its own PCIe and writes them into that GPU's cache over NVLink (two PCIe links for one GPU's copies; same answers)", "on"},
    {"--expert-store", "PATH", "", OPER, "DeepSeek-V4.1 (--model = its dense safetensors folder): the LMDB store of its routed experts; the model runs on its own executor (engine/deepseek41): experts in GPU slots and a pinned RAM tier filled from the store; with --expert-store-cpu N, N CPU workers compute the experts in RAM; needs --engram", "/tmp/ds41h/store"},
    {"--engram", "PATH", "", OPER, "DeepSeek-V4.1: its engram hash table (eng.bin); needs --expert-store", "/tmp/ds41h/eng.bin"},
    {"--ple-host", "on|off|file", "off", OPER, "the tables of a per-layer n-gram embedding (Qwen4-35B-A3B: 20 GiB in a Q8_0 file, 38 GiB in BF16) in pinned host memory; the GPU reads the rows it needs over PCIe and the device memory goes to the KV pool and other GPU processes (same answers); file: they stay in the model file's mapping (no pinned memory: the OS keeps the pages it can) and the host gathers the rows a pass needs", "off"},
    {"--graph-cache", "N", "64", OPER, "decode step CUDA graphs kept (one per step size, sampling kernel and attention rows; about 1.5-2 MB of host memory each), the least recently used dropped past it (1..4096)", "64"},
    {"--kv-wait-ms", "N", "30000", OPER, "a request the KV pool cannot hold beside the running requests waits up to N ms for them to leave room, then ends with HTTP 503 (0 = no wait: it starts at once and fails with HTTP 500 when the pool is taken)", "30000"},
    {"--weight-cache-mb", "N", "0", OPER, "GPU memory (MiB) for the BF16 form of quantized weights the prefill weight matmuls convert, kept after the first conversion instead of converting at every call (the same results; 0 = off; weights past the limit are converted per call; the KV pool is sized without this memory)", "1024"},
    {"--rig-scope", "chat|user", "chat", OPER, "RIG: the chat's own earlier turns (other chats through qml__search_chats), or every chat of the user", "chat"},
    {"--rig-blocks", "turn|keep", "turn", COMPAT, "RIG records for their turn only; keep = as turns of the session (before 2026-10-09)", "turn"},
    {"--rig-filter", "on|off", "on", REPRO, "RIG identifier filter and relevance threshold; off = rank alone (qml-router recall)", "on"},
    {"--rig-gates", "on|off", "on", COMPAT, "the old name of --rig-filter", "on"},
    {"--rig-same-text", "skip|keep", "skip", COMPAT, "RIG rows whose user text is the new turn's: skip; keep = as before 2026-10-29", "skip"},
    {"--rig-decide", "DIR", "none", EXPER, "decision model folder: of the filtered RIG rows it picks the one that goes in, or none (docs/manual/memory.md)", "dd"},
    {"--rig-decide-min", "P", "0.5", EXPER, "--rig-decide: least probability", "0.5"},
    {"--rig-decide-k", "N", "10", EXPER, "--rig-decide: filtered rows it reads, at most 10 (the rows are at most --rig-k)", "10"},
    {"--rig-segments", "on|off", "off", EXPER, "RIG by segments of counters (\"Shift 3\"): an asked segment's archived turns, none for a new job or attempt (docs/manual/memory.md)", "off"},
    {"--file-inline-tokens", "N", "4096", OPER, "a document attached in a message whose text is at most N tokens goes into the turn after its marker (kept in the session, not in RIG); 0 = off: the model reads it with qml__read_attachment", "4096"},
    {"--knowledge-query", "turn|history", "history", OPER, "reference data of a follow-up: history = a question that selects nothing is tried again with the session's last question that selected records", "history"},
    {"--rig-entities", "on|off", "off", EXPER, "RIG entity lookup (\"P-107\"): the archived turns with a question's entity go in before any ranking, as the qml-router entity index (docs/manual/memory.md)", "off"},
    {"--rig-live-fact", "on|off", "on", OPER, "RIG: when the question's identifier (a word with a digit) is best matched by a turn still in the context, not the last exchange, that turn alone goes in again in front of the question; off = nothing goes in then", "on"},
    {"--rig-select", "fused|lexical", "fused", REPRO, "RIG rows: embedding + BM25 fused; lexical = BM25 of every question word (qml-router recall)", "fused"},
    {"--block-char-china", "on|off|auto", "off", OPER, "auto: as on, except a request whose last user message holds kana or names Japanese / hiragana / katakana (only the simplified-only Chinese ideographs kept out), holds a simplified-only ideograph or names Chinese / Mandarin (kana only), or holds another Han ideograph or names Hanja / Hanmun (kana and simplified-only ideographs); on: answers are drawn without the tokens holding a Han ideograph (Hanzi / Hanja) or kana unless the request says \"block_char_china\": false; off: only requests with \"block_char_china\": true", "on"},
    {"--block-char-other", "on|off|auto", "off", OPER, "on: answers are drawn without the tokens holding a letter of a script other than Hangul, Latin, Greek and Han / kana (Cyrillic, Arabic / Persian, Hebrew, the Indic scripts, Thai, Lao, Tibetan, Myanmar, Georgian, Armenian, Ethiopic, Khmer, Mongolian, ...) unless the request says \"block_char_other\": false; auto: as on, except a request whose last user message holds such a letter or names such a language (Russian, Arabic, Persian, Hebrew, Thai, Hindi, ...); off: only requests with \"block_char_other\": true", "on"},
    {"--image-gen", "on|off", "off", OPER, "on: the tool image__create makes pictures on the model's own generation layers (SenseNova U1.5); the model must have them", "on"},
    {"--tool-images", "on|off", "off", OPER, "with --vision: the images a server tool returns (a slide deck's preview, a made picture) go to the model as images in the next tool round, so it can check what it made", "on"},
    {"--date-line", "on|off", "on", OPER, "today's date in the system text of models whose template has none", "on"},
    {"--share-scope", "none|tenant|global", "none", OPER, "shared KV prefix (system text, with the first message's leading images or video) of tenants without a stored policy: sessions of the same tenant, or of any tenant (the tenant policy's share_scope)", "none"},
    {"--train-expert-dir", "DIR", "none", OPER, "work records for training data (sensing, actions, judgments; docs/manual/storage.md): their folder; none = off", "te"},
    {"--image-model", "DIR", "none", OPER, "a video model's server: an image model folder (Qwen-Image) beside it, POST /v1/images/generations; opened at the first request", "image"},
    {"--music-model", "DIR", "none", OPER, "a music model folder (ACE-Step 1.5: acestep-v15-base, Qwen3-Embedding-0.6B, vae) beside a video model or a language model, POST /v1/audio/music (jobs); beside a language model on the first GPU its layers leave free", "music"},
    {"--vla", "DIR", "none", EXPER, "a VLA policy of its own next to the model: a lerobot SmolVLA checkpoint with tokenizer.qmlt", "vla"},
    {"--vision", "F", "none", OPER, "the model's vision file (mmproj GGUF; Qwen3.5, Qwen3-VL, Gemma 3), or the model folder of Mistral 5: image_url images go to the model as images, not as attachments with OCR", "mmproj.gguf"},
    {"--video-fps", "N", "2", OPER, "with --vision on a Qwen3-VL vision file: frames taken per second of a video_url video (evenly spaced over the video, at least 4; a decimal in 0.1..30)", "1"},
    {"--video-max-frames", "N", "32", OPER, "with --vision on a Qwen3-VL vision file: the most frames taken from a video_url video (2..768); two frames make one block of encoder rows", "64"},
    {"--image-cache-mb", "N", "4096", OPER, "with --vision: encoder rows of images and videos kept in host memory for the next request with the same attachment, MiB (1..1048576); the last 8 are kept whatever their size", "8192"},
    {"--kek-file", "F", "none", OPER, "KEK (32 bytes or 64 hex digits): sessions with the encryption option", "kek"},
    {"--anchor-file", "F", "<store>/state.anchor", OPER, "state anchor, with --kek-file (another volume recommended)", "anchor"},
    {"--kek-pkcs11-module", "F", "none", OPER, "KEKs through a PKCS#11 HSM instead of --kek-file: the HSM maker's module (.so); with --kek-pkcs11-token, -pin-file, -key and --kek-wrapped-file", "p11.so"},
    {"--kek-pkcs11-token", "LABEL", "none", OPER, "with --kek-pkcs11-module: the token's label", "qml"},
    {"--kek-pkcs11-pin-file", "F", "none", OPER, "with --kek-pkcs11-module: file with the token's user PIN (read-only mount)", "pin"},
    {"--kek-pkcs11-key", "LABEL", "none", OPER, "with --kek-pkcs11-module: label of the HSM's AES key that wraps the KEKs (it never leaves the HSM)", "qml-kek-wrap"},
    {"--kek-wrapped-file", "F", "none", OPER, "with --kek-pkcs11-module: the KEKs wrapped by the HSM, one per line; the first is the current KEK, the others earlier ones (rotation)", "kek.wrapped"},
    {"--kek-new", "", "off", OPER, "with --kek-pkcs11-module / -token / -pin-file / -key: makes a new KEK in the HSM, prints its wrapped line (put it first in --kek-wrapped-file) and exits", ""},
    {"--image-dir", "D", "HF_DIR/.qml", OPER, "safetensors weight images", "img"},
    {"--image-dtype", "keep|f16|bf16|q8_0", "keep", OPER, "matrix type of safetensors weight images; q8_0 with a BF16 image: Amazon Ergo's and Mistral 5's dense matrices as Q8_0 at load (compute capability 10)", "keep"},
    {"--model-spec-dir", "D", "built-in only", OPER, "model spec files added to / replacing the built-in ones", "ms"},
    {"--chat-spec-dir", "D", "built-in only", OPER, "chat format spec files added to / replacing the built-in ones (src/model/chat)", "cs"},
    {"--batch-invariant", "on|off", "on", OPER, "on: a request's results do not depend on the other requests of its batch; off: faster kernels of prefill passes and of decode steps, whose sums run in any order", "on"},
    {"--chat-template-file", "F", "the model's", OPER, "a Jinja chat template in place of the model's own (models without one, LLaVA-1.5 GGUF)", "chat.jinja"},
    {"--auth", "key|jwt|gateway[,..]", "key", OPER, "identity verification, or a list such as key,gateway (docs/manual/accounts.md)", "key"},
    {"--auth-file", "F", "none", OPER, "jwt: JWKS, gateway: HMAC secret (not for key mode)", "af"},
    {"--jwks-file", "F", "none", OPER, "JWKS of jwt mode in a list of modes", "jw"},
    {"--gateway-secret-file", "F", "none", OPER, "HMAC secret of gateway mode in a list of modes", "gw"},
    {"--jwt-issuer", "ISS", "none", OPER, "jwt: required issuer", "iss"},
    {"--jwt-audience", "AUD", "none", OPER, "jwt: required audience", "aud"},
    {"--trust-identity-headers", "", "off", DEVEL, "key mode: identity and role from X-QML-* headers (development only)", ""},
    {"--cors-origin", "*|ORIGIN[,ORIGIN]", "off", OPER, "browsers of other origins", "*"},
    {"--pdf-tool", "PATH", "PDF refused", OPER, "pdftotext for knowledge file uploads of PDF", "/usr/bin/pdftotext"},
    {"--mcp-config", "F", "none", OPER, "tool servers this server runs (docs/manual/tools.md); their tools need a tenant tool policy", "mcp.json"},
    {"--tool-rounds", "N", "4", OPER, "how many times one request may call server tools and go on with their results, 1..64", "16"},
    {"--max-body-mb", "N", "4", OPER, "request body limit, uploads included, 1..1024", "4"},
    {"--log-file", "F", "stderr", OPER, "the engine and server log (stderr) appended to F instead", "qml.log"},
    {"--backend", "cuda|cpu", "cuda", OPER, "compute backend (models run on cuda only; cpu: host memory, a model is refused)", "cuda"},
    {"--threads", "N", "all", OPER, "cpu backend: compute threads", "4"},
    {"--store-pg", "SOCKET_DIR:DATABASE", "SQLite", OPER, "session metadata in PostgreSQL; KV payload stays under --store", "/run/pg:qml"},
};

const char * const k_kind_name[] = {"operation", "experiment", "reproduction", "compatibility", "development"};

//------------------------------------------------------------
//Func : opt_find
//  in: name — "--port"
// out: its entry, NULL for a name not in k_opts
//------------------------------------------------------------
static const opt_t * opt_find(const std::string & name)
{
    for (const opt_t & o : k_opts)
        if (name == o.name)
            return &o;
    return nullptr;
}

//------------------------------------------------------------
//Func : usage
//the options by kind, from k_opts
//  in: prog — argv[0]
// out: 2 (the exit status)
//------------------------------------------------------------
static int usage(const char * prog)
{
    fprintf(stderr, "usage: %s --model M.gguf|HF_DIR --store DIR [options]   (--options lists them as name, value, default, kind)\n", prog);
    for (int k = OPER; k <= DEVEL; k++)
    {
        fprintf(stderr, "\n%s options:\n", k_kind_name[k]);
        for (const opt_t & o : k_opts)
            if (o.kind == k)
                fprintf(stderr, "  %s%s%s\n      %s (default %s)\n", o.name, *o.value ? " " : "", o.value, o.about, o.def);
    }
    return 2;
}

//------------------------------------------------------------
//Func : list_options
//--options: one line per option, tab separated: name, value, default, kind, example, about
//  in: (none)
// out: 0
//------------------------------------------------------------
//Func : warm_up_engine
//--warm-up: two requests that store nothing (ephemeral, raw prompts of about 1,200 and 40 tokens, two greedy tokens each)
//before the server starts, so the first client request does not wait for the kernels' first loading and the plans of the
//passes past and below 1,024 rows (RTX 4090: CUDA libraries' lazy loading alone took about 157 ms of the first request)
//  in: e — engine
// out: none (a failed request is reported and the start goes on)
//------------------------------------------------------------
static void warm_up_engine(qml_engine_t * e)
{
    std::string text_long, text_short;
    for (int i = 0; i < 600; i++)
        text_long += "warm up ";
    for (int i = 0; i < 20; i++)
        text_short += "warm up ";
    for (const std::string * t : { &text_long, &text_short })
    {
        qml_request_t q;
        memset(&q, 0, sizeof q);
        q.who.role = QML_PRINCIPAL_SERVICE;
        snprintf(q.who.tenant_id, sizeof q.who.tenant_id, "%s", "qml");
        snprintf(q.who.user_id, sizeof q.who.user_id, "%s", "warm-up");
        q.ephemeral = 1;
        q.user_text = t->c_str();
        q.sampling.temperature = 0.0f, q.sampling.top_p = 1.0f, q.sampling.repeat_penalty = 1.0f, q.sampling.n_predict = 2;
        qml_result_t res;
        memset(&res, 0, sizeof res);
        const qml_status_t r = qml_engine_submit(e, &q, &res);
        if (r != QML_OK || res.status != QML_OK)
            fprintf(stderr, "qml_serve: --warm-up request failed: %s (%s)\n", qml_status_str(r != QML_OK ? r : QML_CAST(qml_status_t, res.status)), qml_last_error_detail());
        else
            fprintf(stderr, "qml_serve: --warm-up: %u prompt tokens in %.1f ms\n", res.n_prompt, QML_CAST(double, res.t_ttft_us) / 1000.0);
    }
}

//------------------------------------------------------------
static int list_options()
{
    for (const opt_t & o : k_opts)
        printf("%s\t%s\t%s\t%s\t%s\t%s\n", o.name, o.value, o.def, k_kind_name[o.kind], o.example, o.about);
    return 0;
}

int main(int argc, char ** argv)
{
    std::string model, store, host = "127.0.0.1", system_text, key_file, tenant = "default";
    int port = 8080, slots = 4, ctx = 0, batch = -1, prefill_batch = -1, io = 2, max_q = 64, n_predict = 0, grammar_ms = 5000, window = -1, keep = 0, repair_first = 1, archive_first = 1, rig_k = 3, rig_cache_mb = 0, rig_budget = 1024;
    std::string kv_store = "raw";                             // stored session KV as computed by default (int8: storage option)
    std::string interface = "rest";                           // --interface
    std::string kv_dtype = "f16";                             // K and V rows on the GPU
    std::string restore_cost = "on";
    int restore_min_ms = 150;
    int store_budget_mb = 0;                       // --store-budget-mb: qml_store_params_t.blob_budget_bytes in MiB
    std::string rig_same_text = "skip";
    std::string rig_blocks = "turn", rig_filter = "on", rig_select = "fused", rig_decide, rig_segments = "off", rig_entities = "off", rig_live_fact = "on", knowledge_query = "history", batch_invariant = "on";
    int file_inline_tokens = 4096;
    double video_fps = 2.0;
    int video_max_frames = 32;
    int image_cache_mb = 4096;
    int graph_cache = 64, mtp_tokens = 0;
    int ple_host = 0;                                         // --ple-host (2: file)
    int expert_host = 0;                                      // --expert-host (0 off, 1 on, 2 lend)
    int expert_cpu = 0;                                       // --expert-host-cpu N (0 off)
    int expert_store_cpu = 0;                                 // --expert-store-cpu N (0 off)
    int gpus = 1;                                             // --gpus N
    int expert_peer = 0;                                      // --expert-peer on|off
    std::string expert_store, engram;                         // --expert-store PATH, --engram PATH (DeepSeek-V4.1)
    std::string draft_model;                                  // --draft-model FILE (DFlash-2 drafter)
    int draft_lookup = 0;                                     // --draft-lookup on|off
    bool warm_up = false;                                     // --warm-up
    int kv_wait_ms = 30000;
    int weight_cache_mb = 0;
    float rig_decide_min = 0.5f;
    uint32_t rig_decide_k = 10;
    std::string date_line = "on", tool_images = "off", image_gen = "off", block_char_china = "off", block_char_other = "off";
    std::string share_scope = "none";
    std::string rig_trigger;
    std::string rig_long_turn = "part", conv_branch = "off";
    std::string kek_p11_module, kek_p11_token, kek_p11_pin, kek_p11_key, kek_wrapped;
    bool kek_new = false;
    std::string rig_scope = "chat", embed_model, kek_file, anchor_file, auth = "key", auth_file, jwt_iss, jwt_aud, cors, pdf_tool, price_file, mcp_config, vla_dir, image_dir, music_dir, vision, chat_template_file, train_expert_dir,
                jwks_file, gw_secret_file, router_store, router_tenant = "router";
    bool trust_headers = false;
    std::string log_file;                                     // --log-file F
    int max_body_mb = 0;
    int tool_rounds = 0;
    int stall_ms = 0;
    std::string backend = "cuda";
    std::set<std::string> given;
    std::string given_text;                                   // the options as given, for the start log
    for (int i = 1; i < argc; i++)
    {
        std::string a = argv[i];
        if (a == "--options")
            return list_options();
        const opt_t * od = opt_find(a);                       // every option is in k_opts
        if (!od)
            return a == "--help" || a == "-h" ? (usage(argv[0]), 0) : (usage(argv[0]), refuse("unknown option " + a));
        const char * v = nullptr;
        if (*od->value && !(v = i + 1 < argc ? argv[++i] : nullptr))
            return refuse(a + ": needs a value (" + od->value + ")");
        given.insert(a);                                      // for the checks of options that need another one
        given_text += (given_text.empty() ? "" : " ") + a + (*od->value ? std::string(" ") + (a == "--system" ? "..." : v) : std::string());
        if (a == "--model") model = v;
        else if (a == "--store") store = v;
        else if (a == "--interface") interface = v;
        else if (a == "--host") host = v;
        else if (a == "--port") { if (!whole(v, 1, 65535, &port)) return refuse(std::string("--port: a whole number in 1..65535, not ") + v); }
        else if (a == "--slots") slots = atoi(v);
        else if (a == "--ctx") ctx = atoi(v);
        else if (a == "--batch") batch = atoi(v);
        else if (a == "--prefill-batch") prefill_batch = atoi(v);
        else if (a == "--io-threads") io = atoi(v);
        else if (a == "--system") system_text = v;
        else if (a == "--api-key-file") key_file = v;
        else if (a == "--tenant") tenant = v;
        else if (a == "--max-queued") max_q = atoi(v);
        else if (a == "--n-predict") { if (!whole(v, -1, INT32_MAX, &n_predict)) return refuse(std::string("--n-predict: a whole number in -1..2147483647, not ") + v); }
        else if (a == "--grammar-ms") { if (!whole(v, 0, INT32_MAX, &grammar_ms)) return refuse(std::string("--grammar-ms: a whole number in 0..2147483647, not ") + v); }
        else if (a == "--kv-store") kv_store = v;
        else if (a == "--kv-dtype")
        {
            kv_dtype = v;
            if (kv_dtype != "f16" && kv_dtype != "int8")
                return refuse(std::string("--kv-dtype: f16 or int8, not ") + v);
        }
        else if (a == "--restore-cost") restore_cost = v;
        else if (a == "--restore-min-ms") restore_min_ms = atoi(v);
        else if (a == "--store-budget-mb") { if (!whole(v, 0, 67108864, &store_budget_mb)) return refuse(std::string("--store-budget-mb: a whole number in 0..67108864, not ") + v); }
        else if (a == "--window") window = atoi(v);
        else if (a == "--tawt-keep") keep = atoi(v);
        else if (a == "--tawt-repair-first") { if (!whole(v, 0, 1, &repair_first)) return refuse(std::string("--tawt-repair-first: a whole number in 0..1, not ") + v); }
        else if (a == "--tawt-archive-first") { if (!whole(v, 0, 1, &archive_first)) return refuse(std::string("--tawt-archive-first: a whole number in 0..1, not ") + v); }
        else if (a == "--embed-model") embed_model = v;
        else if (a == "--rig-k") rig_k = atoi(v);
        else if (a == "--rig-budget") rig_budget = atoi(v);
        else if (a == "--rig-long-turn") rig_long_turn = v;
        else if (a == "--conv-branch") conv_branch = v;
        else if (a == "--rig-trigger") rig_trigger = v;
        else if (a == "--rig-decide") rig_decide = v;
        else if (a == "--rig-segments") rig_segments = v;
        else if (a == "--rig-entities") rig_entities = v;
        else if (a == "--rig-live-fact") rig_live_fact = v;
        else if (a == "--batch-invariant") batch_invariant = v;
        else if (a == "--knowledge-query") knowledge_query = v;
        else if (a == "--file-inline-tokens") { if (!whole(v, 0, 1000000, &file_inline_tokens)) return refuse(std::string("--file-inline-tokens: a whole number in 0..1000000, not ") + v); }
        else if (a == "--rig-decide-min") rig_decide_min = QML_CAST(float, atof(v));
        else if (a == "--rig-decide-k") rig_decide_k = QML_CAST(uint32_t, atoi(v));
        else if (a == "--rig-cache-mb") rig_cache_mb = atoi(v);
        else if (a == "--rig-scope") rig_scope = v;
        else if (a == "--rig-blocks") rig_blocks = v;
        else if ((a == "--rig-filter" || a == "--rig-gates")) rig_filter = v;
        else if (a == "--rig-same-text") rig_same_text = v;   // --rig-gates: the old name
        else if (a == "--rig-select") rig_select = v;
        else if (a == "--date-line") date_line = v;
        else if (a == "--tool-images") tool_images = v;
        else if (a == "--image-gen") image_gen = v;
        else if (a == "--block-char-china") block_char_china = v;
        else if (a == "--block-char-other") block_char_other = v;
        else if (a == "--share-scope") share_scope = v;
        else if (a == "--kek-file") kek_file = v;
        else if (a == "--anchor-file") anchor_file = v;
        else if (a == "--kek-pkcs11-module") kek_p11_module = v;
        else if (a == "--kek-pkcs11-token") kek_p11_token = v;
        else if (a == "--kek-pkcs11-pin-file") kek_p11_pin = v;
        else if (a == "--kek-pkcs11-key") kek_p11_key = v;
        else if (a == "--kek-wrapped-file") kek_wrapped = v;
        else if (a == "--kek-new") kek_new = true;
        else if (a == "--auth") auth = v;
        else if (a == "--auth-file") auth_file = v;
        else if (a == "--jwks-file") jwks_file = v;
        else if (a == "--gateway-secret-file") gw_secret_file = v;
        else if (a == "--cors-origin") cors = v;
        else if (a == "--pdf-tool") pdf_tool = v;
        else if (a == "--price-file") price_file = v;
        else if (a == "--mcp-config") mcp_config = v;
        else if (a == "--image-model") image_dir = v;
        else if (a == "--music-model") music_dir = v;
        else if (a == "--vla") vla_dir = v;
        else if (a == "--vision") vision = v;
        else if (a == "--video-fps")
        {
            char * end = nullptr;
            video_fps = strtod(v, &end);
            if (end == v || *end || !(video_fps >= 0.1 && video_fps <= 30.0))
                return refuse(std::string("--video-fps: a number in 0.1..30, not ") + v);
        }
        else if (a == "--graph-cache") { if (!whole(v, 1, 4096, &graph_cache)) return refuse(std::string("--graph-cache: a whole number in 1..4096, not ") + v); }
        else if (a == "--mtp-tokens") { if (!whole(v, 0, 15, &mtp_tokens)) return refuse(std::string("--mtp-tokens: 0 .. 15, not ") + v); }
        else if (a == "--ple-host")
        {
            if (strcmp(v, "on") && strcmp(v, "off") && strcmp(v, "file"))
                return refuse(std::string("--ple-host: on, off or file, not ") + v);
            ple_host = !strcmp(v, "on") ? 1 : !strcmp(v, "file") ? 2 : 0;
        }
        else if (a == "--warm-up")
        {
            if (strcmp(v, "on") && strcmp(v, "off"))
                return refuse(std::string("--warm-up: on or off, not ") + v);
            warm_up = !strcmp(v, "on");
        }
        else if (a == "--expert-host")
        {
            if (strcmp(v, "on") && strcmp(v, "off") && strcmp(v, "lend") && strcmp(v, "hybrid"))
                return refuse(std::string("--expert-host: on, off, lend or hybrid, not ") + v);
            expert_host = !strcmp(v, "on") ? 1 : !strcmp(v, "lend") ? 2 : !strcmp(v, "hybrid") ? 3 : 0;
        }
        else if (a == "--expert-store") expert_store = v;
        else if (a == "--draft-model") draft_model = v;
        else if (a == "--draft-lookup")
        {
            if (strcmp(v, "on") && strcmp(v, "off"))
                return refuse(std::string("--draft-lookup: on or off, not ") + v);
            draft_lookup = !strcmp(v, "on");
        }
        else if (a == "--engram") engram = v;
        else if (a == "--expert-peer")
        {
            if (strcmp(v, "on") && strcmp(v, "off"))
                return refuse(std::string("--expert-peer: on or off, not ") + v);
            expert_peer = !strcmp(v, "on");
        }
        else if (a == "--gpus") { if (!whole(v, 1, 16, &gpus)) return refuse(std::string("--gpus: a whole number in 1..16, not ") + v); }
        else if (a == "--expert-host-cpu") { if (!whole(v, 0, 1024, &expert_cpu)) return refuse(std::string("--expert-host-cpu: a whole number in 0..1024, not ") + v); }
        else if (a == "--expert-store-cpu") { if (!whole(v, 0, 1024, &expert_store_cpu)) return refuse(std::string("--expert-store-cpu: a whole number in 0..1024, not ") + v); }
        else if (a == "--image-cache-mb") { if (!whole(v, 1, 1048576, &image_cache_mb)) return refuse(std::string("--image-cache-mb: a whole number in 1..1048576, not ") + v); }
        else if (a == "--video-max-frames") { if (!whole(v, 2, 768, &video_max_frames)) return refuse(std::string("--video-max-frames: a whole number in 2..768, not ") + v); }
        else if (a == "--chat-template-file") chat_template_file = v;
        else if (a == "--train-expert-dir") train_expert_dir = strcmp(v, "none") == 0 ? "" : v;
        else if (a == "--router-store") router_store = v;
        else if (a == "--router-tenant") router_tenant = v;
        else if (a == "--kv-wait-ms") { if (!whole(v, 0, INT32_MAX, &kv_wait_ms)) return refuse(std::string("--kv-wait-ms: a whole number in 0..2147483647, not ") + v); }
        else if (a == "--weight-cache-mb") { if (!whole(v, 0, 1048576, &weight_cache_mb)) return refuse(std::string("--weight-cache-mb: a whole number in 0..1048576, not ") + v); }
        else if (a == "--stall-ms") { if (!whole(v, 0, INT32_MAX, &stall_ms)) return refuse(std::string("--stall-ms: a whole number in 0..2147483647, not ") + v); }
        else if (a == "--log-file") log_file = v;
        else if (a == "--tool-rounds") { if (!whole(v, 1, 64, &tool_rounds)) return refuse(std::string("--tool-rounds: a whole number in 1..64, not ") + v); }
        else if (a == "--max-body-mb") { if (!whole(v, 1, 1024, &max_body_mb)) return refuse(std::string("--max-body-mb: a whole number in 1..1024, not ") + v); }
        else if (a == "--backend") backend = v;
        else if (a == "--threads") setenv("QML_CPU_THREADS", v, 1);         // read by the CPU backend
        else if (a == "--store-pg")
        {
            const char * c = strchr(v, ':');                  // SOCKET_DIR:DATABASE; without it the meta silently stayed in SQLite
            if (!c || c == v || !c[1])
                return refuse(std::string("--store-pg: SOCKET_DIR:DATABASE, not ") + v);
            setenv("QML_STORE_PG", v, 1);
        }           // read by qml_store_params_default
        else if (a == "--jwt-issuer") jwt_iss = v;
        else if (a == "--jwt-audience") jwt_aud = v;
        else if (a == "--trust-identity-headers") trust_headers = true;
        else if (a == "--image-dir") setenv("QML_IMAGE_DIR", v, 1);        // read by the safetensors loader
        else if (a == "--model-spec-dir") setenv("QML_MODEL_SPEC_DIR", v, 1);   // read by model/qml_model_spec
        else if (a == "--chat-spec-dir") setenv("QML_CHAT_SPEC_DIR", v, 1);     // read by model/tokenizer/qml_chat_spec
        else if (a == "--image-dtype")
        {
            if (strcmp(v, "keep") && strcmp(v, "f16") && strcmp(v, "bf16") && strcmp(v, "q8_0"))
                return refuse(std::string("--image-dtype: keep, f16, bf16 or q8_0, not ") + v);
            if (strcmp(v, "keep"))
                setenv("QML_IMAGE_DTYPE", v, 1);
            else
                unsetenv("QML_IMAGE_DTYPE");                  // keep wins over an inherited QML_IMAGE_DTYPE, as the other options do
        }
        else
            return refuse(a + ": in the option table but not read (src/server/qml_serve_main.cpp)");
    }
    // KEK through a PKCS#11 HSM: all four of its options; --kek-new makes a KEK and exits (no model, no store)
    if ((!kek_p11_module.empty() || kek_new) && (kek_p11_module.empty() || kek_p11_token.empty() || kek_p11_pin.empty() || kek_p11_key.empty()))
        return refuse("--kek-pkcs11-module, --kek-pkcs11-token, --kek-pkcs11-pin-file and --kek-pkcs11-key go together (--kek-new needs them too)");
    if (kek_new)
    {
        const qml_kek_pkcs11_t kc = { kek_p11_module.c_str(), kek_p11_token.c_str(), kek_p11_pin.c_str(), kek_p11_key.c_str(), "" };
        std::string line;
        if (qml_keyring_new_pkcs11(&kc, &line) != QML_OK)
            return refuse(std::string("--kek-new: ") + qml_last_error_detail());
        printf("%s\n", line.c_str());
        return 0;
    }
    if (!kek_p11_module.empty() && (!kek_file.empty() || kek_wrapped.empty()))
        return refuse(kek_wrapped.empty() ? "--kek-pkcs11-module needs --kek-wrapped-file (lines made with --kek-new)"
                                          : "--kek-file and --kek-pkcs11-module: one KEK source, not both");
    if (model.empty() || (store.empty() && !video_model_dir(model)) || (backend != "cuda" && backend != "cpu") || (rig_scope != "chat" && rig_scope != "user") ||
        (kv_store != "int8" && kv_store != "raw") || (restore_cost != "on" && restore_cost != "off") || restore_min_ms < 0)
        return usage(argv[0]);
    if (conv_branch != "on" && conv_branch != "off")
        return refuse("--conv-branch: on or off, not " + conv_branch);
    if (expert_host == 3 && ple_host)
        return refuse("--expert-host hybrid places the n-gram tables itself: no --ple-host with it");
    if (expert_cpu && !expert_host)
        return refuse("--expert-host-cpu needs --expert-host on or lend");
    if (expert_store_cpu && expert_store.empty())
        return refuse("--expert-store-cpu needs --expert-store (DeepSeek-V4.1)");
    if (expert_peer && (!expert_host || gpus < 2))
        return refuse("--expert-peer needs --expert-host on (or lend) and --gpus 2 or more");
    if (gpus > 2 && !expert_store.empty())
        return refuse("--gpus with --expert-store: DeepSeek-V4.1's own executor runs on one GPU or two (tensor parallel)");
    if (mtp_tokens > 1 && draft_model.empty() && (expert_store.empty() || mtp_tokens != 5 || gpus != 2))
        return refuse("--mtp-tokens above 1: DeepSeek-V4.1 DSpark (5) with --expert-store and --gpus 2, or a --draft-model");
    if (!draft_model.empty() && (mtp_tokens < 2 || gpus > 1 || !expert_store.empty()))
        return refuse("--draft-model: with --mtp-tokens 2 .. 15, one GPU, no --expert-store");
    if (draft_lookup && (mtp_tokens > 1 || !draft_model.empty() || gpus > 1 || !expert_store.empty() || batch_invariant == "off"))
        return refuse("--draft-lookup: one GPU, --batch-invariant on, --mtp-tokens 0 or 1, no --draft-model or --expert-store");
    if (gpus > 1 && expert_store_cpu)
        return refuse("--expert-store-cpu: not with --gpus 2 (every expert is on the GPUs)");
    const bool by_rest = interface != "db", by_db = interface != "rest";
    if (interface != "rest" && interface != "db" && interface != "rest,db" && interface != "db,rest")
        return refuse("--interface: rest, db or rest,db, not " + interface);
    if (by_db && video_model_dir(model))
        return refuse("--interface db: a video model has the HTTP interface only");
    if (!image_dir.empty() && !video_model_dir(model))
        return refuse("--image-model: with a video model folder as --model");
    if (!music_dir.empty() && !video_model_dir(model) && (!by_rest || backend != "cuda"))
        return refuse("--music-model: with the HTTP interface and --backend cuda");
    if (expert_store.empty() != engram.empty())
        return refuse("--expert-store and --engram go together (DeepSeek-V4.1)");
    if (!expert_store.empty() && expert_host)
        return refuse("--expert-store: the DeepSeek-V4.1 executor keeps its own expert tiers (no --expert-host)");
    if (rig_long_turn != "skip" && rig_long_turn != "part" && rig_long_turn != "whole")
        return refuse("--rig-long-turn: skip, part or whole, not " + rig_long_turn);
    if (date_line != "on" && date_line != "off")
        return refuse("--date-line: on or off, not " + date_line);
    if (tool_images != "on" && tool_images != "off")
        return refuse("--tool-images: on or off, not " + tool_images);
    if (image_gen != "on" && image_gen != "off")
        return refuse("--image-gen: on or off, not " + image_gen);
    if (block_char_china != "on" && block_char_china != "off" && block_char_china != "auto")
        return refuse("--block-char-china: on, off or auto, not " + block_char_china);
    if (block_char_other != "on" && block_char_other != "off" && block_char_other != "auto")
        return refuse("--block-char-other: on, off or auto, not " + block_char_other);
    if (share_scope != "none" && share_scope != "tenant" && share_scope != "global")
        return refuse("--share-scope: none, tenant or global, not " + share_scope);
    // values that were cut to their field's size without a word
    {
        qml_engine_params_t lim;
        qml_server_params_t slim;
        const std::pair<const char *, bool> longs[] = {
            {"--system", system_text.size() >= sizeof lim.system_prompt}, {"--tenant", tenant.size() >= sizeof lim.default_tenant},
            {"--kek-file", kek_file.size() >= sizeof lim.kek_path}, {"--anchor-file", anchor_file.size() >= sizeof lim.anchor_path},
            {"--kek-pkcs11-module", kek_p11_module.size() >= sizeof lim.kek_pkcs11_module},
            {"--kek-pkcs11-token", kek_p11_token.size() >= sizeof lim.kek_pkcs11_token},
            {"--kek-pkcs11-pin-file", kek_p11_pin.size() >= sizeof lim.kek_pkcs11_pin_path},
            {"--kek-pkcs11-key", kek_p11_key.size() >= sizeof lim.kek_pkcs11_key},
            {"--kek-wrapped-file", kek_wrapped.size() >= sizeof lim.kek_wrapped_path},
            {"--embed-model", embed_model.size() >= sizeof lim.embed_model}, {"--host", host.size() >= sizeof slim.bind_addr},
            {"--tenant", tenant.size() >= sizeof slim.default_tenant}};
        for (const auto & x : longs)
            if (x.second)
                return refuse(std::string(x.first) + ": too long");
    }
    // --log-file: stderr (the engine's and the server's log lines) appended to the file from here on
    if (!log_file.empty())
    {
        const int fd = open(log_file.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
        if (fd < 0)
            return refuse(std::string("--log-file ") + log_file + ": " + strerror(errno));
        fflush(stderr);
        dup2(fd, STDERR_FILENO);
        close(fd);
    }
    qml_engine_params_t ep;
    qml_engine_params_default(&ep, model.c_str(), store.c_str());
    ep.backend = backend == "cpu" ? QML_BACKEND_CPU : QML_BACKEND_CUDA;
    ep.n_slots = QML_CAST(uint32_t, slots);
    ep.max_ctx = QML_CAST(uint32_t, ctx);
    if (batch >= 0)
        ep.n_batch = QML_CAST(uint32_t, batch);
    if (prefill_batch >= 0)
        ep.n_batch_prefill = QML_CAST(uint32_t, prefill_batch);
    ep.max_queued_tenant = QML_CAST(uint32_t, max_q);
    ep.n_predict_default = QML_CAST(uint32_t, std::max(0, n_predict));   // -1 (llama.cpp's "no limit") = 0, until the end of the turn
    ep.grammar_ms = QML_CAST(uint32_t, grammar_ms);
    ep.kv_codec = QML_CAST(uint8_t, kv_store == "int8" ? QML_KV_CODEC_INT8_ABSMAX : QML_KV_CODEC_RAW);
    if (kv_dtype == "int8")
    {
        if (kv_store == "int8")
            return refuse("--kv-dtype int8 stores the rows as the GPU holds them: use --kv-store raw");
        ep.kv_dtype_k = ep.kv_dtype_v = QML_DTYPE_I8;
    }
    ep.restore_cost = restore_cost == "on" ? 1 : 0;
    ep.restore_min_ms = QML_CAST(uint32_t, restore_min_ms);
    ep.store.blob_budget_bytes = QML_CAST(uint64_t, store_budget_mb) << 20;   // 0 = no limit (the store's default)
    // TAWT on by default: the history is archived when a turn would pass the context (the model's trained
    // length unless --ctx) or when the KV pool cannot hold it, so a long chat keeps going; --window 0 turns it off
    ep.restore_window = window < 0 ? UINT32_MAX : QML_CAST(uint32_t, window);
    ep.tawt_keep = QML_CAST(uint32_t, keep);
    ep.tawt_repair_first = QML_CAST(uint8_t, repair_first);
    ep.tawt_archive_first = QML_CAST(uint8_t, archive_first);
    // RIG: bge-m3 next to the model unless named or turned off ("none")
    if (embed_model.empty())
    {
        const size_t slash = model.rfind('/');
        const std::string guess = (slash == std::string::npos ? std::string(".") : model.substr(0, slash)) + "/bge-m3-f16.gguf";
        if (access(guess.c_str(), R_OK) == 0)
            embed_model = guess;
    }
    if (embed_model != "none")
        snprintf(ep.embed_model, sizeof ep.embed_model, "%s", embed_model.c_str());
    if (embed_model.empty() || embed_model == "none")
    {
        // RIG needs the embedding model: say so instead of running without memory search unseen
        std::string unused;
        for (const char * o : {"--rig-k", "--rig-budget", "--rig-long-turn", "--rig-trigger", "--rig-decide", "--rig-cache-mb", "--rig-scope", "--rig-blocks", "--rig-filter",
                               "--rig-gates", "--rig-same-text", "--rig-select", "--rig-segments", "--rig-entities", "--rig-live-fact"})
            if (given.count(o))
                unused += std::string(" ") + o;
        fprintf(stderr, "qml_serve: %s: RIG (conversation memory search) is off%s%s\n",
                embed_model == "none" ? "--embed-model none" : "no embedding model (bge-m3-f16.gguf next to the model or --embed-model)",
                unused.empty() ? "" : "; these options do nothing:", unused.c_str());
    }
    ep.rig_top_k = QML_CAST(uint8_t, std::max(1, std::min(rig_k, 32)));
    ep.rig_cache_mb = QML_CAST(uint32_t, std::max(0, rig_cache_mb));
    ep.image_cache_mb = QML_CAST(uint32_t, image_cache_mb);
    ep.graph_cache = QML_CAST(uint32_t, graph_cache);
    ep.mtp_tokens = QML_CAST(uint32_t, mtp_tokens);
    ep.ple_host = QML_CAST(uint8_t, ple_host);
    ep.expert_host = QML_CAST(uint8_t, expert_host);
    ep.expert_cpu = QML_CAST(uint16_t, expert_cpu);
    ep.expert_store_cpu = QML_CAST(uint16_t, expert_store_cpu);
    ep.n_gpus = QML_CAST(uint32_t, gpus);
    ep.expert_peer = QML_CAST(uint8_t, expert_peer);
    ep.expert_store = expert_store.empty() ? nullptr : expert_store.c_str();
    ep.draft_model = draft_model.empty() ? nullptr : draft_model.c_str();
    ep.draft_lookup = QML_CAST(uint8_t, draft_lookup);
    ep.engram_path = engram.empty() ? nullptr : engram.c_str();
    ep.kv_wait_ms = QML_CAST(uint32_t, kv_wait_ms);
    ep.weight_cache_mb = QML_CAST(uint32_t, weight_cache_mb);
    if (rig_budget < 1)
        return usage(argv[0]);
    ep.rig_budget = QML_CAST(uint32_t, rig_budget);
    ep.rig_long_turn = rig_long_turn == "part" ? 1u : rig_long_turn == "whole" ? 2u : 0u;
    ep.conv_branch = conv_branch == "on" ? 1u : 0u;
    ep.rig_trigger = rig_trigger.empty() ? nullptr : rig_trigger.c_str();
    ep.rig_scope = rig_scope == "chat" ? 1 : 0;
    if (rig_blocks != "turn" && rig_blocks != "keep")
        return usage(argv[0]);
    ep.rig_keep_blocks = rig_blocks == "keep" ? 1 : 0;
    if (rig_filter != "on" && rig_filter != "off")
        return usage(argv[0]);
    ep.rig_no_filter = rig_filter == "off" ? 1 : 0;
    if (rig_same_text != "skip" && rig_same_text != "keep")
        return usage(argv[0]);
    ep.rig_keep_same_text = rig_same_text == "keep" ? 1 : 0;
    ep.rig_decide_dir = rig_decide.empty() ? nullptr : rig_decide.c_str();
    ep.rig_segments = rig_segments == "on" ? 1 : 0;
    if (rig_entities != "on" && rig_entities != "off")
        return usage(argv[0]);
    ep.rig_entities = rig_entities == "on" ? 1 : 0;
    if (rig_live_fact != "on" && rig_live_fact != "off")
        return usage(argv[0]);
    ep.rig_live_fact = rig_live_fact == "on" ? 1 : 0;
    if (batch_invariant != "on" && batch_invariant != "off")
        return usage(argv[0]);
    ep.batch_invariant = batch_invariant == "on" ? 1 : 0;
    ep.image_gen = image_gen == "on" ? 1 : 0;
    if (knowledge_query != "turn" && knowledge_query != "history")
        return usage(argv[0]);
    ep.knowledge_query = knowledge_query == "history" ? 1 : 0;
    ep.file_inline_tokens = QML_CAST(uint32_t, file_inline_tokens);
    ep.vision_path = vision.empty() ? nullptr : vision.c_str();
    ep.chat_template_path = chat_template_file.empty() ? nullptr : chat_template_file.c_str();
    ep.rig_decide_min = rig_decide_min;
    ep.rig_decide_k = rig_decide_k;
    if (rig_select != "fused" && rig_select != "lexical")
        return usage(argv[0]);
    ep.rig_lexical = rig_select == "lexical" ? 1 : 0;
    // today's date for every model (a template without its own date line gets one in the system text)
    ep.date_line = date_line == "off" ? 0 : 1;
    // the dates the model reads (system text, recalled and searched turns) are those of the host's time zone (TZ or /etc/localtime)
    const time_t tz_now = time(nullptr);
    struct tm tz_lt;
    if (localtime_r(&tz_now, &tz_lt))
        ep.tz_offset_min = QML_CAST(int16_t, tz_lt.tm_gmtoff / 60);
    ep.share_scope = share_scope == "tenant" ? QML_SHARE_TENANT : share_scope == "global" ? QML_SHARE_GLOBAL : QML_SHARE_NONE;
    snprintf(ep.kek_path, sizeof ep.kek_path, "%s", kek_file.c_str());
    snprintf(ep.kek_pkcs11_module, sizeof ep.kek_pkcs11_module, "%s", kek_p11_module.c_str());
    snprintf(ep.kek_pkcs11_token, sizeof ep.kek_pkcs11_token, "%s", kek_p11_token.c_str());
    snprintf(ep.kek_pkcs11_pin_path, sizeof ep.kek_pkcs11_pin_path, "%s", kek_p11_pin.c_str());
    snprintf(ep.kek_pkcs11_key, sizeof ep.kek_pkcs11_key, "%s", kek_p11_key.c_str());
    snprintf(ep.kek_wrapped_path, sizeof ep.kek_wrapped_path, "%s", kek_wrapped.c_str());
    snprintf(ep.anchor_path, sizeof ep.anchor_path, "%s", anchor_file.c_str());
    snprintf(ep.system_prompt, sizeof ep.system_prompt, "%s", system_text.c_str());
    snprintf(ep.default_tenant, sizeof ep.default_tenant, "%s", tenant.c_str());
    qml_server_params_t sp;
    qml_server_params_default(&sp);
    sp.port = QML_CAST(uint16_t, port);
    sp.n_io_threads = QML_CAST(uint16_t, io);
    snprintf(sp.bind_addr, sizeof sp.bind_addr, "%s", host.c_str());
    snprintf(sp.default_tenant, sizeof sp.default_tenant, "%s", tenant.c_str());
    std::string mname = model;
    while (mname.size() > 1 && mname.back() == '/')            // a model folder given as "DIR/": its name, not ""
        mname.pop_back();
    const size_t mslash = mname.rfind('/');
    snprintf(sp.model_name, sizeof sp.model_name, "%s", (mslash == std::string::npos ? mname : mname.substr(mslash + 1)).c_str());
    // identity verification (security/qml_auth.h)
    // --auth MODE or a comma-separated list of modes: the first is auth_mode
    {
        std::vector<std::string> modes;
        for (size_t p0 = 0; p0 <= auth.size();)
        {
            const size_t c = auth.find(',', p0);
            modes.push_back(auth.substr(p0, c == std::string::npos ? std::string::npos : c - p0));
            p0 = c == std::string::npos ? auth.size() + 1 : c + 1;
        }
        uint8_t mask = 0;
        for (size_t i = 0; i < modes.size(); i++)
        {
            const std::string & m = modes[i];
            if (m != "key" && m != "jwt" && m != "gateway")
                return usage(argv[0]);
            const uint8_t bit = QML_CAST(uint8_t, m == "jwt" ? 1 : m == "gateway" ? 2 : 0);
            if (i == 0)
                sp.auth_mode = bit;
            mask |= QML_CAST(uint8_t, 1u << bit);
        }
        if (modes.size() > 1)
            sp.auth_modes = mask;
    }
    if (key_file.size() >= sizeof sp.api_key_file || jwks_file.size() >= sizeof sp.jwks_file || gw_secret_file.size() >= sizeof sp.gateway_secret_file)
        return usage(argv[0]);
    snprintf(sp.api_key_file, sizeof sp.api_key_file, "%s", key_file.c_str());
    snprintf(sp.jwks_file, sizeof sp.jwks_file, "%s", jwks_file.c_str());
    snprintf(sp.gateway_secret_file, sizeof sp.gateway_secret_file, "%s", gw_secret_file.c_str());
    sp.trust_identity_headers = trust_headers ? 1 : 0;
    // deployment guard: key mode without a key file accepts every request, so it serves loopback only;
    // trusted identity headers raise roles from headers, so off loopback they need key holders (a key file) and are
    // reported. Identities for many users come from a backend (qml-os) through gateway signatures or JWTs
    {
        const bool key_on = sp.auth_modes ? (sp.auth_modes & 1u) != 0 : sp.auth_mode == 0;
        if (key_on && key_file.empty() && !is_loopback(host))
        {
            fprintf(stderr, "qml_serve: --host %s with key authentication and no --api-key-file would accept every request: give "
                            "--api-key-file, use --auth gateway or jwt, or serve on 127.0.0.1\n", host.c_str());
            return 2;
        }
        if (trust_headers && !is_loopback(host))
            fprintf(stderr, "qml_serve: warning: --trust-identity-headers on %s: holders of a key may claim any role through "
                            "X-QML-Role (development setting; use gateway signatures for a backend that names users)\n", host.c_str());
    }
    if (sp.auth_mode == 0 && !auth_file.empty())
        return refuse("--auth-file is the jwt or gateway file; key authentication reads --api-key-file (the file was ignored before 2026-10-31)");
    const std::string af = sp.auth_mode == 0 ? key_file : !auth_file.empty() ? auth_file
                         : sp.auth_mode == 1 ? jwks_file : gw_secret_file;
    if (af.size() >= sizeof sp.auth_file || jwt_iss.size() >= sizeof sp.jwt_issuer || jwt_aud.size() >= sizeof sp.jwt_audience)
        return usage(argv[0]);
    snprintf(sp.auth_file, sizeof sp.auth_file, "%s", af.c_str());
    if (cors.size() >= sizeof sp.cors_origin || pdf_tool.size() >= sizeof sp.pdf_tool || mcp_config.size() >= sizeof sp.mcp_config)
        return usage(argv[0]);
    snprintf(sp.cors_origin, sizeof sp.cors_origin, "%s", cors.c_str());
    snprintf(sp.pdf_tool, sizeof sp.pdf_tool, "%s", pdf_tool.c_str());
    if (price_file.size() >= sizeof sp.price_file)
        return refuse("--price-file: the path is too long");
    snprintf(sp.price_file, sizeof sp.price_file, "%s", price_file.c_str());
    snprintf(sp.mcp_config, sizeof sp.mcp_config, "%s", mcp_config.c_str());
    if (vla_dir.size() >= sizeof sp.vla_dir)
    {
        fprintf(stderr, "qml_serve: --vla path too long\n");
        return 2;
    }
    snprintf(sp.vla_dir, sizeof sp.vla_dir, "%s", vla_dir.c_str());
    if (vision.size() >= sizeof sp.vision_path)
    {
        fprintf(stderr, "qml_serve: --vision path too long\n");
        return 2;
    }
    snprintf(sp.vision_path, sizeof sp.vision_path, "%s", vision.c_str());
    sp.file_inline_tokens = QML_CAST(uint32_t, file_inline_tokens);
    sp.video_fps = QML_CAST(float, video_fps);
    sp.video_max_frames = QML_CAST(uint32_t, video_max_frames);
    if (train_expert_dir.size() >= sizeof sp.train_expert_dir)
    {
        fprintf(stderr, "qml_serve: --train-expert-dir path too long\n");
        return 2;
    }
    snprintf(sp.train_expert_dir, sizeof sp.train_expert_dir, "%s", train_expert_dir.c_str());
    if (router_store.size() >= sizeof sp.router_store || router_tenant.empty() || router_tenant.size() >= sizeof sp.router_tenant)
        return usage(argv[0]);
    snprintf(sp.router_store, sizeof sp.router_store, "%s", router_store.c_str());
    snprintf(sp.router_tenant, sizeof sp.router_tenant, "%s", router_tenant.c_str());
    if (tool_rounds > 0)
        sp.tool_rounds = QML_CAST(uint32_t, tool_rounds);
    if (max_body_mb > 0)
        sp.max_body_bytes = QML_CAST(uint32_t, max_body_mb) << 20;
    sp.stall_ms = QML_CAST(uint32_t, stall_ms);
    sp.tool_images = tool_images == "on" ? 1 : 0;
    sp.image_gen = image_gen == "on" ? 1 : 0;
    sp.block_char_china = block_char_china == "on" ? 1 : block_char_china == "auto" ? 2 : 0;
    sp.block_char_other = block_char_other == "on" ? 1 : block_char_other == "auto" ? 2 : 0;
    // options that do nothing without another one: said at start, the run goes on as before
    {
        const bool jwt = auth.find("jwt") != std::string::npos;
        const struct { bool bad; const char * what; } w[] = {
            {given.count("--anchor-file") && kek_file.empty() && kek_p11_module.empty(), "--anchor-file does nothing without --kek-file"},
            {(given.count("--rig-decide-min") || given.count("--rig-decide-k")) && rig_decide.empty(), "--rig-decide-min / -k do nothing without --rig-decide"},
            {given.count("--tawt-archive-first") && archive_first && !repair_first, "--tawt-archive-first 1 does nothing with --tawt-repair-first 0"},
            {given.count("--router-tenant") && router_store.empty(), "--router-tenant does nothing without --router-store"},
            {(given.count("--jwt-issuer") || given.count("--jwt-audience")) && !jwt, "--jwt-issuer / --jwt-audience do nothing without --auth jwt"},
            {given.count("--threads") && backend == "cuda", "--threads sets the CPU backend's threads; --backend is cuda"},
            {given.count("--rig-decide") && rig_blocks == "keep", "--rig-decide does nothing with --rig-blocks keep"},
            {(given.count("--tawt-keep") || given.count("--tawt-repair-first") || given.count("--tawt-archive-first")) && window == 0, "--tawt-* do nothing with --window 0"},
        };
        for (const auto & x : w)
            if (x.bad)
                fprintf(stderr, "qml_serve: warning: %s\n", x.what);
    }
    // the start log names the options and those that are not deployment settings, so a run's record shows its setup
    {
        std::string other;
        for (const std::string & g : given)
            if (const opt_t * od = opt_find(g); od && od->kind != OPER)
                other += " " + g + " (" + k_kind_name[od->kind] + ")";
        fprintf(stderr, "qml_serve: options: %s\n", given_text.c_str());
        if (!other.empty())
            fprintf(stderr, "qml_serve: options that are not deployment settings:%s\n", other.c_str());
    }
    snprintf(sp.jwt_issuer, sizeof sp.jwt_issuer, "%s", jwt_iss.c_str());
    snprintf(sp.jwt_audience, sizeof sp.jwt_audience, "%s", jwt_aud.c_str());
    if (music_dir.size() >= sizeof sp.music_dir)
        return refuse("--music-model: the path is too long");
    if (!music_dir.empty() && !std::ifstream(music_dir + "/vae/config.json").good())
        return refuse("--music-model: no vae/config.json in the folder");
    snprintf(sp.music_dir, sizeof sp.music_dir, "%s", music_dir.c_str());
    sp.music_device = video_model_dir(model) ? 0 : gpus;      // beside a language model: the first GPU its layers leave free
    if (video_model_dir(model))
    {
        // a video model folder (Wan2.2 T2V-A14B's experts, MiniMax-H3): the server runs it for OpenAI's Videos API and no language
        // model; the folder and the GPUs decide the rest (gen/qml_gen_video.h)
        if (model.size() >= sizeof sp.video_dir)
            return refuse("--model: the path is too long");
        snprintf(sp.video_dir, sizeof sp.video_dir, "%s", model.c_str());
        if (image_dir.size() >= sizeof sp.image_dir)
            return refuse("--image-model: the path is too long");
        if (!image_dir.empty() && !std::ifstream(image_dir + "/model_index.json").good())
            return refuse("--image-model: no model_index.json in the folder");
        snprintf(sp.image_dir, sizeof sp.image_dir, "%s", image_dir.c_str());
        qml_server_t * vs = nullptr;
        const qml_status_t vr = qml_server_create(nullptr, &sp, &vs);
        if (vr != QML_OK)
        {
            fprintf(stderr, "server: %s (%s)\n", qml_status_str(vr), qml_last_error_detail());
            return 1;
        }
        signal(SIGINT, on_signal);
        signal(SIGTERM, on_signal);
        signal(SIGPIPE, SIG_IGN);
        printf("qml_serve: %s on http://%s:%u (video model: /v1/videos)\n", sp.model_name, host.c_str(), qml_server_port(vs));
        fflush(stdout);
        while (!g_stop)
            pause();
        printf("qml_serve: stopping\n");
        qml_server_destroy(vs);
        return 0;
    }
    qml_engine_t * e = nullptr;
    qml_status_t r = qml_engine_create(&ep, &e);
    if (r != QML_OK)
    {
        fprintf(stderr, "engine: %s (%s)\n", qml_status_str(r), qml_last_error_detail());
        return 1;
    }
    qml_control_start(e);                                     // control commands posted to the store (qml_control.h)
    if (warm_up)
        warm_up_engine(e);
    qml_server_t * s = nullptr;
    if (by_rest)
        r = qml_server_create(e, &sp, &s);
    qml_db_server_t * db = nullptr;
    const bool rest_ok = r == QML_OK;
    if (rest_ok && by_db)
        r = qml_db_server_create(e, &db);
    if (r != QML_OK)
    {
        fprintf(stderr, "%s: %s (%s)\n", rest_ok ? "database interface" : "server", qml_status_str(r), qml_last_error_detail());
        if (s)
            qml_server_destroy(s);
        qml_engine_destroy(e);
        return 1;
    }
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    signal(SIGPIPE, SIG_IGN);
    if (s)
        printf("qml_serve: %s on http://%s:%u (%d slots, ctx %u)\n", sp.model_name, host.c_str(), qml_server_port(s), slots, qml_engine_max_ctx(e));
    if (db)
    {
        const qml_store_params_t & st = qml_engine_store(e)->params;
        const std::string where = st.profile == QML_STORE_LOCAL ? st.sqlite.path : std::string(st.pg.dbname) + " (PostgreSQL), schema " + st.pg.schema;
        printf("qml_serve: %s on the database %s (%d slots, ctx %u)\n", sp.model_name, where.c_str(), slots, qml_engine_max_ctx(e));
    }
    fflush(stdout);
    while (!g_stop)
        pause();
    printf("qml_serve: stopping\n");
    qml_db_server_destroy(db);
    if (s)
        qml_server_destroy(s);
    qml_engine_destroy(e);
    return 0;
}
