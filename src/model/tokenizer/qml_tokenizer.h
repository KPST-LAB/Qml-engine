// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/tokenizer/qml_tokenizer.h
//
// Native tokenizer (no llama.cpp / HF runtime dependency). Built from the
// vocabulary inside the model: GGUF tokenizer.ggml.* (phase 1), HF
// tokenizer.json later. Results are checked token-for-token against HF
// tokenizers.
//
// Supported: byte-level BPE ("gpt2" model) of the families in
// qml_pretok_specs.inc — Llama 3, Qwen 2/2.5/3, Qwen 3.5, DeepSeek V3 / LLM /
// Coder, GPT-OSS (o200k), GPT-2, Mistral Tekken — each checked against HF
// tokenizers. SentencePiece (Gemma, Llama 2) follows.
//
// Design points taken from the three engines and changed:
//   llama.cpp  native C++, GGUF-driven                    -> same
//   vLLM/SGLang tokenizer outside the GPU loop            -> runs on libevent I/O threads (no IPC)
//   vLLM/SGLang special-token strings in user text become
//              control tokens by default                  -> parsed only for trusted sources
//   all three  incremental detokenization                 -> qml_detok_t with UTF-8 boundary hold
//   none       provenance of tokens                       -> qml_tok_source_t per call, kept per turn
//
// Trust (qml_qtf.h): ENGINE and OPERATOR text may contain control tokens
// (chat template markers, tool-call tags); USER, TOOL (web search, RSS,
// connectors), RETRIEVAL and PEER_MODEL text never yields a control token —
// a "<|eot_id|>" inside a web page is encoded as ordinary characters, so a
// tool result cannot close a turn or forge a tool call.
//
// Thread safety: a tokenizer is immutable after create; every function may
// be called from any thread. qml_detok_t is per request.

#ifndef QML_TOKENIZER_H
#define QML_TOKENIZER_H

#include "qml/qml_qtf.h"
#include "qml/qml_model.h"

QML_EXTERN_C_BEGIN

typedef struct qml_tokenizer qml_tokenizer_t; // opaque

//------------------------------------------------------------
//Type : qml_pretok_family_t — families with a hand-written pre-tokenizer
//(every other family runs the regex VM of model/tokenizer/qml_pretok.h)
//------------------------------------------------------------
typedef enum
{
    QML_PRETOK_NONE   = 0,
    QML_PRETOK_LLAMA3 = 1,   // ... \p{N}{1,3} ...  (tokenizer.ggml.pre = "llama-bpe")
    QML_PRETOK_QWEN2  = 2,   // ... \p{N} ...       (tokenizer.ggml.pre = "qwen2")
} qml_pretok_family_t;

//------------------------------------------------------------
//Type : qml_tok_attr_t — token attribute (GGUF tokenizer.ggml.token_type)
//------------------------------------------------------------
typedef enum
{
    QML_TOKATTR_NORMAL       = 1,
    QML_TOKATTR_UNKNOWN      = 2,
    QML_TOKATTR_CONTROL      = 3,   // <|eot_id|>, <|start_header_id|>, <|im_start|> ...
    QML_TOKATTR_USER_DEFINED = 4,   // <think>, <tool_call> ... (treated like control for trust)
    QML_TOKATTR_UNUSED       = 5,
    QML_TOKATTR_BYTE         = 6,
} qml_tok_attr_t;

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_tokenizer_info_t
//------------------------------------------------------------
typedef struct
{
    uint32_t n_vocab;
    uint32_t n_merges;
    uint32_t n_special;        // CONTROL + USER_DEFINED tokens
    int32_t  bos_id;
    uint8_t  kind;             // qml_vocab_kind_t
    uint8_t  pretok;           // qml_pretok_family_t (QML_PRETOK_NONE = regex VM only)
    uint8_t  ignore_merges;    // a whole pre-token found in the vocabulary is emitted as is (Llama 3, o200k, Tekken)
    uint8_t  add_bos;
    uint8_t  nfc;              // 1 = NFC normalizer (Qwen 2/2.5/3/3.5)
    uint8_t  n_stage;          // pre-tokenizer stages
    uint8_t  all_bytes;        // 1 = every byte has a token: ill-formed UTF-8 is kept byte by byte;
                               // 0 = it becomes U+FFFD per maximal subpart (DeepSeek LLM / Coder)
    uint8_t  reserved[1];
    char     pre[32];          // GGUF tokenizer.ggml.pre of the family ("llama-bpe", "deepseek-v3", "gpt-4o", ...)
    uint8_t  fingerprint[32];  // SHA-256 of the canonical tokenizer IR (vocabulary, types, merges, normalizer,
                               // pre-tokenizer stages, regex dialect): equal fingerprint = equal tokenization
} qml_tokenizer_info_t;

QML_STATIC_ASSERT(sizeof(qml_tokenizer_info_t) == 88, "qml_tokenizer_info_t layout");

QML_PACK_END

//------------------------------------------------------------
//Func : qml_tokenizer_create
//builds the tokenizer from the model's GGUF vocabulary
//  in: m — opened model
//  in: out (out) — tokenizer
// out: QML_OK, QML_ERR_UNSUPPORTED (vocabulary kind or pre-tokenizer), QML_ERR_FORMAT
//------------------------------------------------------------
QML_API qml_status_t qml_tokenizer_create(const qml_model_base_t * m, qml_tokenizer_t ** out);

//------------------------------------------------------------
//Func : qml_tokenizer_open_file
//builds a tokenizer from a file without opening a model: a QMLT file
//(qml_qmlt.h, by magic) or the tokenizer keys of a GGUF file
//  in: path — .qmlt or .gguf
//  in: out (out) — tokenizer
// out: QML_OK, QML_ERR_IO, QML_ERR_UNSUPPORTED, QML_ERR_FORMAT, QML_ERR_INTEGRITY, QML_ERR_MISMATCH
//------------------------------------------------------------
QML_API qml_status_t qml_tokenizer_open_file(const char * path, qml_tokenizer_t ** out);

//------------------------------------------------------------
//Func : qml_tokenizer_save_qmlt
//writes the tokenizer IR as a QMLT file (converter output: GGUF -> QMLT).
//Written to path + ".tmp" and renamed, so a reader never sees a partial file.
//  in: t — tokenizer
//  in: path — output file
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_tokenizer_save_qmlt(const qml_tokenizer_t * t, const char * path);

//------------------------------------------------------------
//Func : qml_tokenizer_load_qmlt
//reads and validates a QMLT file: magic, versions, header and section
//CRC-32C, section consistency, Unicode table tag, and the fingerprint
//recomputed from the IR against the header's
//  in: path — .qmlt file
//  in: out (out) — tokenizer
// out: QML_OK, QML_ERR_IO, QML_ERR_FORMAT, QML_ERR_INTEGRITY, QML_ERR_UNSUPPORTED, QML_ERR_MISMATCH
//------------------------------------------------------------
qml_status_t qml_tokenizer_load_qmlt(const char * path, qml_tokenizer_t ** out);

//------------------------------------------------------------
//Func : qml_tokenizer_destroy
//frees the tokenizer
//  in: t — tokenizer (NULL is a no-op)
// out: none
//------------------------------------------------------------
QML_API void qml_tokenizer_destroy(qml_tokenizer_t * t);

//------------------------------------------------------------
//Func : qml_tokenizer_info
//vocabulary facts and fingerprint (goes into QTF / QSF headers)
//  in: t — tokenizer
//  in: out (out) — info
// out: none
//------------------------------------------------------------
QML_API void qml_tokenizer_info(const qml_tokenizer_t * t, qml_tokenizer_info_t * out);

//------------------------------------------------------------
//Func : qml_tokenize
//text to token ids. Special-token strings are parsed into control tokens
//only when the source is trusted (qml_tok_source_trust).
//  in: t — tokenizer
//  in: text, len — UTF-8 text (invalid bytes are encoded byte by byte)
//  in: source — qml_tok_source_t of the text
//  in: add_bos — 1 = prepend BOS
//  in: out (out), max_out — token ids
// out: token count (may exceed max_out: then nothing beyond max_out is written
//      and the caller retries with a larger buffer), or a negative qml_status_t
//------------------------------------------------------------
QML_API int32_t qml_tokenize(const qml_tokenizer_t * t, const char * text, size_t len, qml_tok_source_t source,
                     int add_bos, int32_t * out, int32_t max_out);

//------------------------------------------------------------
//Func : qml_token_attr
//  in: t — tokenizer
//  in: token — token id
// out: qml_tok_attr_t, QML_TOKATTR_UNKNOWN for an id out of range
//------------------------------------------------------------
QML_API qml_tok_attr_t qml_token_attr(const qml_tokenizer_t * t, int32_t token);

//------------------------------------------------------------
//Func : qml_token_find
//id of a token by its exact vocabulary text (template rendering, tool tags)
//  in: t — tokenizer
//  in: text — token text as stored ("<|eot_id|>", "<tool_call>")
// out: token id, or QML_ERR_NOT_FOUND
//------------------------------------------------------------
QML_API int32_t qml_token_find(const qml_tokenizer_t * t, const char * text);

//------------------------------------------------------------
//Func : qml_token_piece
//bytes of one token
//  in: t — tokenizer
//  in: token — token id
//  in: render_control — 1 = control tokens are written as their text, 0 = as nothing
//  in: buf (out), buf_size — destination (not NUL-terminated)
// out: bytes written, 0 for a suppressed control token, QML_ERR_SHORT_BUFFER, QML_ERR_INVALID_ARG
//------------------------------------------------------------
QML_API int32_t qml_token_piece(const qml_tokenizer_t * t, int32_t token, int render_control, char * buf, size_t buf_size);

//------------------------------------------------------------
//Type : qml_detok_t — incremental detokenizer state (one per streaming request)
//holds the bytes of an incomplete UTF-8 sequence until the token that
//completes it arrives, so every emitted chunk is valid UTF-8.
//------------------------------------------------------------
QML_PACK_BEGIN
typedef struct
{
    uint8_t  pending[8];
    uint8_t  n_pending;
    uint8_t  render_control;
    uint8_t  reserved[6];
} qml_detok_t;
QML_PACK_END

//------------------------------------------------------------
//Func : qml_detok_init
//resets the state
//  in: d (out) — state
//  in: render_control — passed to qml_token_piece
// out: none
//------------------------------------------------------------
QML_API void qml_detok_init(qml_detok_t * d, int render_control);

//------------------------------------------------------------
//Func : qml_detok_push
//appends one token; writes the complete UTF-8 bytes now available
//  in: t — tokenizer
//  in: d — state
//  in: token — next generated token
//  in: buf (out), buf_size — destination (>= 64 + longest token is always enough)
// out: bytes written (0 while a character is incomplete), QML_ERR_SHORT_BUFFER
//------------------------------------------------------------
QML_API int32_t qml_detok_push(const qml_tokenizer_t * t, qml_detok_t * d, int32_t token, char * buf, size_t buf_size);

//------------------------------------------------------------
//Func : qml_detok_flush
//end of stream: writes held bytes as U+FFFD replacement characters
//  in: d — state
//  in: buf (out), buf_size — destination (>= 24)
// out: bytes written
//------------------------------------------------------------
int32_t qml_detok_flush(qml_detok_t * d, char * buf, size_t buf_size);

//------------------------------------------------------------
//Func : qml_context_new_turn
//formats one turn with the model's chat template and tokenizes it into QTF
//rows: template markers as ENGINE (trusted), the content with its own source
//  in: t — tokenizer
//  in: role — qml_turn_role_t
//  in: source — qml_tok_source_t of the content
//  in: text — content
//  in: turn_no, pos0 — numbering continued from the session's QTF
//  in: out (out), max_out — rows with role / flags / EOG marks set
//  in: meta (out) — provenance row of the turn
// out: row count, or a negative qml_status_t (QML_ERR_SHORT_BUFFER)
//------------------------------------------------------------
QML_API int32_t qml_context_new_turn(const qml_tokenizer_t * t, qml_turn_role_t role, qml_tok_source_t source,
                             const char * text, int64_t turn_no, int32_t pos0,
                             qml_token_rec_t * out, int32_t max_out, qml_turn_meta_t * meta);

#define QML_TURN_F_OPEN_HEADER 0x1u   // the turn's header is already in the context (Gemma first user turn)

//------------------------------------------------------------
//Func : qml_context_new_turn_ex
//qml_context_new_turn with flags (QML_TURN_F_OPEN_HEADER: no header)
//  in: as qml_context_new_turn; flags
// out: row count, or a negative qml_status_t
//------------------------------------------------------------
QML_API int32_t qml_context_new_turn_ex(const qml_tokenizer_t * t, qml_turn_role_t role, qml_tok_source_t source,
                                const char * text, int64_t turn_no, int32_t pos0, uint32_t flags,
                                qml_token_rec_t * out, int32_t max_out, qml_turn_meta_t * meta);

//------------------------------------------------------------
//Func : qml_template_system_open
//  in: t — tokenizer
// out: 1 when a system turn leaves the first user turn's header open (Gemma), else 0
//------------------------------------------------------------
QML_API int qml_template_system_open(const qml_tokenizer_t * t);

//------------------------------------------------------------
//Func : qml_template_system_always
//  in: t — tokenizer
// out: 1 when the chat format writes a system turn without a system text (DeepSeek-V4.1 with thinking: its reasoning-effort
//      line; Ergo: the template's default system text); qml_context_system_turn gives 0 rows when it writes none
//------------------------------------------------------------
QML_API int qml_template_system_always(const qml_tokenizer_t * t);

//------------------------------------------------------------
//Type : qml_chat_date_t — date policy of one session (A + C):
//the system turn carries the creation day and is never re-tokenized; on the
//first request of a later day a "Today Date" system turn is appended.
//Stored with the session (session meta, M5).
//------------------------------------------------------------
QML_PACK_BEGIN
typedef struct
{
    int32_t fixed_day;        // days since 1970-01-01 (in tz_offset_min): written in the system turn
    int32_t last_day;         // day the model was last told (system turn or notice turn)
    int16_t tz_offset_min;    // minutes east of UTC (tenant setting)
    uint8_t enabled;          // 1 = the template carries a date (qml_chat_template_has_date)
    uint8_t reserved[1];
} qml_chat_date_t;
QML_PACK_END

QML_STATIC_ASSERT(sizeof(qml_chat_date_t) == 12, "qml_chat_date_t layout");

//------------------------------------------------------------
//Func : qml_chat_day
//calendar day of a time in a fixed UTC offset
//  in: unix_s — seconds since 1970-01-01 UTC
//  in: tz_offset_min — minutes east of UTC
// out: days since 1970-01-01 in that offset
//------------------------------------------------------------
QML_API int32_t qml_chat_day(int64_t unix_s, int16_t tz_offset_min);

//------------------------------------------------------------
//Func : qml_chat_date_format
//day number as the Llama 3.1+ template writes it: "%d %b %Y" in the C locale
//  in: day — days since 1970-01-01
//  in: buf (out), size — destination (>= 12)
// out: characters written (excluding NUL), or QML_ERR_SHORT_BUFFER
//------------------------------------------------------------
int32_t qml_chat_date_format(int32_t day, char * buf, size_t size);

//------------------------------------------------------------
//Func : qml_chat_split_turns
//turns of a conversation text that carries its chat template markers (Llama 3, ChatML, Gemma,
//harmony); content without white space at both ends, a Llama 3 system turn without its date lines
//  in: text — rendered with control tokens; fn, user — called per turn (role qml_turn_role_t)
// out: turns found (0 = no markers recognized)
//------------------------------------------------------------
QML_API size_t qml_chat_split_turns(const char * text, void (*fn)(void * user, uint8_t role, const char * s, size_t n), void * user);

//------------------------------------------------------------
//Func : qml_chat_date_init
//date state of a new session: the creation day is fixed for the session
//  in: d (out) — state
//  in: now_unix_s — creation time
//  in: tz_offset_min — minutes east of UTC (tenant setting)
//  in: enabled — 1 = the model's template carries a date (qml_chat_template_has_date)
// out: none
//------------------------------------------------------------
QML_API void qml_chat_date_init(qml_chat_date_t * d, int64_t now_unix_s, int16_t tz_offset_min, int enabled);

//------------------------------------------------------------
//Func : qml_chat_template_has_date
//  in: tmpl — chat template text (GGUF tokenizer.chat_template), NULL allowed
// out: 1 when the template writes "Today Date" (Llama 3.1 / 3.2 / 3.3), else 0
//------------------------------------------------------------
QML_API int qml_chat_template_has_date(const char * tmpl);

//------------------------------------------------------------
//Func : qml_context_system_turn
//the session's system turn. For the Llama 3 template with dates enabled the
//content is preceded by "Cutting Knowledge Date: December 2023\nToday Date:
//<fixed day>\n\n" exactly as the template writes it; the date is the
//session's creation day and the turn is never re-tokenized (policy A).
//With the Llama 3 template and dates enabled the turn exists even when
//text is "" (the template always emits it).
//  in: t — tokenizer
//  in: source — qml_tok_source_t of the system text (OPERATOR / ENGINE / USER)
//  in: text — system text ("" allowed)
//  in: d — date state (NULL = no date lines)
//  in: turn_no, pos0 — numbering (normally 0, after BOS)
//  in: out (out), max_out — rows
//  in: meta (out) — provenance row
// out: row count, or a negative qml_status_t
//------------------------------------------------------------
QML_API int32_t qml_context_system_turn(const qml_tokenizer_t * t, qml_tok_source_t source, const char * text,
                                const qml_chat_date_t * d, int64_t turn_no, int32_t pos0,
                                qml_token_rec_t * out, int32_t max_out, qml_turn_meta_t * meta);

//------------------------------------------------------------
//Func : qml_context_date_turn
//policy C: on the first request after the calendar day changed, a system
//turn "Today Date: <day>" is appended (the system turn itself is never
//changed, so the token log stays append-only). No-op on the same day or
//when dates are disabled.
//  in: t — tokenizer
//  in: d — date state (last_day updated when a turn is produced)
//  in: now_unix_s — request time
//  in: turn_no, pos0 — numbering continued from the session's QTF
//  in: out (out), max_out — rows
//  in: meta (out) — provenance row (source ENGINE)
// out: row count (0 = no notice needed), or a negative qml_status_t
//------------------------------------------------------------
QML_API int32_t qml_context_date_turn(const qml_tokenizer_t * t, qml_chat_date_t * d, int64_t now_unix_s,
                              int64_t turn_no, int32_t pos0, qml_token_rec_t * out, int32_t max_out,
                              qml_turn_meta_t * meta);

//------------------------------------------------------------
//Type : qml_template_kind_t — built-in chat template family of a vocabulary
//------------------------------------------------------------
typedef enum
{
    QML_TMPL_NONE    = 0,
    QML_TMPL_LLAMA3  = 1,
    QML_TMPL_CHATML  = 2,
    QML_TMPL_GEMMA   = 3,
    QML_TMPL_HARMONY = 4,
    QML_TMPL_JINJA   = 5,   // the model's own template as derived turn pieces (qml_jinja.h)
} qml_template_kind_t;

//------------------------------------------------------------
//Func : qml_template_kind
//  in: t — tokenizer
// out: qml_template_kind_t
//------------------------------------------------------------
QML_API int qml_template_kind(const qml_tokenizer_t * t);

struct qml_chat_spec;
//------------------------------------------------------------
//Func : qml_tokenizer_chat
//  in: t — tokenizer
// out: its chat format spec (model/tokenizer/qml_chat_spec.h), NULL when it has none
//------------------------------------------------------------
QML_API const struct qml_chat_spec * qml_tokenizer_chat(const qml_tokenizer_t * t);

struct qml_call_syntax;
//------------------------------------------------------------
//Func : qml_tokenizer_call_syntax
//  in: t — tokenizer
// out: the tool call syntax found from its chat template (model/tokenizer/qml_call_syntax.h; mode NONE = none)
//------------------------------------------------------------
QML_API const struct qml_call_syntax * qml_tokenizer_call_syntax(const qml_tokenizer_t * t);

//------------------------------------------------------------
//Func : qml_template_gen_think
//  in: t — tokenizer
// out: 1 when the generation prompt opens a reasoning block (ends with "<think>": GLM-4.7; or with the open marker of
//      the chat format's think rule: Ergo "<ctrl1>"), so the answer starts inside it without writing the marker; else 0
//------------------------------------------------------------
QML_API int qml_template_gen_think(const qml_tokenizer_t * t);

//------------------------------------------------------------
//Func : qml_context_assistant_turn
//an earlier assistant message with its reasoning and / or tool calls as the template writes it in history: a model's
//own template (or a built-in family going through its template) renders it with reasoning_content (GLM-4.7 keeps
//it, Qwen3.5 drops it before the last question); other families leave the reasoning out
//  in: t; source; content; reasoning ("" = none); calls, n_calls; turn_no, pos0; out (out), max_out; meta (out)
// out: row count, or a negative qml_status_t
//------------------------------------------------------------
QML_API int32_t qml_context_assistant_turn(const qml_tokenizer_t * t, qml_tok_source_t source, const char * content, const char * reasoning,
                                   const qml_tool_call_t * calls, uint32_t n_calls, int64_t turn_no, int32_t pos0,
                                   qml_token_rec_t * out, int32_t max_out, qml_turn_meta_t * meta);

//------------------------------------------------------------
//Func : qml_template_tool_cont
//  in: t — tokenizer
// out: the end-of-generation token after which tool results go on inside the same assistant turn (Gemma 4
//      "<|tool_response>"), -1 = the template closes the turn after the calls
//------------------------------------------------------------
QML_API int32_t qml_template_tool_cont(const qml_tokenizer_t * t);

//------------------------------------------------------------
//Func : qml_template_tool_opens_answer
//  in: t — tokenizer
// out: 1 when tool result rows end with what the template writes before the answer (no assistant header after them)
//------------------------------------------------------------
QML_API int qml_template_tool_opens_answer(const qml_tokenizer_t * t);

//------------------------------------------------------------
//Func : qml_template_tools
//  in: t — tokenizer
// out: 1 when the template has a tool format (built-in families, or a model template that writes tools)
//------------------------------------------------------------
QML_API int qml_template_tools(const qml_tokenizer_t * t);

//------------------------------------------------------------
//Func : qml_tokenizer_think_scope
//the enable_thinking setting the turns built next on the calling thread follow (templates that read it)
//  in: think — 0 false, 1 true, -1 the template's own default
// out: the previous setting (to restore)
//------------------------------------------------------------
QML_API int qml_tokenizer_think_scope(int think);

//------------------------------------------------------------
//Func : qml_tokenizer_text_scope
//what precedes the turns built next on the calling thread: 1 = a row of text (not a special token), 0 = a special token or
//nothing. SentencePiece vocabularies with add_space_prefix put "▁" before a turn's first text only after a special token,
//as llama.cpp tokenizes a whole prompt (Vicuna's "USER: ... \nASSISTANT:"); each built turn sets it from its last row
//  in: text — 1 / 0
// out: the previous setting
//------------------------------------------------------------
QML_API int qml_tokenizer_text_scope(int text);

//------------------------------------------------------------
//Func : qml_template_system_last
//  in: t — tokenizer
// out: what follows the system text when the template writes it into the conversation's last user message (Mistral v3 /
//      Pixtral: "\n\n"; the caller puts system text + this before that message's content, earlier user turns get none),
//      NULL when the template writes a system turn of its own
//------------------------------------------------------------
QML_API const char * qml_template_system_last(const qml_tokenizer_t * t);

//------------------------------------------------------------
//Func : qml_template_user_tail
//the rows a user turn ends with after its content when they hold no end-of-turn token (Vicuna "\n"): image rows go
//before them
//  in: t — tokenizer; out (out), max_out — token ids
// out: count (0 when the tail has an end-of-turn token or is empty), or QML_ERR_SHORT_BUFFER
//------------------------------------------------------------
QML_API int32_t qml_template_user_tail(const qml_tokenizer_t * t, int32_t * out, int32_t max_out);

//------------------------------------------------------------
//Func : qml_tokenizer_effort_scope
//reasoning effort of the system turns built next on this thread (harmony "Reasoning:" line; a model's own template that
//reads reasoning_effort)
//  in: effort — 0 the template's default (medium), 1 low, 2 medium, 3 high
// out: the previous setting (to restore)
//------------------------------------------------------------
QML_API int qml_tokenizer_effort_scope(int effort);

//------------------------------------------------------------
//Func : qml_template_think_vars
//  in: t — tokenizer
// out: 1 when the chat template reads enable_thinking (Qwen3 / Qwen3.5 / GLM / Gemma 4) and both settings are known
//------------------------------------------------------------
QML_API int qml_template_think_vars(const qml_tokenizer_t * t);

//------------------------------------------------------------
//Func : qml_template_think_prefill
//  in: t — tokenizer; think — 0 / 1
// out: text the template writes after the family's generation prompt under that setting (Qwen3.5 thinking
//      "<think>\n", Qwen3 / Qwen3.5 off "<think>\n\n</think>\n\n"); "" for a model's own template
//------------------------------------------------------------
QML_API const char * qml_template_think_prefill(const qml_tokenizer_t * t, int think);

//------------------------------------------------------------
//Func : qml_template_think_open
//  in: t — tokenizer; think — 0 / 1, -1 = the template's default
// out: 1 when the answer starts inside a think block
//------------------------------------------------------------
QML_API int qml_template_think_open(const qml_tokenizer_t * t, int think);

//------------------------------------------------------------
//Func : qml_template_think_off
//  in: t — tokenizer
// out: the text that follows the generation prompt for an answer without reasoning: the rest of the empty
//      block "<think>\n\n</think>\n\n" (what a reasoning template renders with enable_thinking false); the
//      whole block when the generation prompt does not open one (built-in families too). The caller decides
//      whether the template reasons at all (its text has "</think>"). A format with other markers: the head of its
//      answer without reasoning (Muse Glimmer " to=user<|message|>", which also rules out a tool call), or "" when it
//      has none (Mistral 5: no answer without reasoning)
//------------------------------------------------------------
QML_API const char * qml_template_think_off(const qml_tokenizer_t * t);

//------------------------------------------------------------
//Func : qml_context_system_turn_tools
//system turn of a new session with tools (see the implementation for each template)
//  in: as qml_context_system_turn; tools_json — OpenAI tools array (NULL = without tools)
// out: row count, or a negative qml_status_t
//------------------------------------------------------------
QML_API int32_t qml_context_system_turn_tools(const qml_tokenizer_t * t, qml_tok_source_t source, const char * text,
                                      const char * tools_json, const qml_chat_date_t * d, int64_t turn_no,
                                      int32_t pos0, qml_token_rec_t * out, int32_t max_out, qml_turn_meta_t * meta);

//------------------------------------------------------------
//Func : qml_context_tool_call_turn
//an earlier assistant turn with tool calls
//  in: t; source; content; calls, n_calls; turn_no, pos0; out (out), max_out; meta (out)
// out: row count, or a negative qml_status_t
//------------------------------------------------------------
int32_t qml_context_tool_call_turn(const qml_tokenizer_t * t, qml_tok_source_t source, const char * content,
                                   const qml_tool_call_t * calls, uint32_t n_calls, int64_t turn_no, int32_t pos0,
                                   qml_token_rec_t * out, int32_t max_out, qml_turn_meta_t * meta);

//------------------------------------------------------------
//Func : qml_context_tool_turn
//tool results (name, content in .arguments)
//  in: t; source; results, n; turn_no, pos0; out (out), max_out; meta (out)
// out: row count, or a negative qml_status_t
//------------------------------------------------------------
QML_API int32_t qml_context_tool_turn(const qml_tokenizer_t * t, qml_tok_source_t source, const qml_tool_call_t * results,
                              uint32_t n, int64_t turn_no, int32_t pos0, qml_token_rec_t * out, int32_t max_out,
                              qml_turn_meta_t * meta);

QML_EXTERN_C_END

#ifdef __cplusplus
#include <string>

//------------------------------------------------------------
//Func : qml_chat_tools_user_prefix
//Llama 3: the tool list placed before the first user message ("" for other templates)
//  in: t; tools_json; out (out)
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
QML_API qml_status_t qml_chat_tools_user_prefix(const qml_tokenizer_t * t, const char * tools_json, std::string & out);

//------------------------------------------------------------
//Func : qml_chat_by_recipient
//an answer made of messages that each name their recipient (Muse Glimmer: " to=self<|message|>REASONING<|eom|><|start|>
//assistant to=user<|message|>ANSWER<|eot|>"; to=commentary text before calls, to=TOOL one call)
//  in: open — the reasoning open marker of the chat format
// out: true when that marker is such a message head (" to=...<|message|>")
//------------------------------------------------------------
QML_API bool qml_chat_by_recipient(const char * open);

//------------------------------------------------------------
//Func : qml_chat_answer_split
//an answer of a reasoning model as llama.cpp's reasoning format "auto" splits it: Qwen3 / DeepSeek
//<think>...</think> and the harmony analysis channel are reasoning, the rest (harmony: the final
//channel) is content; text without those markers is all content
//  in: text, n — answer rendered with control tokens
//  in: content (out), reasoning (out)
//  in: open, close — reasoning markers (the chat format's think rule, qml_chat_reasoning_of)
// out: none
//------------------------------------------------------------
QML_API void qml_chat_answer_split(const char * text, size_t n, std::string & content, std::string & reasoning,
                           const char * open = "<think>", const char * close = "</think>");

//------------------------------------------------------------
//Type : qml_turn_marks_t — what a model's chat format writes around each role's content, for splitting a rendered
//conversation of a format the built-in list (qml_chat_split_turns) does not know. [i] = system, user, assistant, tool;
//an empty head = the format has no such role; an empty assistant head with a tail = answers follow the user turn's tail (Mistral)
//------------------------------------------------------------
struct qml_turn_marks_t
{
    std::string head[4];
    std::string tail[4];
    std::string gen;       // the generation prompt when the assistant head goes on past it: an answer with reasoning starts
                           // with it alone (DeepSeek-V4.1: head "<｜Assistant｜></think>", such an answer "<｜Assistant｜><think>"); "" = none
};

//------------------------------------------------------------
//Func : qml_tokenizer_turn_marks
//the turn texts of the tokenizer's chat format: a spec file's pieces, or the pieces derived from the model's own
//template (qml_jinja.h)
//  in: t; out (out)
// out: true when the format has role heads (false: harmony, or no chat format)
//------------------------------------------------------------
QML_API bool qml_tokenizer_turn_marks(const qml_tokenizer_t * t, qml_turn_marks_t * out);

//------------------------------------------------------------
//Func : qml_chat_split_turns_marks
//qml_chat_split_turns, and for a text none of its built-in formats matches, the turns found by the format's own
//role heads (a turn ends at its role's tail or at the next head): a new model's format needs no code
//  in: text; m — marks (NULL = built-in formats only); fn, user — called per turn
// out: turns found
//------------------------------------------------------------
QML_API size_t qml_chat_split_turns_marks(const char * text, const qml_turn_marks_t * m,
                                  void (*fn)(void * user, uint8_t role, const char * s, size_t n), void * user);
#endif

#endif // QML_TOKENIZER_H
