// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// rig/qml_retrieval.h — RIG (Retrieval Injection Gate): a user's earlier turns in front of
// the new turn
//
// Index: every finished turn of a user becomes one row (user text + answer) in the store's
// RIG index, scoped to tenant::user::agent across sessions, with its bge-m3 vector
// (rig) and a lexical form for FTS5 BM25.
// Select, for a new turn:
//   1. embedding rank: cosine of the question vector with every row of the scope
//   2. lexical rank: BM25 of the question terms (Korean words as character bigrams, other words
//      whole; FTS5 porter stems English)
//   3. reciprocal-rank fusion of the two (k = 60); rows still in the live context of the current
//      session, and rows injected before, are left out
//   4. the top k, shown newest first with their dates, the newest marked [최신]
// No confidence gate: on the Korean set a gate only lost answers (63-76 of 112 against 91 without),
// and the reader answers "not in the records" when nothing fits. Measured
// choices: Korean questions — bge-m3 found the turn in the top 3 for 93 of 96, character-bigram
// BM25 59; English long histories (LongMemEval) — BM25 7/9, bge-m3 5/9, full history 4/9.
// Hence both ranks.

#ifndef QML_RETRIEVAL_H
#define QML_RETRIEVAL_H

#include "qml/qml_store.h"
#include "rig/qml_embed.h"

QML_EXTERN_C_BEGIN

QML_PACK_BEGIN

//------------------------------------------------------------
//Type : qml_rig_params_t
//------------------------------------------------------------
typedef struct
{
    uint32_t top_k;            // rows injected (default 5)
    uint32_t lex_k;            // BM25 candidates (default 30)
    uint32_t user_chars;       // characters of the user part shown per row (default 600)
    uint32_t answer_chars;     // characters of the answer part shown per row (default 300)
    int16_t  tz_offset_min;    // dates shown in this offset (minutes east of UTC)
    uint8_t  session_only;     // 1 = rows of the requesting session only (RIG per chat); 0 = the user's sessions
    uint8_t  english;          // 1 = the block in English (a question without Hangul: an English chat answered in
                               //     Korean after a Korean block), 0 = Korean
    uint32_t max_chars;        // characters of all rows in the block (default 3000, 0 = no limit): the
                               // highest-ranked rows that fit are kept
    uint32_t live_cut;         // 1 (default) = the asking session's live rows (turn >= live_min_turn, in its context)
                               // are ranked with the others and go in as records as well (not the last exchange): among
                               // dozens of facts of one sentence form in the context the model answers another one's
                               // (the memory test, Qwen3-30B; llama.cpp the same), next to the question the right one.
                               // And when the question has identifiers (words with a number: "해솔2", "EPH9DU") and
                               // some row has one, rows with none are left out ("해솔5" for "해솔2", unrelated turns).
                               // 0 = live rows left out of the ranking and no row left out (the conversation search tool)
    const float * probes;      // embeddings of unrelated questions (the engine's, as for reference data), n_probes x
                               // the embedder dimension: each user's relevance threshold is measured with them; NULL =
                               // no threshold (every row ranks)
    uint32_t n_probes;
    const char * question;     // the question (qml_rig_block: which line the "latest" mark goes on); NULL = none
    uint32_t in_context;       // qml_rig_block: 1 = every row is in the asking session's context (live): the header
                               // without "say you do not know when the records do not have it" (the model has the
                               // conversation; with it, a model answered a statement turn with "the records do not
                               // have it, so I do not know" and later questions copied that answer)
    uint32_t skip_live;        // RIG as TAWT logic (--rig-blocks turn): rows still in this session's context are no
                               // candidates at all (not ranked, not counted for the identifier rule or the threshold):
                               // only archived turns come back. Ranked in, the earlier questions of the same form took
                               // every place in both lists and raised the gate (a memory test through the web UI, H200: 41 / 300)
    uint32_t no_filter;        // 1 = no identifier filter and no relevance threshold (qml_serve --rig-filter off): the rows
                               // rank by embedding + BM25 alone, as the qml-router recall of its 20,000-turn test
    uint32_t lexical_only;     // 1 = the qml-router recall of its 20,000-turn test and the multi-agent runs as it was: every
                               // word of the question in one FTS5 OR-query, BM25 order alone (no embedding, no fusion),
                               // the top_k rows (qml_serve --rig-select lexical); 0 = embedding + BM25 fused (default)
    uint32_t keep_same_text;   // 0 (default) = a row whose user text is the question's (spaces and ASCII case aside) is no
                               // candidate, answered or not: the same message again (an executor's step report) brought
                               // back its old answers and the model copied them; 1 = as before (only unanswered ones)
    uint32_t segments;         // 0 (default) = off; N = the session's turns as segments of counters:
                               // a counter is an English word of letters before a number of digits ("Shift 3",
                               // "job 2") that has had two values or more; a segment is the run of turns from one of its
                               // values to the next. A question naming a value with one segment (an address) gets that
                               // segment's archived rows in the question's BM25 order, up to N, each with score -1 (out must
                               // hold max(top_k, N)); a question that changes a counter's value (a new job, a new attempt)
                               // is a new instruction and gets no row; any other question as without it
    uint32_t entities;         // 0 (default) = off; N = entity lookup (qml_serve --rig-entities on,
                               // the qml-router entity index): a question with entities (1-4 capitals, '-', 2 or more
                               // digits: "P-107") gets the newest N archived rows that have one of them, oldest first, each
                               // with score -1 and before any ranking (out must hold max(top_k, segments, N)); a question
                               // without one, or whose entities no archived row has, as without it
    uint32_t live_fact;        // 1 = with skip_live, the fact asked about still in the context (the identifier query's best
                               // row is a live turn, not the last exchange) is the one row out, as without skip_live
                               // (qml_serve --rig-live-fact, on by default there); 0 = nothing out
    const char * const * places; // qml_rig_block: where each hit is ("[chat ID turn N] "), n texts in the order of hits as
                               // given, shown in front of its row (the conversation search tool); NULL (default) = none:
                               // records that go into a chat carry no mark
    uint32_t ranked;           // qml_rig_block: 1 = the rows best first (the conversation search tool: a model reads the first
                               // rows and searches again when they do not fit); 0 (default) = oldest first
} qml_rig_params_t;

//------------------------------------------------------------
//Type : qml_rig_hit_t — one selected row
//------------------------------------------------------------
typedef struct
{
    int64_t  mem_id;
    uint64_t owner_hash;
    int64_t  created_us;
    float    score;            // fused rank score; -1 = a row of the question's segment (segments)
    uint32_t reserved;
    int64_t  turn_no;          // int64
} qml_rig_hit_t;

QML_PACK_END

//------------------------------------------------------------
//Type : qml_rig_cache_t — rows of each scope kept in memory (vectors and 1024-bit sign codes);
//       only rows newer than the cached ones are read from the store, LRU over a byte budget
//------------------------------------------------------------
typedef struct qml_rig_cache qml_rig_cache_t;

//------------------------------------------------------------
//Func : qml_rig_cache_create
//  in: max_bytes — memory budget (0 -> 1 GiB; about 4.3 KB per 1024-dim row)
// out: cache (NULL on allocation failure)
//------------------------------------------------------------
QML_API qml_rig_cache_t * qml_rig_cache_create(uint64_t max_bytes);

//------------------------------------------------------------
//Func : qml_rig_cache_destroy
//  in: c — cache (NULL is a no-op)
// out: none
//------------------------------------------------------------
QML_API void qml_rig_cache_destroy(qml_rig_cache_t * c);

//------------------------------------------------------------
//Func : qml_rig_params_default
//  in: p (out) — parameters
// out: none
//------------------------------------------------------------
QML_API void qml_rig_params_default(qml_rig_params_t * p);

//------------------------------------------------------------
//Func : qml_rig_lex
//lexical form of a text: Korean words as character bigrams, other words whole (lower case)
//  in: text — UTF-8; as_query — 1 = drop question words and join the terms as an FTS5 OR query
// out: malloc'd string ("" when nothing is left), NULL on allocation failure
//------------------------------------------------------------
QML_API char * qml_rig_lex(const char * text, int as_query);

//------------------------------------------------------------
//Func : qml_text_idents
//identifiers of a text as RIG's identifier filter takes them: whole words with a digit, without the trailing Hangul
//(particle), lower case ("제7조의" -> "제7", "EPH9DU입니다" -> "eph9du"); each once
//  in: text — UTF-8
// out: malloc'd identifiers, one per line ("" when none), NULL on allocation failure
//------------------------------------------------------------
char * qml_text_idents(const char * text);

//------------------------------------------------------------
//Type : qml_words_t — RIG's word index (FTS5 'porter unicode61' tokens, bm25 k1 1.2 b 0.75) for rows kept outside
//RIG's scopes: reference data searches its collections with it (qml_knowledge)
//------------------------------------------------------------
typedef struct qml_words qml_words_t;

//------------------------------------------------------------
//Func : qml_words_create
// out: empty index, NULL on allocation failure
//------------------------------------------------------------
qml_words_t * qml_words_create(void);

//------------------------------------------------------------
//Func : qml_words_destroy
//  in: w (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_words_destroy(qml_words_t * w);

//------------------------------------------------------------
//Func : qml_words_add
//  in: w; lex — the next row's lexical form (qml_rig_lex with as_query 0)
// out: the row's number (0, 1, ... in the order added)
//------------------------------------------------------------
uint32_t qml_words_add(qml_words_t * w, const char * lex);

//------------------------------------------------------------
//Func : qml_words_find
//rows matching a word query, by bm25 with the index's own statistics
//  in: w; fq — query (qml_rig_lex with as_query 1: quoted terms joined by OR / AND); k
//  in: rows, scores (out, room for k) — best first, ties to the lower row; n (out)
// out: 0, -1 when the query is not one the index reads
//------------------------------------------------------------
int qml_words_find(const qml_words_t * w, const char * fq, uint32_t k, uint32_t * rows, double * scores, uint32_t * n);

//------------------------------------------------------------
//Func : qml_rig_select
//picks the rows to inject for a new turn
//  in: s — store; e — embedder (NULL = BM25 only)
//  in: cache — rows kept in memory (NULL = the store is scanned on every call); above 2,048
//      candidate rows the sign codes pick 256 by Hamming distance before the cosine
//  in: id — the requesting session
//  in: question — the new user text
//  in: live_min_turn — turns of this session from this number on are in its live context
//      (left out); INT64_MAX = none of this session's turns is live
//  in: skip, n_skip — mem_ids injected before into this session
//  in: p — parameters; out (out) — up to p->top_k hits; out_n (out)
// out: QML_OK (out_n may be 0), store / embedder errors
//------------------------------------------------------------
QML_API qml_status_t qml_rig_select(qml_store_t * s, qml_embedder_t * e, qml_rig_cache_t * cache, const qml_identity_t * id,
                            const char * question, int64_t live_min_turn, const int64_t * skip, size_t n_skip,
                            const qml_rig_params_t * p, qml_rig_hit_t * out, int * out_n);

//------------------------------------------------------------
//Func : qml_rig_block_header
//the first line of every records block (qml_rig_block); a forget request finds the blocks injected into a session by it
// out: NUL-terminated text ending with a newline
//------------------------------------------------------------
QML_API const char * qml_rig_block_header();

//------------------------------------------------------------
//Func : qml_rig_block_header_en
// out: the first line of an English records block (qml_rig_params_t.english)
//------------------------------------------------------------
QML_API const char * qml_rig_block_header_en();

//------------------------------------------------------------
//Func : qml_rig_block_header_in_context
//  in: english
// out: the first line of a records block whose rows are all in the asking session's context
//------------------------------------------------------------
QML_API const char * qml_rig_block_header_in_context(int english);

//------------------------------------------------------------
//Func : qml_rig_english
//  in: text — the question (NULL = "")
// out: 1 when it has no Hangul (the records block is written in English), else 0
//------------------------------------------------------------
QML_API int qml_rig_english(const char * text);

//------------------------------------------------------------
//Func : qml_rig_block
//the text injected in front of the new turn: a short instruction, then the rows newest first,
//each with its date, the newest marked [최신] ([latest] in English); rows beyond p->max_chars are left out (lowest rank first)
//  in: s — store; hits — from qml_rig_select (rank order), reduced in place to the rows in the block
//  in: n — in: hits from qml_rig_select, out: rows in the block; p — parameters
//  in: out (out) — malloc'd text ("" when no row is left)
// out: QML_OK, QML_ERR_NO_MEMORY
//------------------------------------------------------------
QML_API qml_status_t qml_rig_block(qml_store_t * s, qml_rig_hit_t * hits, int * n, const qml_rig_params_t * p, char ** out);

//------------------------------------------------------------
//Func : qml_rig_segment_put
//segment starts of an indexed turn (--rig-segments): each counter word the user text
//names ("shift 4") with its first value; the store keeps a start only when the word had another value (or none) before
//  in: s — store; id — session; epoch — lock epoch; turn_no, created_us — the turn's RIG row; user_text
// out: QML_OK, QML_ERR_BUSY (fenced), QML_ERR_UNSUPPORTED, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_rig_segment_put(qml_store_t * s, const qml_identity_t * id, int64_t epoch, int64_t turn_no, int64_t created_us,
                                 const char * user_text);

QML_EXTERN_C_END

#endif // QML_RETRIEVAL_H
