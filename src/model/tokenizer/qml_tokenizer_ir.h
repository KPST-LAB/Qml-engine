// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/tokenizer/qml_tokenizer_ir.h — tokenizer object (internal, C++):
// the canonical IR that a QMLT file serializes (qml_qmlt.h) and the runtime
// tables derived from it. Shared by qml_tokenizer.cpp (GGUF input, encode /
// decode) and qml_qmlt.cpp (QMLT save / load).

#ifndef QML_TOKENIZER_IR_H
#define QML_TOKENIZER_IR_H

#include "model/tokenizer/qml_tokenizer.h"
#include "model/tokenizer/qml_pretok.h"
#include "model/tokenizer/qml_jinja.h"
#include "model/tokenizer/qml_call_syntax.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

//------------------------------------------------------------
//Type : qml_tok_bytes_map_t — open-addressing map raw bytes -> token id
//------------------------------------------------------------
struct qml_tok_bytes_map_t
{
    struct ent_t
    {
        uint64_t h;
        uint32_t off, len;     // into qml_tokenizer::raw
        int32_t  id;
    };
    std::vector<uint32_t> slot;   // 0 = empty, else ents index + 1
    std::vector<ent_t>    ents;
    uint64_t              mask = 0;
};

//------------------------------------------------------------
//Type : qml_tok_pair_map_t — open-addressing map (left id, right id) -> (rank, merged id)
//------------------------------------------------------------
struct qml_tok_pair_map_t
{
    std::vector<uint64_t> key;    // ~0 = empty
    std::vector<uint64_t> val;    // rank << 32 | merged id
    uint64_t              mask = 0;
    int                   shift = 64;
};

//------------------------------------------------------------
//Type : qml_tokenizer — canonical IR and the runtime tables derived from it
//------------------------------------------------------------
struct qml_tokenizer
{
    // IR (serialized by QMLT; the fingerprint covers all but bos / eos / add_bos)
    std::vector<std::string>                 text;      // token text as stored (byte-level form)
    std::vector<uint8_t>                     attr;      // qml_tok_attr_t
    std::vector<std::pair<int32_t, int32_t>> merge;     // merges in rank order (left id, right id)
    std::vector<std::string>                 stages;    // "R" + regex | "D1" | "D"
    std::string                              pre, family;
    std::string                              unicode;   // Unicode table tag the IR was built with
    uint8_t                                  nfc = 0;
    uint8_t                                  ignore_merges = 0;
    int32_t                                  eos_id = -1;
    // SentencePiece BPE (GGUF tokenizer.ggml.model "llama": Gemma, Llama 2): merges by score,
    // "▁" for spaces, <0xXX> byte tokens for what the vocabulary lacks; no pre-tokenizer.
    // 2 = SentencePiece-style BPE by merge rank (GGUF "gemma4"): the same "▁" and byte tokens, the
    // text split only at runs of newlines, the merges list ranks the pairs
    uint8_t                                  spm = 0;
    uint8_t                                  add_space_prefix = 0;
    std::vector<float>                       score;
    // runtime
    qml_pretok_spec_t                        spec;      // views into stages / pre / family
    std::string                              raw;       // raw bytes of every token, concatenated
    std::vector<uint32_t>                    raw_off;   // n_vocab + 1 offsets
    qml_tok_bytes_map_t                      raw_map;   // NORMAL tokens only
    qml_tok_pair_map_t                       merges;
    int32_t                                  byte_tok[256];   // -1: byte never occurs in valid UTF-8 and has no token
    int32_t                                  unk_id = -1;     // "<unk>" when the vocabulary has it: stands for a byte
                                                              // without a token (SentencePiece without <0xXX> tokens)
    uint8_t                                  all_bytes = 0;   // 1 = every byte has a token (invalid UTF-8 kept losslessly)
    std::unordered_map<std::string, int32_t> by_text;   // qml_token_find, template rendering
    std::vector<std::vector<int32_t>>        special_by_byte;  // first byte -> special ids, longest first
    uint64_t                                 special_first[4]; // bitmap of first bytes
    // user-defined tokens of white space only (Gemma "  ", "\n\n"): matched in untrusted text too,
    // as llama.cpp does for every user-defined token (one of these cannot act as a marker)
    std::vector<std::vector<int32_t>>        ws_by_byte;
    qml_pretok_t *                           pretok = nullptr;
    qml_tokenizer_info_t                     info;
    // the model's chat template ("" = none): a built-in family fits only when its marks occur in it (spec_of)
    std::string                              tmpl;
    // 1 when a built-in family's marks fit but its turns differ from the template's (Raon-1 under ChatML: an empty think
    // block before every answer): the turns come from the template (spec_of gives the derived format)
    uint8_t                                  tmpl_turns = 0;
    // turn pieces of the model's own chat template when no built-in family fits (qml_jinja.h)
    std::unique_ptr<qml_jinja_pieces_t>      jinja;
    // template variable enable_thinking (llama.cpp / vLLM chat_template_kwargs), when the template reads it: the
    // pieces rendered with false / true (own templates), the text after the family's generation prompt that the
    // template writes then (built-in families: Qwen3.5 "<think>\n", an empty think block), and whether the answer
    // then starts inside a think block. A request picks one (qml_tokenizer_think_scope)
    uint8_t                                  think_vars = 0;
    std::unique_ptr<qml_jinja_pieces_t>      jinja_think[2];
    std::string                              think_prefill[2];
    uint8_t                                  think_open[2] = { 0, 0 };
    // template variable reasoning_effort, when the model's own template reads it (Qwen4: a line of the system turn):
    // the pieces rendered with low / medium / high ([1..3]; none for a level the template refuses). They stand for an
    // answer with thinking (qml_tokenizer_effort_scope)
    std::unique_ptr<qml_jinja_pieces_t>      jinja_effort[4];
    // a built-in family whose tool rendering differs from the model's template (Qwen3.5's <function=...> under
    // ChatML): tools, calls and results through the template (pieces of the family's own turn texts; per
    // enable_thinking setting [0] / [1], [2] = the template default)
    uint8_t                                  tmpl_tools = 0;
    std::unique_ptr<qml_jinja_pieces_t>      tmpl_r[3];
    // the tool call syntax found from the template's renders (model/tokenizer/qml_call_syntax.h; mode NONE when the
    // template writes no calls or no syntax reads them back)
    qml_call_syntax_t                        call_syntax;

    ~qml_tokenizer()
    {
        qml_pretok_destroy(pretok);
    }
};

//------------------------------------------------------------
//Func : qml_tokenizer_build
//derives the runtime tables and the fingerprint from the IR fields
//  in: t — tokenizer with the IR filled and info.bos_id / info.add_bos set
// out: QML_OK, QML_ERR_FORMAT (a byte of valid UTF-8 has no token),
//      QML_ERR_UNSUPPORTED (pre-tokenizer stage outside the regex subset)
//------------------------------------------------------------
qml_status_t qml_tokenizer_build(qml_tokenizer * t);

//------------------------------------------------------------
//Func : qml_tokenizer_load_qmlt_mem
//parses and validates a QMLT image
//  in: data, n — file bytes
//  in: out (out) — tokenizer
// out: QML_OK, QML_ERR_FORMAT, QML_ERR_INTEGRITY (CRC or fingerprint),
//      QML_ERR_UNSUPPORTED (newer ir_version, model, dialect),
//      QML_ERR_MISMATCH (built with other Unicode tables than this runtime)
//------------------------------------------------------------
qml_status_t qml_tokenizer_load_qmlt_mem(const uint8_t * data, size_t n, qml_tokenizer ** out);

#endif // QML_TOKENIZER_IR_H
