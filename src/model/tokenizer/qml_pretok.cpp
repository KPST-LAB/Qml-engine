// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/tokenizer/qml_pretok.cpp — pre-tokenizer stages: regex VM
// (Oniguruma subset, leftmost-first backtracking like HF tokenizers) and
// hand-written matchers for the Llama 3 / Qwen 2 patterns.

#include "model/tokenizer/qml_pretok.h"
#include "common/qml_common.h"

#include <cstring>
#include <string>

namespace
{
#include "model/tokenizer/qml_pretok_specs.inc"

// verbatim tokenizer.json patterns that have hand-written matchers
const char * const FAST_LLAMA3 =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const char * const FAST_QWEN2 =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

//------------------------------------------------------------
//Func : fold
//simple case fold of the letters the tokenizer patterns use under (?i:)
//(Oniguruma folds U+017F LONG S to s and U+212A KELVIN SIGN to k)
//  in: cp — code point
// out: folded code point
//------------------------------------------------------------
inline uint32_t fold(uint32_t cp)
{
    if (cp >= 'A' && cp <= 'Z')
        return cp + 32;
    if (cp == 0x17F)
        return 's';
    if (cp == 0x212A)
        return 'k';
    return cp;
}

//------------------------------------------------------------
//Type : cls_item_t — one member of a [...] class or a single escape class
//------------------------------------------------------------
struct cls_item_t
{
    enum { RANGE, GC, NGC, SPACE, NSPACE } kind;
    uint32_t a, b;      // RANGE
    uint32_t mask;      // GC / NGC: (1u << gc) bits
};

//------------------------------------------------------------
//Type : cls_t — compiled character class
//------------------------------------------------------------
struct cls_t
{
    std::vector<cls_item_t> items;
    uint64_t                ascii[2];   // precomputed result for code points < 128
    bool                    neg;
};

//------------------------------------------------------------
//Func : cls_eval
//class membership without the ASCII shortcut
//  in: k — class
//  in: cp, uc — code point and its table value
// out: true if cp is in the class
//------------------------------------------------------------
bool cls_eval(const cls_t & k, uint32_t cp, uint8_t uc)
{
    uint32_t gm = 1u << (uc & QML_UC_GC_MASK);
    bool in = false;
    for (const cls_item_t & it : k.items)
    {
        switch (it.kind)
        {
        case cls_item_t::RANGE:  in = cp >= it.a && cp <= it.b; break;
        case cls_item_t::GC:     in = (gm & it.mask) != 0; break;
        case cls_item_t::NGC:    in = (gm & it.mask) == 0; break;
        case cls_item_t::SPACE:  in = (uc & QML_UC_SPACE) != 0; break;
        case cls_item_t::NSPACE: in = (uc & QML_UC_SPACE) == 0; break;
        default: break;
        }
        if (in)
            break;
    }
    return in != k.neg;
}

//------------------------------------------------------------
//Func : cls_match
//  in: k — class
//  in: c — code point
// out: true if c is in the class
//------------------------------------------------------------
inline bool cls_match(const cls_t & k, const qml_cp_t & c)
{
    if (c.cp < 128)
        return (k.ascii[c.cp >> 6] >> (c.cp & 63)) & 1;
    return cls_eval(k, c.cp, c.uc);
}

//------------------------------------------------------------
//Type : op_t — VM instruction
//------------------------------------------------------------
enum op_kind_t : uint8_t
{
    OP_CHAR, OP_CLASS, OP_ANY, OP_BOL, OP_EOL, OP_WB, OP_NWB, OP_SPLIT, OP_JMP, OP_LOOK, OP_MATCH,
    OP_RUN,             // greedy repeat of one class: consumes the longest run, one give-back frame
};

struct op_t
{
    op_kind_t op;
    uint8_t   flag;     // OP_CHAR: case-insensitive; OP_LOOK: negative
    uint32_t  a;        // OP_CHAR: code point; OP_CLASS / OP_RUN: class index
    int32_t   x, y;     // OP_SPLIT: preferred / other; OP_JMP: x; OP_LOOK: sub-program / continuation;
                        // OP_RUN: min / max (-1 = unbounded)
};

//------------------------------------------------------------
//Type : node_t — parsed regex
//------------------------------------------------------------
struct node_t
{
    enum { CHAR, CLASS, ANY, BOL, EOL, WB, NWB, SEQ, ALT, REP, LOOK } t;
    uint32_t            c = 0;
    bool                icase = false;
    int                 cls = -1;
    int                 min = 0, max = 0;     // REP: max -1 = unbounded
    bool                greedy = true;
    bool                neg = false;          // LOOK
    std::vector<node_t> kids;
};

//------------------------------------------------------------
//Type : prog_t — compiled regex
//------------------------------------------------------------
struct prog_t
{
    std::vector<op_t>  ops;
    std::vector<cls_t> classes;
};

//------------------------------------------------------------
//Type : parser_t — recursive-descent parser over the pattern's code points
//------------------------------------------------------------
struct parser_t
{
    std::vector<uint32_t> s;
    size_t                i = 0;
    prog_t *              prog = nullptr;
    std::string           err;

    //------------------------------------------------------------
    //Func : parser_t::peek
    //  in: k — look-ahead distance
    // out: code point at i + k, or 0 at the end
    //------------------------------------------------------------
    uint32_t peek(size_t k = 0) const
    {
        return i + k < s.size() ? s[i + k] : 0;
    }

    //------------------------------------------------------------
    //Func : parser_t::fail
    //  in: msg — reason
    // out: false (records the first reason)
    //------------------------------------------------------------
    bool fail(const char * msg)
    {
        if (err.empty())
            err = std::string(msg) + " at " + std::to_string(i);
        return false;
    }

    //------------------------------------------------------------
    //Func : parser_t::category
    //parses the name of \p{..}
    //  in: mask (out) — (1u << gc) bits
    // out: false for an unknown name (scripts such as \p{Han} are not supported)
    //------------------------------------------------------------
    bool category(uint32_t & mask)
    {
        if (peek() != '{')
            return fail("\\p without {");
        i++;
        std::string n;
        while (i < s.size() && s[i] != '}')
            n += QML_CAST(char, s[i++]);
        if (peek() != '}')
            return fail("unterminated \\p{");
        i++;
        static const struct { const char * n; uint32_t m; } names[] = {
            { "L", QML_GCM_L }, { "Lu", QML_GCM(QML_GC_LU) }, { "Ll", QML_GCM(QML_GC_LL) }, { "Lt", QML_GCM(QML_GC_LT) },
            { "Lm", QML_GCM(QML_GC_LM) }, { "Lo", QML_GCM(QML_GC_LO) }, { "M", QML_GCM_M }, { "Mn", QML_GCM(QML_GC_MN) },
            { "Mc", QML_GCM(QML_GC_MC) }, { "Me", QML_GCM(QML_GC_ME) }, { "N", QML_GCM_N }, { "Nd", QML_GCM(QML_GC_ND) },
            { "Nl", QML_GCM(QML_GC_NL) }, { "No", QML_GCM(QML_GC_NO) }, { "P", QML_GCM_P }, { "Pc", QML_GCM(QML_GC_PC) },
            { "Pd", QML_GCM(QML_GC_PD) }, { "Ps", QML_GCM(QML_GC_PS) }, { "Pe", QML_GCM(QML_GC_PE) },
            { "Pi", QML_GCM(QML_GC_PI) }, { "Pf", QML_GCM(QML_GC_PF) }, { "Po", QML_GCM(QML_GC_PO) }, { "S", QML_GCM_S },
            { "Sm", QML_GCM(QML_GC_SM) }, { "Sc", QML_GCM(QML_GC_SC) }, { "Sk", QML_GCM(QML_GC_SK) },
            { "So", QML_GCM(QML_GC_SO) }, { "Z", QML_GCM_Z }, { "Zs", QML_GCM(QML_GC_ZS) }, { "Zl", QML_GCM(QML_GC_ZL) },
            { "Zp", QML_GCM(QML_GC_ZP) }, { "C", QML_GCM_C }, { "Cc", QML_GCM(QML_GC_CC) }, { "Cf", QML_GCM(QML_GC_CF) },
            { "Co", QML_GCM(QML_GC_CO) }, { "Cn", QML_GCM(QML_GC_CN) },
        };
        for (auto & e : names)
            if (n == e.n)
            {
                mask = e.m;
                return true;
            }
        return fail(("unsupported property \\p{" + n + "}").c_str());
    }

    //------------------------------------------------------------
    //Func : parser_t::escape
    //parses the character after '\' into a code point or a class item
    //  in: is_char (out) — true when the escape is a single code point
    //  in: cp (out) — that code point
    //  in: item (out) — class item otherwise
    // out: false on an unsupported escape
    //------------------------------------------------------------
    bool escape(bool & is_char, uint32_t & cp, cls_item_t & item)
    {
        uint32_t e = peek();
        i++;
        is_char = true;
        switch (e)
        {
        case 'r': cp = '\r'; return true;
        case 'n': cp = '\n'; return true;
        case 't': cp = '\t'; return true;
        case 'f': cp = '\f'; return true;
        case 'v': cp = '\v'; return true;
        case 'p':
        case 'P':
        {
            uint32_t m = 0;
            if (!category(m))
                return false;
            is_char = false;
            item = { e == 'p' ? cls_item_t::GC : cls_item_t::NGC, 0, 0, m };
            return true;
        }
        case 's': is_char = false; item = { cls_item_t::SPACE, 0, 0, 0 }; return true;
        case 'S': is_char = false; item = { cls_item_t::NSPACE, 0, 0, 0 }; return true;
        case 'd': is_char = false; item = { cls_item_t::GC, 0, 0, QML_GCM(QML_GC_ND) }; return true;
        case 'D': is_char = false; item = { cls_item_t::NGC, 0, 0, QML_GCM(QML_GC_ND) }; return true;
        case 'w': is_char = false; item = { cls_item_t::GC, 0, 0, QML_GCM_L | QML_GCM_M | QML_GCM(QML_GC_ND) | QML_GCM(QML_GC_PC) }; return true;
        case 'W': is_char = false; item = { cls_item_t::NGC, 0, 0, QML_GCM_L | QML_GCM_M | QML_GCM(QML_GC_ND) | QML_GCM(QML_GC_PC) }; return true;
        default:
            if ((e >= 'a' && e <= 'z') || (e >= 'A' && e <= 'Z') || (e >= '0' && e <= '9'))
                return fail("unsupported escape");
            cp = e;                                  // escaped punctuation is literal
            return true;
        }
    }

    //------------------------------------------------------------
    //Func : parser_t::add_class
    //finishes a class: precomputes the ASCII bitmap and stores it
    //  in: k — class
    // out: class index
    //------------------------------------------------------------
    int add_class(cls_t k)
    {
        k.ascii[0] = k.ascii[1] = 0;
        for (uint32_t c = 0; c < 128; c++)
            if (cls_eval(k, c, qml_uc_props(c)))
                k.ascii[c >> 6] |= 1ull << (c & 63);
        prog->classes.push_back(std::move(k));
        return QML_CAST(int, prog->classes.size()) - 1;
    }

    //------------------------------------------------------------
    //Func : parser_t::bracket
    //parses [...] (the '[' is consumed)
    //  in: n (out) — CLASS node
    // out: false on a syntax error or nested set
    //------------------------------------------------------------
    bool bracket(node_t & n)
    {
        cls_t k;
        k.neg = false;
        if (peek() == '^')
        {
            k.neg = true;
            i++;
        }
        bool first = true;
        while (i < s.size() && (s[i] != ']' || first))
        {
            first = false;
            uint32_t lo;
            if (s[i] == '[')
                return fail("nested class");
            if (s[i] == '\\')
            {
                i++;
                bool is_char;
                cls_item_t it;
                if (!escape(is_char, lo, it))
                    return false;
                if (!is_char)
                {
                    k.items.push_back(it);
                    continue;
                }
            }
            else
                lo = s[i++];
            uint32_t hi = lo;
            if (peek() == '-' && peek(1) != ']' && peek(1) != 0)
            {
                i++;
                if (s[i] == '\\')
                {
                    i++;
                    bool is_char;
                    cls_item_t it;
                    if (!escape(is_char, hi, it) || !is_char)
                        return fail("bad range end");
                }
                else
                    hi = s[i++];
            }
            k.items.push_back({ cls_item_t::RANGE, lo, hi, 0 });
        }
        if (peek() != ']')
            return fail("unterminated class");
        i++;
        n.t = node_t::CLASS;
        n.cls = add_class(std::move(k));
        return true;
    }

    //------------------------------------------------------------
    //Func : parser_t::atom
    //  in: icase — inside (?i:...)
    //  in: n (out) — atom
    // out: false on a syntax error
    //------------------------------------------------------------
    bool atom(bool icase, node_t & n)
    {
        uint32_t c = s[i++];
        switch (c)
        {
        case '(':
        {
            bool sub_icase = icase;
            if (peek() == '?')
            {
                uint32_t k = peek(1);
                if (k == ':')
                    i += 2;
                else if (k == 'i' && peek(2) == ':')
                {
                    i += 3;
                    sub_icase = true;
                }
                else if (k == '=' || k == '!')
                {
                    i += 2;
                    n.t = node_t::LOOK;
                    n.neg = k == '!';
                    n.kids.emplace_back();
                    if (!alt(icase, n.kids[0]))
                        return false;
                    if (peek() != ')')
                        return fail("unterminated lookahead");
                    i++;
                    return true;
                }
                else
                    return fail("unsupported group");
            }
            if (!alt(sub_icase, n))
                return false;
            if (peek() != ')')
                return fail("unterminated group");
            i++;
            return true;
        }
        case '[':
            return bracket(n);
        case '.':
            n.t = node_t::ANY;
            return true;
        case '^':
            n.t = node_t::BOL;
            return true;
        case '$':
            n.t = node_t::EOL;
            return true;
        case '\\':
        {
            if (peek() == 'b' || peek() == 'B')
            {
                n.t = peek() == 'b' ? node_t::WB : node_t::NWB;
                i++;
                return true;
            }
            bool is_char;
            uint32_t cp = 0;
            cls_item_t it;
            if (!escape(is_char, cp, it))
                return false;
            if (is_char)
            {
                n.t = node_t::CHAR;
                n.c = cp;
                n.icase = icase;
                return true;
            }
            cls_t k;
            k.neg = false;
            k.items.push_back(it);
            n.t = node_t::CLASS;
            n.cls = add_class(std::move(k));
            return true;
        }
        default:
            n.t = node_t::CHAR;
            n.c = c;
            n.icase = icase;
            return true;
        }
    }

    //------------------------------------------------------------
    //Func : parser_t::number
    //  in: v (out) — decimal value
    // out: false when no digit follows
    //------------------------------------------------------------
    bool number(int & v)
    {
        if (!(peek() >= '0' && peek() <= '9'))
            return false;
        v = 0;
        while (peek() >= '0' && peek() <= '9')
            v = v * 10 + QML_CAST(int, s[i++] - '0');
        return true;
    }

    //------------------------------------------------------------
    //Func : parser_t::seq
    //sequence of quantified atoms up to '|' or ')'
    //  in: icase — inside (?i:...)
    //  in: n (out) — SEQ node
    // out: false on a syntax error
    //------------------------------------------------------------
    bool seq(bool icase, node_t & n)
    {
        n.t = node_t::SEQ;
        while (i < s.size() && s[i] != '|' && s[i] != ')')
        {
            node_t a;
            if (!atom(icase, a))
                return false;
            int mn = -2, mx = 0;
            uint32_t q = peek();
            if (q == '?') { mn = 0; mx = 1; i++; }
            else if (q == '*') { mn = 0; mx = -1; i++; }
            else if (q == '+') { mn = 1; mx = -1; i++; }
            else if (q == '{')
            {
                size_t save = i++;
                int a1 = 0, a2 = 0;
                if (number(a1))
                {
                    if (peek() == '}') { mn = mx = a1; i++; }
                    else if (peek() == ',')
                    {
                        i++;
                        if (peek() == '}') { mn = a1; mx = -1; i++; }
                        else if (number(a2) && peek() == '}') { mn = a1; mx = a2; i++; }
                    }
                }
                if (mn == -2)
                    i = save;                        // literal '{' (next atom)
            }
            if (mn != -2)
            {
                bool greedy = true;
                if (peek() == '?') { greedy = false; i++; }
                else if (peek() == '+')
                    return fail("possessive quantifier not supported");
                node_t r;
                r.t = node_t::REP;
                r.min = mn;
                r.max = mx;
                r.greedy = greedy;
                r.kids.push_back(std::move(a));
                n.kids.push_back(std::move(r));
            }
            else
                n.kids.push_back(std::move(a));
        }
        return true;
    }

    //------------------------------------------------------------
    //Func : parser_t::alt
    //alternation of sequences
    //  in: icase — inside (?i:...)
    //  in: n (out) — ALT node (or the single SEQ)
    // out: false on a syntax error
    //------------------------------------------------------------
    bool alt(bool icase, node_t & n)
    {
        node_t first;
        if (!seq(icase, first))
            return false;
        if (peek() != '|')
        {
            n = std::move(first);
            return true;
        }
        n.t = node_t::ALT;
        n.kids.push_back(std::move(first));
        while (peek() == '|')
        {
            i++;
            node_t b;
            if (!seq(icase, b))
                return false;
            n.kids.push_back(std::move(b));
        }
        return true;
    }
};

//------------------------------------------------------------
//Func : emit
//compiles a node into backtracking VM instructions
//  in: p — program
//  in: n — node
// out: none
//------------------------------------------------------------
void emit(prog_t & p, const node_t & n)
{
    auto at = [&]() { return QML_CAST(int32_t, p.ops.size()); };
    auto put = [&](op_kind_t k, uint32_t a = 0, int32_t x = 0, int32_t y = 0, uint8_t flag = 0) {
        p.ops.push_back({ k, flag, a, x, y });
        return QML_CAST(int32_t, p.ops.size()) - 1;
    };
    switch (n.t)
    {
    case node_t::CHAR:  put(OP_CHAR, n.icase ? fold(n.c) : n.c, 0, 0, n.icase ? 1 : 0); break;
    case node_t::CLASS: put(OP_CLASS, QML_CAST(uint32_t, n.cls)); break;
    case node_t::ANY:   put(OP_ANY); break;
    case node_t::BOL:   put(OP_BOL); break;
    case node_t::EOL:   put(OP_EOL); break;
    case node_t::WB:    put(OP_WB); break;
    case node_t::NWB:   put(OP_NWB); break;
    case node_t::SEQ:
        for (const node_t & k : n.kids)
            emit(p, k);
        break;
    case node_t::ALT:
    {
        std::vector<int32_t> jumps;
        for (size_t k = 0; k < n.kids.size(); k++)
        {
            int32_t sp = -1;
            if (k + 1 < n.kids.size())
                sp = put(OP_SPLIT);
            if (sp >= 0)
                p.ops[QML_CAST(size_t, sp)].x = at();
            emit(p, n.kids[k]);
            if (k + 1 < n.kids.size())
            {
                jumps.push_back(put(OP_JMP));
                p.ops[QML_CAST(size_t, sp)].y = at();
            }
        }
        for (int32_t j : jumps)
            p.ops[QML_CAST(size_t, j)].x = at();
        break;
    }
    case node_t::REP:
    {
        const node_t & body = n.kids[0];
        if (n.greedy && body.t == node_t::CLASS)
        {
            put(OP_RUN, QML_CAST(uint32_t, body.cls), n.min, n.max);
            break;
        }
        for (int k = 0; k < n.min; k++)
            emit(p, body);
        if (n.max < 0)
        {
            int32_t loop = put(OP_SPLIT);
            emit(p, body);
            put(OP_JMP, 0, loop);
            int32_t end = at();
            p.ops[QML_CAST(size_t, loop)].x = n.greedy ? loop + 1 : end;
            p.ops[QML_CAST(size_t, loop)].y = n.greedy ? end : loop + 1;
        }
        else
        {
            std::vector<int32_t> splits;
            for (int k = n.min; k < n.max; k++)
            {
                splits.push_back(put(OP_SPLIT));
                emit(p, body);
            }
            int32_t end = at();
            for (int32_t sp : splits)
            {
                p.ops[QML_CAST(size_t, sp)].x = n.greedy ? sp + 1 : end;
                p.ops[QML_CAST(size_t, sp)].y = n.greedy ? end : sp + 1;
            }
        }
        break;
    }
    case node_t::LOOK:
    {
        int32_t lk = put(OP_LOOK, 0, 0, 0, n.neg ? 1 : 0);
        p.ops[QML_CAST(size_t, lk)].x = at();
        emit(p, n.kids[0]);
        put(OP_MATCH);
        p.ops[QML_CAST(size_t, lk)].y = at();
        break;
    }
    default: break;
    }
}

//------------------------------------------------------------
//Type : vm_frame_t — backtrack point
//------------------------------------------------------------
struct vm_frame_t
{
    int32_t  pc;
    uint32_t pos;
    uint32_t lo;      // OP_RUN give-back frame: pos may shrink down to lo; UINT32_MAX = plain frame
};

thread_local std::vector<vm_frame_t> t_stack;

//------------------------------------------------------------
//Func : is_word
//  in: c — code points
//  in: k, b, e — index and piece bounds
// out: true when c[k] is inside the piece and a word character
//------------------------------------------------------------
inline bool is_word(const qml_cp_t * c, uint32_t k, uint32_t b, uint32_t e)
{
    if (k < b || k >= e)
        return false;
    return ((1u << c[k].gc) & (QML_GCM_L | QML_GCM_M | QML_GCM(QML_GC_ND) | QML_GCM(QML_GC_PC))) != 0;
}

//------------------------------------------------------------
//Func : vm_run
//leftmost-first backtracking match anchored at pos
//  in: p — program
//  in: pc — first instruction
//  in: c, b, e — code points and piece bounds
//  in: pos — start position
//  in: end (out) — match end
// out: true on a match
//------------------------------------------------------------
bool vm_run(const prog_t & p, int32_t pc, const qml_cp_t * c, uint32_t b, uint32_t e, uint32_t pos, uint32_t * end)
{
    std::vector<vm_frame_t> & st = t_stack;
    const size_t base = st.size();
    st.push_back({ pc, pos, UINT32_MAX });
    while (st.size() > base)
    {
        vm_frame_t f = st.back();
        st.pop_back();
        pc = f.pc;
        pos = f.pos;
        if (f.lo != UINT32_MAX)
        {
            // give back one more code point of a run (greedy backtracking)
            pos--;
            if (pos > f.lo)
                st.push_back({ pc, pos, f.lo });
        }
        for (;;)
        {
            const op_t & o = p.ops[QML_CAST(size_t, pc)];
            bool ok = true;
            switch (o.op)
            {
            case OP_CHAR:
                ok = pos < e && (o.flag ? fold(c[pos].cp) == o.a : c[pos].cp == o.a);
                pos++;
                pc++;
                break;
            case OP_CLASS:
                ok = pos < e && cls_match(p.classes[o.a], c[pos]);
                pos++;
                pc++;
                break;
            case OP_ANY:
                ok = pos < e && c[pos].cp != '\n';
                pos++;
                pc++;
                break;
            case OP_BOL:
                ok = pos == b || c[pos - 1].cp == '\n';
                pc++;
                break;
            case OP_EOL:
                ok = pos == e || c[pos].cp == '\n';
                pc++;
                break;
            case OP_WB:
            case OP_NWB:
                ok = (is_word(c, pos - 1, b, e) != is_word(c, pos, b, e)) == (o.op == OP_WB);
                pc++;
                break;
            case OP_SPLIT:
                st.push_back({ o.y, pos, UINT32_MAX });
                pc = o.x;
                break;
            case OP_RUN:
            {
                const cls_t & k = p.classes[o.a];
                uint32_t q = pos, lim = o.y < 0 ? e : std::min(e, pos + QML_CAST(uint32_t, o.y));
                while (q < lim && cls_match(k, c[q]))
                    q++;
                ok = q - pos >= QML_CAST(uint32_t, o.x);
                if (ok && q > pos + QML_CAST(uint32_t, o.x))
                    st.push_back({ pc + 1, q, pos + QML_CAST(uint32_t, o.x) });
                pos = q;
                pc++;
                break;
            }
            case OP_JMP:
                pc = o.x;
                break;
            case OP_LOOK:
            {
                uint32_t dummy;
                bool m = vm_run(p, o.x, c, b, e, pos, &dummy);
                ok = m != (o.flag != 0);
                pc = o.y;
                break;
            }
            case OP_MATCH:
                *end = pos;
                st.resize(base);
                return true;
            default: break;
            }
            if (!ok)
                break;
        }
    }
    return false;
}

//------------------------------------------------------------
//Func : split_regex
//HF Split, behavior Isolated: every match and every gap between matches is a piece
//  in: p — program
//  in: c — code points
//  in: b, e — piece
//  in: out (out) — pieces (appended)
// out: none
//------------------------------------------------------------
void split_regex(const prog_t & p, const qml_cp_t * c, uint32_t b, uint32_t e, qml_spans_t & out)
{
    uint32_t cur = b, s = b, me = 0;
    while (s < e)
    {
        if (vm_run(p, 0, c, b, e, s, &me) && me > s)
        {
            if (s > cur)
                out.emplace_back(cur, s);
            out.emplace_back(s, me);
            cur = s = me;
        }
        else
            s++;
    }
    if (cur < e)
        out.emplace_back(cur, e);
}

//------------------------------------------------------------
//Func : split_digits
//HF Digits: digit runs (or each digit) isolated from the rest
//  in: c — code points
//  in: b, e — piece
//  in: individual — 1 = every digit is its own piece
//  in: out (out) — pieces (appended)
// out: none
//------------------------------------------------------------
void split_digits(const qml_cp_t * c, uint32_t b, uint32_t e, int individual, qml_spans_t & out)
{
    uint32_t i = b;
    while (i < e)
    {
        bool d = ((1u << c[i].gc) & QML_GCM_N) != 0;
        uint32_t j = i + 1;
        if (!d || !individual)
            while (j < e && (((1u << c[j].gc) & QML_GCM_N) != 0) == d)
                j++;
        out.emplace_back(i, j);
        i = j;
    }
}

//------------------------------------------------------------
//Func : split_fast
//hand-written matcher of the Llama 3 / Qwen 2 pattern (FAST_LLAMA3 / FAST_QWEN2):
//  (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}{1,max_digits}
//  | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
//  in: c — code points
//  in: b, e — piece
//  in: max_digits — 3 (Llama 3) or 1 (Qwen 2)
//  in: out (out) — pieces (appended)
// out: none
//------------------------------------------------------------
void split_fast(const qml_cp_t * c, uint32_t b, uint32_t e, uint32_t max_digits, qml_spans_t & out)
{
    auto L = [&](uint32_t k) { return k < e && ((1u << c[k].gc) & QML_GCM_L); };
    auto N = [&](uint32_t k) { return k < e && ((1u << c[k].gc) & QML_GCM_N); };
    auto S = [&](uint32_t k) { return k < e && (c[k].uc & QML_UC_SPACE); };
    auto NL = [&](uint32_t k) { return k < e && (c[k].cp == '\r' || c[k].cp == '\n'); };
    uint32_t i = b;
    while (i < e)
    {
        uint32_t j = i;
        if (c[i].cp == '\'' && i + 1 < e)
        {
            uint32_t a = fold(c[i + 1].cp), a2 = i + 2 < e ? fold(c[i + 2].cp) : 0;
            if ((a == 'r' && a2 == 'e') || (a == 'v' && a2 == 'e') || (a == 'l' && a2 == 'l'))
                j = i + 3;
            else if (a == 's' || a == 't' || a == 'm' || a == 'd')
                j = i + 2;
        }
        if (j == i)
        {
            uint32_t k = i;
            if (!L(k) && !N(k) && !NL(k) && L(k + 1))
                k++;
            if (L(k))
            {
                while (L(k))
                    k++;
                j = k;
            }
        }
        if (j == i && N(i))
        {
            uint32_t k = i;
            while (N(k) && k - i < max_digits)
                k++;
            j = k;
        }
        if (j == i)
        {
            uint32_t k = i;
            if (c[k].cp == ' ')
                k++;
            auto other = [&](uint32_t q) { return q < e && !S(q) && !L(q) && !N(q); };
            if (other(k))
            {
                while (other(k))
                    k++;
                while (NL(k))
                    k++;
                j = k;
            }
        }
        if (j == i && S(i))
        {
            uint32_t r = i;
            while (S(r))
                r++;
            uint32_t last_nl = UINT32_MAX;
            for (uint32_t q = i; q < r; q++)
                if (NL(q))
                    last_nl = q;
            if (last_nl != UINT32_MAX)
                j = last_nl + 1;                 // \s*[\r\n]+
            else if (r == e || r - i == 1)
                j = r;                           // \s+(?!\S) at the end, or \s+
            else
                j = r - 1;                       // \s+(?!\S): the last space goes with the next word
        }
        if (j == i)
            j = i + 1;                           // the pattern covers every code point; kept for progress
        out.emplace_back(i, j);
        i = j;
    }
}

//------------------------------------------------------------
//Type : stage_t — one compiled stage
//------------------------------------------------------------
struct stage_t
{
    enum { REGEX, DIGITS, DIGITS1 } kind;
    prog_t   prog;
    uint32_t fast_digits;     // 0 = no hand-written matcher, else max_digits of split_fast
};
} // namespace

//------------------------------------------------------------
//Type : qml_pretok — compiled pre-tokenizer
//------------------------------------------------------------
struct qml_pretok
{
    const qml_pretok_spec_t * spec;
    std::vector<stage_t>      stages;
};

//------------------------------------------------------------
//Func : qml_pretok_spec_find
//  in: pre — GGUF tokenizer.ggml.pre value
// out: spec, or NULL when the family is not in the table
//------------------------------------------------------------
const qml_pretok_spec_t * qml_pretok_spec_find(const char * pre)
{
    for (const qml_pretok_spec_t & s : k_pretok_specs)
        if (!strcmp(s.pre, pre))
            return &s;
    return nullptr;
}

//------------------------------------------------------------
//Func : qml_pretok_compile
//compiles the stages of a spec
//  in: spec — family
//  in: out (out) — compiled pre-tokenizer
// out: QML_OK, QML_ERR_UNSUPPORTED (regex feature outside the subset; detail set)
//------------------------------------------------------------
qml_status_t qml_pretok_compile(const qml_pretok_spec_t * spec, qml_pretok_t ** out)
{
    *out = nullptr;
    qml_pretok * p = new qml_pretok;
    p->spec = spec;
    for (uint8_t k = 0; k < spec->n_stage; k++)
    {
        const char * st = spec->stage[k];
        stage_t s;
        s.fast_digits = 0;
        if (!strcmp(st, "D1") || !strcmp(st, "D"))
        {
            s.kind = st[1] ? stage_t::DIGITS1 : stage_t::DIGITS;
            p->stages.push_back(std::move(s));
            continue;
        }
        s.kind = stage_t::REGEX;
        const char * re = st + 1;
        if (!strcmp(re, FAST_LLAMA3))
            s.fast_digits = 3;
        else if (!strcmp(re, FAST_QWEN2))
            s.fast_digits = 1;
        parser_t ps;
        std::vector<qml_cp_t> cps;
        qml_utf8_decode(QML_PTR_CAST(const uint8_t *, re), strlen(re), cps);
        for (const qml_cp_t & c : cps)
            ps.s.push_back(c.cp);
        ps.prog = &s.prog;
        node_t root;
        if (!ps.alt(false, root) || ps.i != ps.s.size())
        {
            std::string why = ps.err.empty() ? "unbalanced ')'" : ps.err;
            delete p;
            return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_UNSUPPORTED), "pre-tokenizer %s stage %u: %s",
                                 spec->pre, QML_CAST(unsigned, k), why.c_str());
        }
        emit(s.prog, root);
        s.prog.ops.push_back({ OP_MATCH, 0, 0, 0, 0 });
        p->stages.push_back(std::move(s));
    }
    *out = p;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_pretok_destroy
//  in: p — compiled pre-tokenizer (NULL is a no-op)
// out: none
//------------------------------------------------------------
void qml_pretok_destroy(qml_pretok_t * p)
{
    delete p;
}

//------------------------------------------------------------
//Func : qml_pretok_split
//runs every stage over the text; each stage splits every piece of the
//previous one (HF Sequence semantics)
//  in: p — compiled pre-tokenizer
//  in: cps — decoded text
//  in: out (out) — pieces (cleared first)
//  in: tmp — scratch of the caller (reused between calls)
//  in: use_fast — 0 = regex VM even where a hand-written matcher exists (tests)
// out: none
//------------------------------------------------------------
void qml_pretok_split(const qml_pretok_t * p, const std::vector<qml_cp_t> & cps, qml_spans_t & out,
                      qml_spans_t & tmp, int use_fast)
{
    out.clear();
    if (cps.empty())
        return;
    out.emplace_back(0, QML_CAST(uint32_t, cps.size()));
    for (const stage_t & s : p->stages)
    {
        tmp.clear();
        for (const auto & pc : out)
        {
            if (s.kind == stage_t::DIGITS || s.kind == stage_t::DIGITS1)
                split_digits(cps.data(), pc.first, pc.second, s.kind == stage_t::DIGITS1, tmp);
            else if (s.fast_digits && use_fast)
                split_fast(cps.data(), pc.first, pc.second, s.fast_digits, tmp);
            else
                split_regex(s.prog, cps.data(), pc.first, pc.second, tmp);
        }
        out.swap(tmp);
    }
}
