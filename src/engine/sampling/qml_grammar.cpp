// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/sampling/qml_grammar.cpp — GBNF grammar matcher (qml_grammar.h)

#include "engine/sampling/qml_grammar.h"
#include "common/qml_common.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace
{
const uint32_t k_token0 = 0x110000;  // code of the first control token a grammar names: past every Unicode character
const int    k_max_depth = 512;      // rule references followed without reading a character
const size_t k_max_stacks = 4096;    // parser stacks kept (ambiguous grammars)
const size_t k_max_stack_len = 512;  // positions in one stack (nesting); deeper paths are dropped
const size_t k_max_work = 1u << 16;  // stack positions copied while expanding for one character: an ambiguous
                                     // grammar (root ::= "x" root*) grows its stacks with the text, so without a
                                     // bound one character costs (stacks x length) and the text length squared
                                     // (fuzzing: seconds per character from a client grammar)
thread_local size_t t_work = 0;      // positions copied in the current expansion
// processing time budget of the state being worked on (qml_grammar_set_budget): its deadline on the steady
// clock in ns (0 = none), checked every 64 expansions / stack rejections; past it the work stops (t_over) and the
// state reads nothing more
thread_local uint64_t t_deadline = 0;
thread_local uint32_t t_tick = 0;
thread_local bool     t_over = false;

//------------------------------------------------------------
//Func : now_ns
//  in: none
// out: steady clock in ns
//------------------------------------------------------------
uint64_t now_ns()
{
    return QML_CAST(uint64_t, std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

//------------------------------------------------------------
//Func : past_deadline
//  in: none
// out: true once the deadline of the current call passed (and from then on in that call)
//------------------------------------------------------------
bool past_deadline()
{
    if (t_over)
        return true;
    if (!t_deadline || (++t_tick & 63))
        return false;
    t_over = now_ns() > t_deadline;
    return t_over;
}

//------------------------------------------------------------
//Type : range_t — code points lo..hi
//------------------------------------------------------------
struct range_t
{
    uint32_t lo, hi;
};

//------------------------------------------------------------
//Type : el_t — one element of an alternative: a character class or a rule reference
//------------------------------------------------------------
struct el_t
{
    bool                 is_ref = false;
    bool                 neg = false;       // [^...] / "." (neg with no ranges = any character)
    std::vector<range_t> ranges;
    uint32_t             rule = 0;
};

//------------------------------------------------------------
//Type : rule_t — alternatives of a rule
//------------------------------------------------------------
struct rule_t
{
    std::string                    name;
    std::vector<std::vector<el_t>> alts;
    bool                           defined = false;
};

//------------------------------------------------------------
//Type : pos_t — next element of an alternative
//------------------------------------------------------------
struct pos_t
{
    uint32_t rule, alt, idx;
    bool operator<(const pos_t & o) const { return rule != o.rule ? rule < o.rule : alt != o.alt ? alt < o.alt : idx < o.idx; }
    bool operator==(const pos_t & o) const { return rule == o.rule && alt == o.alt && idx == o.idx; }
};

typedef std::vector<pos_t> stack_t;

//------------------------------------------------------------
//Type : partial_t — bytes of an unfinished UTF-8 character
//------------------------------------------------------------
struct partial_t
{
    uint32_t value = 0;   // bits read so far
    int      left = 0;    // continuation bytes still expected (0 = none)
    uint32_t min = 0;     // smallest code point of the sequence length (shorter forms are overlong)
};
} // namespace

//------------------------------------------------------------
//Type : qml_grammar — rules
//------------------------------------------------------------
struct qml_grammar
{
    std::vector<rule_t>      rules;
    uint32_t                 root = 0;
    std::vector<std::string> tokens;         // control tokens the rules name (<|message|>): token k is read as k_token0 + k
};

//------------------------------------------------------------
//Type : qml_grammar_state — the parser stacks and the partial character
//------------------------------------------------------------
struct qml_grammar_state
{
    const qml_grammar *  g = nullptr;
    std::vector<stack_t> stacks;
    partial_t            part;
    uint64_t             budget_ns = 0;      // processing time allowed (0 = no limit)
    mutable uint64_t     used_ns = 0;        // processing time used by accepts / advance / filter
    mutable bool         over = false;       // the budget ran out: nothing more is read
};

namespace
{
//------------------------------------------------------------
//Type : parser_t — GBNF text reader
//------------------------------------------------------------
struct parser_t
{
    const char *              p;
    qml_grammar *             g;
    std::map<std::string, uint32_t> ids;
    std::string               err;
    uint32_t                  n_anon = 0;

    //------------------------------------------------------------
    //Func : rule_id
    //  in: name — rule name
    // out: id (created on first use)
    //------------------------------------------------------------
    uint32_t rule_id(const std::string & name)
    {
        auto it = ids.find(name);
        if (it != ids.end())
            return it->second;
        const uint32_t id = QML_CAST(uint32_t, g->rules.size());
        g->rules.push_back(rule_t());
        g->rules.back().name = name;
        ids[name] = id;
        return id;
    }

    //------------------------------------------------------------
    //Func : anon
    //  in: base — name of the rule that needs a helper rule
    // out: id of a new helper rule
    //------------------------------------------------------------
    uint32_t anon(const std::string & base)
    {
        const uint32_t id = rule_id(base + "_" + std::to_string(++n_anon));
        g->rules[id].defined = true;
        return id;
    }

    //------------------------------------------------------------
    //Func : space
    //skips blanks and comments; newlines only when nl
    //  in: nl — newlines allowed
    // out: none
    //------------------------------------------------------------
    void space(bool nl)
    {
        for (;;)
        {
            if (*p == ' ' || *p == '\t' || (nl && (*p == '\n' || *p == '\r')))
                p++;
            else if (*p == '#')
                while (*p && *p != '\n')
                    p++;
            else
                return;
        }
    }

    //------------------------------------------------------------
    //Func : name
    // out: a rule name at p ("" = none)
    //------------------------------------------------------------
    std::string name()
    {
        const char * s = p;
        while ((*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z') || (*p >= '0' && *p <= '9') || *p == '-' || *p == '_')
            p++;
        return std::string(s, QML_CAST(size_t, p - s));
    }

    //------------------------------------------------------------
    //Func : hex
    //  in: n — digits
    // out: value, or -1
    //------------------------------------------------------------
    int64_t hex(int n)
    {
        int64_t v = 0;
        for (int i = 0; i < n; i++, p++)
        {
            const char c = *p;
            const int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
            if (d < 0)
                return -1;
            v = v * 16 + d;
        }
        return v;
    }

    //------------------------------------------------------------
    //Func : utf8
    // out: next code point of the text at p (escapes resolved), -1 on error
    //------------------------------------------------------------
    int64_t ch()
    {
        if (*p == '\\')
        {
            if (!p[1])
                return -1;                           // a backslash at the end: never step past the terminator
            p++;
            const char c = *p++;
            switch (c)
            {
            case 'n': return '\n';
            case 'r': return '\r';
            case 't': return '\t';
            case 'x': return hex(2);
            case 'u': return hex(4);
            case 'U': return hex(8);
            case '\\': case '"': case '[': case ']': case '-': case '^': case '/': return QML_CAST(unsigned char, c);
            default: return -1;
            }
        }
        const unsigned char c = QML_CAST(unsigned char, *p);
        if (!c)
            return -1;
        int n = c < 0x80 ? 0 : (c >> 5) == 6 ? 1 : (c >> 4) == 14 ? 2 : (c >> 3) == 30 ? 3 : -1;
        if (n < 0)
            return -1;
        uint32_t v = n == 0 ? c : n == 1 ? (c & 0x1F) : n == 2 ? (c & 0x0F) : (c & 0x07);
        p++;
        for (int i = 0; i < n; i++, p++)
        {
            if ((QML_CAST(unsigned char, *p) & 0xC0) != 0x80)
                return -1;
            v = v << 6 | (QML_CAST(unsigned char, *p) & 0x3F);
        }
        return v;
    }

    //------------------------------------------------------------
    //Func : alternates
    //  in: rule — rule being defined; out (out) — its alternatives; nested — inside ( )
    // out: true on success
    //------------------------------------------------------------
    bool alternates(uint32_t rule, std::vector<std::vector<el_t>> & out, bool nested)
    {
        out.emplace_back();
        if (!sequence(rule, out.back(), nested))
            return false;
        while (*p == '|')
        {
            p++;
            space(true);
            out.emplace_back();
            if (!sequence(rule, out.back(), nested))
                return false;
        }
        return true;
    }

    //------------------------------------------------------------
    //Func : sequence
    //  in: rule — rule being defined; seq (out) — elements; nested — newlines allowed
    // out: true on success
    //------------------------------------------------------------
    bool sequence(uint32_t rule, std::vector<el_t> & seq, bool nested)
    {
        for (;;)
        {
            const size_t start = seq.size();
            if (*p == '"')
            {
                p++;
                while (*p && *p != '"')
                {
                    const int64_t c = ch();
                    if (c < 0)
                        return fail("bad literal");
                    el_t e;
                    e.ranges.push_back({ QML_CAST(uint32_t, c), QML_CAST(uint32_t, c) });
                    seq.push_back(e);
                }
                if (*p != '"')
                    return fail("unterminated literal");
                p++;
            }
            else if (*p == '[')
            {
                p++;
                el_t e;
                if (*p == '^')
                {
                    e.neg = true;
                    p++;
                }
                while (*p && *p != ']')
                {
                    const int64_t lo = ch();
                    int64_t hi = lo;
                    if (*p == '-' && p[1] != ']')
                    {
                        p++;
                        hi = ch();
                    }
                    if (lo < 0 || hi < lo)
                        return fail("bad character class");
                    e.ranges.push_back({ QML_CAST(uint32_t, lo), QML_CAST(uint32_t, hi) });
                }
                if (*p != ']')
                    return fail("unterminated character class");
                p++;
                seq.push_back(e);
            }
            else if (*p == '<')
            {
                // <name>: the control token of that text (as llama.cpp's grammars write one)
                const char * s = p;
                while (*p && *p != '>' && *p != '\n')
                    p++;
                if (*p != '>')
                    return fail("unterminated token");
                p++;
                const std::string t(s, QML_CAST(size_t, p - s));
                const size_t k = QML_CAST(size_t, std::find(g->tokens.begin(), g->tokens.end(), t) - g->tokens.begin());
                if (k == g->tokens.size())
                    g->tokens.push_back(t);
                el_t e;
                e.ranges.push_back({ k_token0 + QML_CAST(uint32_t, k), k_token0 + QML_CAST(uint32_t, k) });
                seq.push_back(e);
            }
            else if (*p == '.')
            {
                p++;
                el_t e;
                e.neg = true;
                seq.push_back(e);
            }
            else if (*p == '(')
            {
                p++;
                space(true);
                const uint32_t sub = anon(g->rules[rule].name);
                std::vector<std::vector<el_t>> alts;
                if (!alternates(sub, alts, true))
                    return false;
                g->rules[sub].alts = alts;
                if (*p != ')')
                    return fail("missing )");
                p++;
                el_t e;
                e.is_ref = true;
                e.rule = sub;
                seq.push_back(e);
            }
            else
            {
                const char * s = p;
                const std::string n = name();
                if (n.empty())
                    break;
                // a name followed by ::= starts the next rule
                const char * save = p;
                space(false);
                if (p[0] == ':' && p[1] == ':' && p[2] == '=')
                {
                    p = s;
                    break;
                }
                p = save;
                el_t e;
                e.is_ref = true;
                e.rule = rule_id(n);
                seq.push_back(e);
            }
            space(nested);
            // repetition of the last item
            if (*p == '*' || *p == '+' || *p == '?' || *p == '{')
            {
                int64_t mn = 0, mx = -1;
                if (*p == '*')
                    p++;
                else if (*p == '+')
                {
                    mn = 1;
                    p++;
                }
                else if (*p == '?')
                {
                    mx = 1;
                    p++;
                }
                else
                {
                    p++;
                    space(false);
                    mn = 0;
                    while (*p >= '0' && *p <= '9')
                        mn = std::min<int64_t>(mn * 10 + (*p++ - '0'), 1000000);   // a long count is refused below,
                                                                                     // never overflows
                    space(false);
                    mx = mn;
                    if (*p == ',')
                    {
                        p++;
                        space(false);
                        mx = -1;
                        if (*p >= '0' && *p <= '9')
                        {
                            mx = 0;
                            while (*p >= '0' && *p <= '9')
                                mx = std::min<int64_t>(mx * 10 + (*p++ - '0'), 1000000);
                        }
                    }
                    space(false);
                    if (*p != '}' || (mx >= 0 && mx < mn) || mn > 1000 || mx > 1000)
                        return fail("bad repetition");
                    p++;
                }
                repeat(rule, seq, start, mn, mx);
                space(nested);
            }
            if (!*p || *p == '|' || *p == ')' || (!nested && (*p == '\n' || *p == '\r')))
                break;
        }
        return true;
    }

    //------------------------------------------------------------
    //Func : repeat
    //lowers item{mn,mx} (mx -1 = unbounded) at seq[start..] into helper rules
    //  in: rule — owner; seq (in/out) — sequence; start — first element of the item; mn, mx
    // out: none
    //------------------------------------------------------------
    void repeat(uint32_t rule, std::vector<el_t> & seq, size_t start, int64_t mn, int64_t mx)
    {
        const std::vector<el_t> item(seq.begin() + QML_CAST(ptrdiff_t, start), seq.end());
        seq.resize(start);
        for (int64_t i = 0; i < mn; i++)
            seq.insert(seq.end(), item.begin(), item.end());
        el_t ref;
        ref.is_ref = true;
        if (mx < 0)
        {
            // R ::= item R |   (right recursion: the stack does not grow, see expand)
            const uint32_t r = anon(g->rules[rule].name);
            ref.rule = r;
            std::vector<el_t> a = item;
            a.push_back(ref);
            g->rules[r].alts = { a, {} };
            seq.push_back(ref);
            return;
        }
        // optional tail: R1 ::= item R2 | ; ... Rk ::= item |
        uint32_t next = 0;
        bool have = false;
        for (int64_t i = mn; i < mx; i++)
        {
            const uint32_t r = anon(g->rules[rule].name);
            std::vector<el_t> a = item;
            if (have)
            {
                el_t n;
                n.is_ref = true;
                n.rule = next;
                a.push_back(n);
            }
            g->rules[r].alts = { a, {} };
            next = r;
            have = true;
        }
        if (have)
        {
            ref.rule = next;
            seq.push_back(ref);
        }
    }

    //------------------------------------------------------------
    //Func : fail
    //  in: m — message
    // out: false
    //------------------------------------------------------------
    bool fail(const char * m)
    {
        if (err.empty())
            err = std::string(m) + " near \"" + std::string(p, strnlen(p, 24)) + "\"";
        return false;
    }

    //------------------------------------------------------------
    //Func : run
    // out: true on success
    //------------------------------------------------------------
    bool run()
    {
        space(true);
        while (*p)
        {
            const std::string n = name();
            if (n.empty())
                return fail("rule name expected");
            space(false);
            if (!(p[0] == ':' && p[1] == ':' && p[2] == '='))
                return fail("::= expected");
            p += 3;
            space(false);
            const uint32_t id = rule_id(n);
            if (g->rules[id].defined)
                return fail("rule defined twice");
            std::vector<std::vector<el_t>> alts;
            if (!alternates(id, alts, false))
                return false;
            g->rules[id].alts = alts;
            g->rules[id].defined = true;
            space(true);
        }
        for (const rule_t & r : g->rules)
            if (!r.defined)
            {
                err = "undefined rule " + r.name;
                return false;
            }
        return true;
    }
};

//------------------------------------------------------------
//Func : expand
//follows rule references until the top of every stack is a character element (or the stack
//is empty = the sentence may end); right recursion pops the finished frame first
//  in: g — grammar; st — stack; out (out) — stacks; depth — references followed
// out: none
//------------------------------------------------------------
void expand(const qml_grammar & g, stack_t st, std::vector<stack_t> & out, int depth)
{
    t_work += st.size();
    if (st.size() > k_max_stack_len || t_work > k_max_work || past_deadline())
        return;                                              // too deep, too much work for one character, or out of time
    for (;;)
    {
        if (st.empty())
        {
            out.emplace_back();                              // the empty stack itself
            return;
        }
        pos_t & p = st.back();
        const std::vector<el_t> & alt = g.rules[p.rule].alts[p.alt];
        if (p.idx >= alt.size())
        {
            st.pop_back();
            continue;
        }
        const el_t & e = alt[p.idx];
        if (!e.is_ref)
        {
            out.push_back(st);
            return;
        }
        if (depth > k_max_depth || out.size() > k_max_stacks)
            return;                                          // left recursion / explosion: not followed
        p.idx++;
        if (p.idx >= alt.size())
            st.pop_back();                                   // tail position: nothing left to come back to
        const rule_t & r = g.rules[e.rule];
        for (uint32_t a = 0; a < r.alts.size(); a++)
        {
            stack_t s2 = st;
            s2.push_back({ e.rule, a, 0 });
            expand(g, s2, out, depth + 1);
        }
        return;
    }
}

//------------------------------------------------------------
//Func : dedupe
//  in: v (in/out) — stacks
// out: none
//------------------------------------------------------------
void dedupe(std::vector<stack_t> & v)
{
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    // at most k_max_stacks stacks and k_max_work positions in all: the state is copied for every token tried
    size_t k = 0, tot = 0;
    for (; k < v.size() && k < k_max_stacks; k++)
        if ((tot += v[k].size()) > k_max_work)
            break;
    if (k < v.size())
        v.resize(k);
}

//------------------------------------------------------------
//Func : top
//  in: g; st — expanded, non-empty stack
// out: its character element
//------------------------------------------------------------
inline const el_t & top(const qml_grammar & g, const stack_t & st)
{
    const pos_t & p = st.back();
    return g.rules[p.rule].alts[p.alt][p.idx];
}

//------------------------------------------------------------
//Func : match
//  in: e — character element; c — code point
// out: true when e accepts c
//------------------------------------------------------------
inline bool match(const el_t & e, uint32_t c)
{
    bool in = false;
    for (const range_t & r : e.ranges)
        if (c >= r.lo && c <= r.hi)
        {
            in = true;
            break;
        }
    if (c >= k_token0)
        return in && !e.neg;                                 // a control token: only where the grammar names it, never by "." or [^...]
    return in != e.neg;
}

//------------------------------------------------------------
//Func : match_partial
//  in: e — character element; pt — unfinished character
// out: true when some code point the partial bytes can still become is accepted
//------------------------------------------------------------
bool match_partial(const el_t & e, const partial_t & pt)
{
    // code points the bytes can still become; overlong forms and values past U+10FFFF are none
    const uint32_t lo = std::max(pt.value << (6 * pt.left), pt.min), hi = std::min(pt.value << (6 * pt.left) | ((1u << (6 * pt.left)) - 1), 0x10FFFFu);
    if (lo > hi)
        return false;
    if (e.neg)
    {
        // rejected only when every value of [lo, hi] is inside the excluded ranges
        uint32_t c = lo;
        for (;;)
        {
            bool covered = false;
            for (const range_t & r : e.ranges)
                if (c >= r.lo && c <= r.hi)
                {
                    if (r.hi >= hi)
                        return false;
                    c = r.hi + 1;
                    covered = true;
                    break;
                }
            if (!covered)
                return true;
        }
    }
    for (const range_t & r : e.ranges)
        if (r.lo <= hi && r.hi >= lo)
            return true;
    return false;
}

//------------------------------------------------------------
//Func : decode
//UTF-8 bytes after a partial character into code points and the partial left at the end; a control token's text
//(QML_GRAMMAR_TOKEN in front) into the code of the token
//  in: g — grammar (the control tokens it names); s, n — bytes; pt — partial before them
//  in: cps (out); end (out) — partial after them
// out: false on invalid UTF-8 and on a control token the grammar does not name
//------------------------------------------------------------
bool decode(const qml_grammar & g, const char * s, size_t n, partial_t pt, std::vector<uint32_t> & cps, partial_t & end)
{
    cps.clear();
    if (n > 1 && s[0] == QML_GRAMMAR_TOKEN)
    {
        for (size_t k = 0; k < g.tokens.size() && !pt.left; k++)
            if (g.tokens[k].size() == n - 1 && !memcmp(g.tokens[k].data(), s + 1, n - 1))
            {
                cps.push_back(k_token0 + QML_CAST(uint32_t, k));
                end = pt;
                return true;
            }
        return false;
    }
    for (size_t i = 0; i < n; i++)
    {
        const unsigned char c = QML_CAST(unsigned char, s[i]);
        if (pt.left)
        {
            if ((c & 0xC0) != 0x80)
                return false;
            pt.value = pt.value << 6 | (c & 0x3F);
            // a prefix that can only end overlong / past U+10FFFF / in the surrogates is invalid now
            const uint32_t hi = pt.value << (6 * (pt.left - 1)) | ((1u << (6 * (pt.left - 1))) - 1);
            if (hi < pt.min || (pt.value << (6 * (pt.left - 1))) > 0x10FFFF)
                return false;
            if (--pt.left == 0)
            {
                if (pt.value >= 0xD800 && pt.value <= 0xDFFF)
                    return false;
                cps.push_back(pt.value);
                pt = partial_t();
            }
            continue;
        }
        // lead bytes; C0 / C1 (always overlong) and F5.. are not UTF-8
        if (c < 0x80)
            cps.push_back(c);
        else if (c >= 0xC2 && c <= 0xDF)
            pt = { QML_CAST(uint32_t, c & 0x1F), 1, 0x80 };
        else if ((c >> 4) == 14)
            pt = { QML_CAST(uint32_t, c & 0x0F), 2, 0x800 };
        else if (c >= 0xF0 && c <= 0xF4)
            pt = { QML_CAST(uint32_t, c & 0x07), 3, 0x10000 };
        else
            return false;
    }
    end = pt;
    return true;
}

//------------------------------------------------------------
//Func : step
//stacks after reading one code point
//  in: g; in — stacks; c — code point; out (out)
// out: none
//------------------------------------------------------------
void step(const qml_grammar & g, const std::vector<stack_t> & in, uint32_t c, std::vector<stack_t> & out)
{
    out.clear();
    t_work = 0;
    for (const stack_t & st : in)
    {
        if (st.empty() || !match(top(g, st), c))
            continue;
        if (t_work > k_max_work)
            break;                                           // the work bound covers the copies here too
        stack_t s2 = st;
        s2.back().idx++;
        expand(g, s2, out, 0);
    }
    dedupe(out);
}

//------------------------------------------------------------
//Func : run_text
//  in: s — state; text, n — bytes; stacks (out), end (out) — after them
// out: false when the text cannot be read
//------------------------------------------------------------
bool run_text(const qml_grammar_state * s, const char * text, size_t n, std::vector<stack_t> & stacks, partial_t & end)
{
    std::vector<uint32_t> cps;
    if (!decode(*s->g, text, n, s->part, cps, end))
        return false;
    stacks = s->stacks;
    std::vector<stack_t> nx;
    for (uint32_t c : cps)
    {
        step(*s->g, stacks, c, nx);
        stacks.swap(nx);
        if (stacks.empty())
            return false;
    }
    if (end.left)
    {
        bool any = false;
        for (const stack_t & st : stacks)
            any = any || (!st.empty() && match_partial(top(*s->g, st), end));
        return any;
    }
    return true;
}

//------------------------------------------------------------
//Type : cand_t — a candidate under test: index, decoded code points, read position
//------------------------------------------------------------
struct cand_t
{
    uint32_t                      idx;
    const std::vector<uint32_t> * cps;
    uint32_t                      off;
    partial_t                     end;
};

void reject(const qml_grammar & g, const std::vector<stack_t> & stacks, const std::vector<cand_t> & cands,
            std::vector<cand_t> & rejected);

//------------------------------------------------------------
//Func : reject_for_stack
//candidates one stack cannot read (llama.cpp llama_grammar_reject_candidates_for_stack)
//  in: g; st — expanded stack; cands; rejected (out)
// out: none
//------------------------------------------------------------
void reject_for_stack(const qml_grammar & g, const stack_t & st, const std::vector<cand_t> & cands, std::vector<cand_t> & rejected)
{
    rejected.clear();
    if (past_deadline())
    {
        rejected = cands;                                    // out of time: nothing is read
        return;
    }
    if (st.empty())
    {
        // the sentence ended here: only candidates with nothing left are read
        for (const cand_t & c : cands)
            if (c.off < c.cps->size() || c.end.left)
                rejected.push_back(c);
        return;
    }
    const el_t & e = top(g, st);
    std::vector<cand_t> next;
    for (const cand_t & c : cands)
    {
        if (c.off == c.cps->size())
        {
            if (c.end.left && !match_partial(e, c.end))
                rejected.push_back(c);
            continue;
        }
        if (match(e, (*c.cps)[c.off]))
        {
            cand_t n = c;
            n.off++;
            next.push_back(n);
        }
        else
            rejected.push_back(c);
    }
    if (next.empty())
        return;
    stack_t s2 = st;
    s2.back().idx++;
    std::vector<stack_t> after;
    t_work = 0;
    expand(g, s2, after, 0);
    dedupe(after);
    std::vector<cand_t> nr;
    reject(g, after, next, nr);
    for (cand_t c : nr)
    {
        c.off--;                                             // back to this level's position
        rejected.push_back(c);
    }
}

//------------------------------------------------------------
//Func : reject
//candidates no stack can read: each stack judges what the previous ones rejected
//  in: g; stacks; cands; rejected (out)
// out: none
//------------------------------------------------------------
void reject(const qml_grammar & g, const std::vector<stack_t> & stacks, const std::vector<cand_t> & cands,
            std::vector<cand_t> & rejected)
{
    if (stacks.empty())
    {
        rejected = cands;
        return;
    }
    reject_for_stack(g, stacks[0], cands, rejected);
    std::vector<cand_t> r2;
    for (size_t i = 1; i < stacks.size() && !rejected.empty(); i++)
    {
        reject_for_stack(g, stacks[i], rejected, r2);
        rejected.swap(r2);
    }
}

//------------------------------------------------------------
//Func : new_state
//  in: g — grammar; s (out) — stacks at the start of the root rule
// out: none
//------------------------------------------------------------
void new_state(const qml_grammar * g, qml_grammar_state * s)
{
    s->g = g;
    s->stacks.clear();
    t_work = 0;
    for (uint32_t a = 0; a < g->rules[g->root].alts.size(); a++)
        expand(*g, stack_t { { g->root, a, 0 } }, s->stacks, 0);
    dedupe(s->stacks);
}
} // namespace

//------------------------------------------------------------
//Func : left_recursive
//a rule that can reach itself before reading a character (directly, through other rules, or behind rules that can
//be empty): such a grammar expands without end at every step (fuzzing: root ::= root "x" | ... took seconds per
//character), so it is refused as llama.cpp refuses it
//  in: g — rules
// out: name of a left-recursive rule, "" when there is none
//------------------------------------------------------------
static std::string left_recursive(const qml_grammar & g)
{
    const size_t n = g.rules.size();
    std::vector<char> nullable(n, 0);
    for (bool changed = true; changed;)
    {
        changed = false;
        for (size_t r = 0; r < n; r++)
        {
            if (nullable[r])
                continue;
            for (const auto & alt : g.rules[r].alts)
            {
                bool all = true;
                for (const el_t & e : alt)
                    all = all && e.is_ref && e.rule < n && nullable[e.rule];
                if (all)
                {
                    nullable[r] = 1;
                    changed = true;
                    break;
                }
            }
        }
    }
    // edges: a rule to the rules it can start with
    std::vector<std::vector<uint32_t>> first(n);
    for (size_t r = 0; r < n; r++)
        for (const auto & alt : g.rules[r].alts)
            for (const el_t & e : alt)
            {
                if (!e.is_ref || e.rule >= n)
                    break;
                first[r].push_back(e.rule);
                if (!nullable[e.rule])
                    break;
            }
    // a cycle among those edges (iterative depth-first search: 0 new, 1 on the path, 2 done)
    std::vector<char> color(n, 0);
    for (size_t r0 = 0; r0 < n; r0++)
    {
        if (color[r0])
            continue;
        std::vector<std::pair<uint32_t, size_t>> st { { QML_CAST(uint32_t, r0), 0 } };
        color[r0] = 1;
        while (!st.empty())
        {
            auto & top = st.back();
            if (top.second < first[top.first].size())
            {
                const uint32_t nx = first[top.first][top.second++];
                if (color[nx] == 1)
                    return g.rules[nx].name;
                if (!color[nx])
                {
                    color[nx] = 1;
                    st.push_back({ nx, 0 });
                }
            }
            else
            {
                color[top.first] = 2;
                st.pop_back();
            }
        }
    }
    return std::string();
}

//------------------------------------------------------------
//Func : qml_grammar_parse
//  in: text; root; out (out); err (out)
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_grammar_parse(const char * text, const char * root, qml_grammar_t ** out, std::string * err)
{
    *out = nullptr;
    qml_grammar * g = new qml_grammar;
    parser_t ps;
    ps.p = text ? text : "";
    ps.g = g;
    if (!ps.run())
    {
        if (err)
            *err = ps.err;
        delete g;
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_INVALID_ARG), "grammar: %s", ps.err.c_str());
    }
    auto it = ps.ids.find(root ? root : "root");
    if (it == ps.ids.end())
    {
        if (err)
            *err = "no rule " + std::string(root ? root : "root");
        delete g;
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_INVALID_ARG), "grammar: no rule %s", root ? root : "root");
    }
    g->root = it->second;
    const std::string lr = left_recursive(*g);
    if (!lr.empty())
    {
        if (err)
            *err = "left recursion in rule " + lr;
        delete g;
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_INVALID_ARG), "grammar: left recursion in rule %s", lr.c_str());
    }
    qml_grammar_state probe;
    new_state(g, &probe);
    if (probe.stacks.empty())
    {
        if (err)
            *err = "left recursion or empty language";
        delete g;
        return qml_error_set(QML_ERR_MAKE(QML_MOD_TOKENIZER, QML_E_INVALID_ARG), "grammar: left recursion or empty language");
    }
    *out = g;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_grammar_destroy
//  in: g
// out: none
//------------------------------------------------------------
void qml_grammar_destroy(qml_grammar_t * g)
{
    delete g;
}

//------------------------------------------------------------
//Func : qml_grammar_state_new
//  in: g; out (out)
// out: QML_OK
//------------------------------------------------------------
//------------------------------------------------------------
//Type : budget_t — the time of one call against the state's budget (deadline for the call, time used added after)
//------------------------------------------------------------
struct budget_t
{
    const qml_grammar_state * s;
    uint64_t                  t0 = 0;

    //Func : budget_t — starts the call's clock and sets its deadline
    //  in: st — state
    // out: none
    explicit budget_t(const qml_grammar_state * st) : s(st)
    {
        t_over = s->over;
        t_tick = 0;
        t_deadline = 0;
        if (!s->budget_ns || s->over)
            return;
        t0 = now_ns();
        t_deadline = t0 + (s->used_ns < s->budget_ns ? s->budget_ns - s->used_ns : 0);
    }

    //Func : ~budget_t — adds the call's time; out of time marks the state
    //  in: none
    // out: none
    ~budget_t()
    {
        if (t0)
            s->used_ns += now_ns() - t0;
        if (t_over || (s->budget_ns && s->used_ns > s->budget_ns))
            s->over = true;
        t_deadline = 0;
        t_over = false;
    }

    //Func : out — the call may not work
    //  in: none
    // out: true when the budget is spent
    bool out() const
    {
        return s->over;
    }
};

qml_status_t qml_grammar_state_new(const qml_grammar_t * g, qml_grammar_state_t ** out)
{
    qml_grammar_state * s = new qml_grammar_state;
    new_state(g, s);
    *out = s;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_grammar_state_free
//  in: s
// out: none
//------------------------------------------------------------
void qml_grammar_state_free(qml_grammar_state_t * s)
{
    delete s;
}

//------------------------------------------------------------
//Func : qml_grammar_accepts
//  in: s; text, n
// out: 1 when the text can follow
//------------------------------------------------------------
int qml_grammar_accepts(const qml_grammar_state_t * s, const char * text, size_t n)
{
    budget_t b(s);
    if (!n || b.out())
        return 0;
    std::vector<stack_t> st;
    partial_t end;
    return run_text(s, text, n, st, end) && !t_over ? 1 : 0;
}

//------------------------------------------------------------
//Func : qml_grammar_advance
//  in: s; text, n
// out: QML_OK, QML_ERR_INVALID_ARG
//------------------------------------------------------------
qml_status_t qml_grammar_advance(qml_grammar_state_t * s, const char * text, size_t n)
{
    budget_t b(s);
    if (b.out())
        return QML_ERR_INVALID_ARG;
    std::vector<stack_t> st;
    partial_t end;
    if (!run_text(s, text, n, st, end) || t_over)
        return QML_ERR_INVALID_ARG;
    s->stacks.swap(st);
    s->part = end;
    return QML_OK;
}

//------------------------------------------------------------
//Func : qml_grammar_can_end
//  in: s
// out: 1 when a complete sentence was read
//------------------------------------------------------------
int qml_grammar_can_end(const qml_grammar_state_t * s)
{
    if (s->part.left)
        return 0;
    for (const stack_t & st : s->stacks)
        if (st.empty())
            return 1;
    return 0;
}

//------------------------------------------------------------
//Func : qml_grammar_must_end
//  in: s
// out: 1 when only the end is left
//------------------------------------------------------------
int qml_grammar_must_end(const qml_grammar_state_t * s)
{
    if (s->part.left)
        return 0;
    for (const stack_t & st : s->stacks)
        if (!st.empty())
            return 0;
    return 1;
}

//------------------------------------------------------------
//Func : qml_grammar_filter
//  in: s; cand — texts; rejected (out)
// out: none
//------------------------------------------------------------
void qml_grammar_filter(const qml_grammar_state_t * s, const std::vector<const std::string *> & cand, std::vector<uint8_t> & rejected)
{
    budget_t b(s);
    if (b.out())
    {
        rejected.assign(cand.size(), 1);
        return;
    }
    rejected.assign(cand.size(), 0);
    std::vector<std::vector<uint32_t>> cps(cand.size());
    std::vector<cand_t> cs;
    cs.reserve(cand.size());
    for (size_t i = 0; i < cand.size(); i++)
    {
        partial_t end;
        if (!cand[i] || cand[i]->empty() || !decode(*s->g, cand[i]->data(), cand[i]->size(), s->part, cps[i], end))
        {
            rejected[i] = 1;
            continue;
        }
        cs.push_back({ QML_CAST(uint32_t, i), &cps[i], 0, end });
    }
    std::vector<cand_t> rj;
    reject(*s->g, s->stacks, cs, rj);
    for (const cand_t & c : rj)
        rejected[c.idx] = 1;
    if (t_over)
        rejected.assign(cand.size(), 1);                     // cut short: no candidate was fully judged
}

//------------------------------------------------------------
//Func : qml_grammar_set_budget
//  in: s; ns
// out: none
//------------------------------------------------------------
void qml_grammar_set_budget(qml_grammar_state_t * s, uint64_t ns)
{
    s->budget_ns = ns;
}

//------------------------------------------------------------
//Func : qml_grammar_over_budget
//  in: s
// out: 1 when the budget ran out
//------------------------------------------------------------
int qml_grammar_over_budget(const qml_grammar_state_t * s)
{
    return s && s->over ? 1 : 0;
}

//------------------------------------------------------------
//Func : qml_grammar_used_ns
//  in: s
// out: processing time used
//------------------------------------------------------------
uint64_t qml_grammar_used_ns(const qml_grammar_state_t * s)
{
    return s ? s->used_ns : 0;
}
