// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/tokenizer/qml_chat_split.cpp — turns of a rendered conversation (qml_chat_split_turns)

#include "model/tokenizer/qml_tokenizer.h"

#include <cctype>
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace
{
//------------------------------------------------------------
//Func : trim
//  in: s, n — text
// out: text without white space at both ends
//------------------------------------------------------------
std::string trim(const char * s, size_t n)
{
    size_t a = 0, b = n;
    while (a < b && isspace(QML_CAST(unsigned char, s[a])))
        a++;
    while (b > a && isspace(QML_CAST(unsigned char, s[b - 1])))
        b--;
    return std::string(s + a, b - a);
}

//------------------------------------------------------------
//Func : role_of
//  in: name — role name of a template header
// out: qml_turn_role_t, QML_TURN_NONE when unknown
//------------------------------------------------------------
uint8_t role_of(const std::string & name)
{
    if (name == "system" || name == "developer")
        return QML_TURN_SYSTEM;
    if (name == "user")
        return QML_TURN_USER;
    if (name == "assistant")
        return QML_TURN_ASSISTANT;
    if (name == "tool" || name == "ipython")
        return QML_TURN_TOOL;
    return QML_TURN_NONE;
}

//------------------------------------------------------------
//Type : family_t — markers of one template family
//a turn is  open ROLE role_end CONTENT close; harmony adds "<|channel|>NAME" between the role
//and "<|message|>" and ends a message with one of three markers
//------------------------------------------------------------
struct family_t
{
    const char * open;
    const char * role_end;     // "\n" for ChatML / Gemma
    const char * close[3];
};

const family_t k_families[] =
{
    { "<|start_header_id|>", "<|end_header_id|>", { "<|eot_id|>", nullptr, nullptr } },        // Llama 3
    { "<|im_start|>", "\n", { "<|im_end|>", nullptr, nullptr } },                               // ChatML
    { "<start_of_turn>", "\n", { "<end_of_turn>", nullptr, nullptr } },                         // Gemma
    { "<|start|>", "<|message|>", { "<|end|>", "<|return|>", "<|call|>" } },                    // harmony (gpt-oss)
    { "<|turn>", "\n", { "<turn|>", nullptr, nullptr } },                                       // Gemma 4
};

//------------------------------------------------------------
//Func : find_close
//  in: t — text; f — family; from — search start
//  in: len (out) — length of the marker found
// out: position of the first end marker, npos when none
//------------------------------------------------------------
size_t find_close(const std::string & t, const family_t & f, size_t from, size_t * len)
{
    size_t best = std::string::npos;
    *len = 0;
    for (const char * c : f.close)
    {
        if (!c)
            continue;
        const size_t p = t.find(c, from);
        if (p < best)
        {
            best = p;
            *len = strlen(c);
        }
    }
    return best;
}

//------------------------------------------------------------
//Func : builtin_family
//  in: t — rendered text
// out: the first built-in family whose opening marker the text has, NULL when none
//------------------------------------------------------------
const family_t * builtin_family(const std::string & t)
{
    for (const family_t & c : k_families)
        if (t.find(c.open) != std::string::npos)
            return &c;
    // a Gemma 4 model turn that tool results continue is stored without a turn opening (the call ended the generation
    // at "<|tool_response>"): the results' end marker names the format
    if (t.find("<tool_response|>") != std::string::npos)
        return &k_families[4];
    return nullptr;
}

//------------------------------------------------------------
//Func : results_of
//the tool results a text starts with: blocks that end with a marker
//  in: body; open — marker before a result; close — marker after it; need_open — a block without the open marker ends the
//      list (false: the open marker is optional, blocks run while a close marker follows); rest (out) — the text after
//      the last block
// out: the results without white space at both ends; empty when the text starts with none
//------------------------------------------------------------
std::vector<std::string> results_of(const std::string & body, const std::string & open, const std::string & close, bool need_open,
                                    std::string * rest)
{
    std::vector<std::string> out;
    size_t at = 0;
    for (;;)
    {
        size_t a = at;
        while (a < body.size() && isspace(QML_CAST(unsigned char, body[a])))
            a++;
        const bool opened = body.compare(a, open.size(), open) == 0;
        if (need_open && !opened)
            break;
        const size_t b = opened ? a + open.size() : a;
        const size_t e = body.find(close, b);
        if (e == std::string::npos)
            break;
        out.push_back(trim(body.data() + b, e - b));
        at = e + close.size();
    }
    *rest = body.substr(at);
    return out;
}

//------------------------------------------------------------
//Func : clean_body
//a turn's text as export gives it: a model turn's thought channel ("<|channel>thought ... <channel|>", Gemma 4) left
//out, a Llama 3 system turn without the date lines its template writes
//  in: body — content without white space at both ends; r — qml_turn_role_t
// out: the text
//------------------------------------------------------------
std::string clean_body(std::string body, uint8_t r)
{
    for (size_t a; (a = body.find("<|channel>")) != std::string::npos;)
    {
        const size_t b = body.find("<channel|>", a);
        body.erase(a, b == std::string::npos ? std::string::npos : b + 10 - a);
        body = trim(body.data(), body.size());
    }
    if (r == QML_TURN_SYSTEM && body.compare(0, 23, "Cutting Knowledge Date:") == 0)
    {
        const size_t cut = body.find("\n\n");                   // the date lines the Llama 3 template writes
        body = cut == std::string::npos ? std::string() : trim(body.data() + cut + 2, body.size() - cut - 2);
    }
    return body;
}

//------------------------------------------------------------
//Func : by_recipient_text
//  in: t — rendered text with "<|start|>" heads
// out: true for messages that name their recipient (Muse Glimmer: "<|start|>assistant to=user<|message|>...<|eot|>"), which
//      share "<|start|>" and "<|message|>" with harmony but have no channels and end with <|eom|> / <|eot|>
//------------------------------------------------------------
bool by_recipient_text(const std::string & t)
{
    if (t.find("<|start|>") == std::string::npos || t.find("<|channel|>") != std::string::npos)
        return false;
    return t.find("<|eot|>") != std::string::npos || t.find("<|eom|>") != std::string::npos ||
           t.find("<|start|>assistant to=") != std::string::npos;
}

//------------------------------------------------------------
//Func : split_by_recipient
//turns of a Muse Glimmer conversation. The assistant messages in a row are one turn: to=self (reasoning) is left out, the
//others (to=commentary, a call to a tool, to=user) are its paragraphs. A result ("tool NAME") is a tool turn without its
//<tool_output> wrapper; the system message (the template's own text around the instructions) is no turn, as harmony's
//  in: t — text; fn, user
// out: turns found
//------------------------------------------------------------
size_t split_by_recipient(const std::string & t, void (*fn)(void * user, uint8_t role, const char * s, size_t n), void * user)
{
    static const std::string start = "<|start|>", msg = "<|message|>";
    size_t found = 0;
    std::string answer;
    auto put = [&](uint8_t r, const std::string & s) {
        if (s.empty())
            return;
        fn(user, r, s.data(), s.size());
        found++;
    };
    for (size_t s = t.find(start); s != std::string::npos;)
    {
        const size_t next = t.find(start, s + start.size());
        const size_t m = t.find(msg, s);
        if (m != std::string::npos && m < next)
        {
            const std::string head = trim(t.data() + s + start.size(), m - s - start.size());
            const size_t cs = m + msg.size();
            size_t ce = std::min(next, t.size());
            for (const char * end : { "<|eom|>", "<|eot|>" })
                ce = std::min(ce, t.find(end, cs));
            std::string body = trim(t.data() + cs, ce - cs);
            if (head.compare(0, 9, "assistant") == 0)
            {
                if (head != "assistant to=self" && !body.empty())
                    answer += (answer.empty() ? "" : "\n\n") + body;
            }
            else
            {
                put(QML_TURN_ASSISTANT, answer);
                answer.clear();
                if (head.compare(0, 5, "tool ") == 0)
                {
                    const size_t nl = body.find('\n'), e = body.rfind("</tool_output>");
                    if (body.compare(0, 12, "<tool_output") == 0 && nl != std::string::npos)
                        body = trim(body.data() + nl, (e == std::string::npos || e < nl ? body.size() : e) - nl);
                    fn(user, QML_TURN_TOOL, body.data(), body.size());
                    found++;
                }
                else if (head == "user")
                    put(QML_TURN_USER, body);
            }
        }
        s = next;
    }
    put(QML_TURN_ASSISTANT, answer);
    return found;
}
} // namespace

//------------------------------------------------------------
//Func : qml_chat_split_turns
//turns of a conversation rendered with its template markers. Llama 3: the date lines of the system
//turn are dropped. Gemma: "model" is the assistant; the system text stays in the first user turn the
//template opens with it. Gemma 4 ("<|turn>role ... <turn|>"): a model turn's thought channel is left out. Harmony: the template's own system message is dropped, the developer
//message is the system turn ("# Instructions" removed), assistant messages outside the final
//channel (analysis, commentary) are not turns.
//Messages that name their recipient (Muse Glimmer) share harmony's markers: split_by_recipient.
//Tool results are tool turns: a ChatML user turn made of <tool_response> blocks (one turn per block), the results that
//continue a Gemma 4 model turn (a text that starts with them, without a turn opening; the rest of that turn follows as
//an assistant turn).
//  in: text; fn, user — called per turn
// out: turns found
//------------------------------------------------------------
size_t qml_chat_split_turns(const char * text, void (*fn)(void * user, uint8_t role, const char * s, size_t n), void * user)
{
    const std::string t = text;
    const family_t * f = builtin_family(t);
    if (!f)
        return 0;
    if (f == &k_families[3] && by_recipient_text(t))
        return split_by_recipient(t, fn, user);
    const bool harmony = f == &k_families[3];
    const std::string open = f->open, role_end = f->role_end;
    size_t found = 0, at = 0;
    if (f == &k_families[4])
    {
        // tool results that continue a model turn, then the rest of that turn (its answer, or its next call): the
        // results are tool turns ("response:NAME{...}", string quotes "<|\"|>" as "), the rest an assistant turn
        const size_t first = t.find(open);
        std::string rest;
        const std::string lead = t.substr(0, first == std::string::npos ? t.size() : first);
        for (std::string r : results_of(lead, "<|tool_response>", "<tool_response|>", false, &rest))
        {
            if (r.compare(0, 9, "response:") == 0)
                r.erase(0, 9);
            for (size_t q; (q = r.find("<|\"|>")) != std::string::npos;)
                r.replace(q, 5, "\"");
            fn(user, QML_TURN_TOOL, r.data(), r.size());
            found++;
        }
        if (found)
        {
            const size_t ce = rest.find(f->close[0]);
            const std::string body = clean_body(trim(rest.data(), ce == std::string::npos ? rest.size() : ce), QML_TURN_ASSISTANT);
            if (!body.empty())
            {
                fn(user, QML_TURN_ASSISTANT, body.data(), body.size());
                found++;
            }
            at = lead.size();
        }
    }
    for (;;)
    {
        const size_t s = t.find(open, at);
        if (s == std::string::npos)
            break;
        const size_t rs = s + open.size();
        const size_t re = t.find(role_end, rs);
        if (re == std::string::npos)
            break;
        std::string role = trim(t.data() + rs, re - rs), channel;
        const size_t ch = harmony ? role.find("<|channel|>") : std::string::npos;
        if (ch != std::string::npos)
        {
            channel = trim(role.data() + ch + 11, role.size() - ch - 11);
            role = trim(role.data(), ch);
        }
        const size_t cs = re + role_end.size();
        size_t cl = 0;
        size_t ce = find_close(t, *f, cs, &cl);
        // a harmony message without its end marker runs to the next "<|start|>"
        const size_t next = t.find(open, cs);
        const bool open_turn = ce == std::string::npos || (harmony && next < ce);
        if (open_turn)
        {
            ce = next == std::string::npos ? t.size() : next;
            cl = 0;
        }
        uint8_t r = role == "model" ? QML_CAST(uint8_t, QML_TURN_ASSISTANT) : role_of(role);
        std::string body = clean_body(trim(t.data() + cs, ce - cs), r);
        if (harmony)
        {
            if (role == "system")
                r = QML_TURN_NONE;                           // the template's model identity message
            else if (role == "developer" && body.compare(0, 14, "# Instructions") == 0)
                body = trim(body.data() + 14, body.size() - 14);
            if (r == QML_TURN_ASSISTANT && !channel.empty() && channel != "final")
                r = QML_TURN_NONE;
        }
        std::string rest;
        std::vector<std::string> results;
        if (f == &k_families[1] && r == QML_TURN_USER)          // ChatML writes tool results as one user turn of blocks
            results = results_of(body, "<tool_response>", "</tool_response>", true, &rest);
        if (!results.empty() && trim(rest.data(), rest.size()).empty())
            for (const std::string & x : results)
            {
                fn(user, QML_TURN_TOOL, x.data(), x.size());
                found++;
            }
        else if (r != QML_TURN_NONE && !(open_turn && body.empty()))
        {
            fn(user, r, body.data(), body.size());
            found++;
        }
        at = ce + cl;
        if (at <= s)
            at = s + open.size();
    }
    return found;
}

//------------------------------------------------------------
//Func : qml_chat_split_turns_marks
//built-in formats first (qml_chat_split_turns); otherwise the turns found by the format's role heads: a turn runs from
//its head to its role's tail (white space trimmed) or to the next head, whichever comes first; a head two roles share
//belongs to the first of user, assistant, system, tool (Gemma's tool turns are user turns, a system text that opens the
//user turn stays in it, as the built-in Gemma split keeps it). A format whose answers have no head (Mistral: the answer
//follows the user turn's tail) but a tail: text outside every other turn that ends with that tail is an assistant turn, and
//so is an open one right after a user or tool turn; anything else there (a leading <s>) is none
//  in: text; m — marks (NULL = built-in only); fn, user
// out: turns found
//------------------------------------------------------------
size_t qml_chat_split_turns_marks(const char * text, const qml_turn_marks_t * m,
                                  void (*fn)(void * user, uint8_t role, const char * s, size_t n), void * user)
{
    const std::string t = text;
    if (!m || builtin_family(t))
        return qml_chat_split_turns(text, fn, user);
    struct mark_t
    {
        std::string head, tail;
        uint8_t     role;
    };
    static const int k_order[4] = { 1, 2, 0, 3 };
    static const uint8_t k_role[4] = { QML_TURN_SYSTEM, QML_TURN_USER, QML_TURN_ASSISTANT, QML_TURN_TOOL };
    std::vector<mark_t> ms;
    for (int i : k_order)
    {
        const std::string & h = m->head[i];
        bool dup = false;
        for (const mark_t & x : ms)
            dup = dup || x.head == h;
        if (dup || trim(h.data(), h.size()).empty())             // a head of white space only marks nothing
            continue;
        ms.push_back({ h, trim(m->tail[i].data(), m->tail[i].size()), k_role[i] });
    }
    // an answer with reasoning opens with the generation prompt alone (the longer head wins where both match)
    if (!trim(m->gen.data(), m->gen.size()).empty())
        ms.push_back({ m->gen, trim(m->tail[2].data(), m->tail[2].size()), QML_TURN_ASSISTANT });
    const std::string bare = trim(m->head[2].data(), m->head[2].size()).empty() ? trim(m->tail[2].data(), m->tail[2].size()) : std::string();
    size_t found = 0, at = 0;
    bool asked = false;                                          // the turn before is a user or tool turn
    // the headless answers in t[a, b)
    const auto answers = [&](size_t a, size_t b)
    {
        while (!bare.empty() && a < b)
        {
            const size_t e = t.find(bare, a);
            const bool closed = e != std::string::npos && e + bare.size() <= b;
            const std::string body = clean_body(trim(t.data() + a, (closed ? e : b) - a), QML_TURN_ASSISTANT);
            if (!body.empty() && (closed || asked))
            {
                fn(user, QML_TURN_ASSISTANT, body.data(), body.size());
                found++;
            }
            asked = false;
            a = closed ? e + bare.size() : b;
        }
    };
    while (!ms.empty())
    {
        size_t s = std::string::npos;
        const mark_t * cur = nullptr;
        for (const mark_t & x : ms)
        {
            const size_t p = t.find(x.head, at);
            if (p != std::string::npos && (p < s || (p == s && x.head.size() > cur->head.size())))
            {
                s = p;
                cur = &x;
            }
        }
        answers(at, cur ? s : t.size());
        if (!cur)
            break;
        const size_t cs = s + cur->head.size();
        size_t next = std::string::npos;
        for (const mark_t & x : ms)
            next = std::min(next, t.find(x.head, cs));
        size_t ce = cur->tail.empty() ? std::string::npos : t.find(cur->tail, cs), cl = cur->tail.size();
        const bool closed = ce != std::string::npos && ce <= next;
        if (!closed)
        {
            ce = next == std::string::npos ? t.size() : next;
            cl = 0;
        }
        const std::string body = clean_body(trim(t.data() + cs, ce - cs), cur->role);
        if (closed || !body.empty())
        {
            fn(user, cur->role, body.data(), body.size());
            found++;
        }
        asked = cur->role == QML_TURN_USER || cur->role == QML_TURN_TOOL;
        at = ce + cl;
    }
    return found;
}

//------------------------------------------------------------
//Func : qml_chat_by_recipient
//  in: open — the reasoning open marker of the chat format
// out: true when it is the head of a message to a recipient (" to=...<|message|>")
//------------------------------------------------------------
bool qml_chat_by_recipient(const char * open)
{
    static const char m[] = "<|message|>";
    const size_t n = open ? strlen(open) : 0, k = sizeof m - 1;
    return n > k + 4 && !strncmp(open, " to=", 4) && !strcmp(open + n - k, m);
}

//------------------------------------------------------------
//Func : recipient_split
//an answer of messages that name their recipient: to=self is reasoning, every other message content (a message to a tool
//holds the call as the template writes it: the call syntax reads it there)
//  in: t — answer rendered with control tokens; it starts inside the first message's head, or (a prefilled head) in its text
//  in: content (out), reasoning (out)
// out: none
//------------------------------------------------------------
static void recipient_split(const std::string & t, std::string & content, std::string & reasoning)
{
    static const std::string msg = "<|message|>", start = "<|start|>";
    size_t at = 0;
    bool self = false, head = t.compare(0, 4, " to=") == 0;
    while (at < t.size())
    {
        if (head)
        {
            const size_t m = t.find(msg, at);
            if (m == std::string::npos)
                break;                                        // cut inside a head: no text
            self = m >= at + 7 && t.compare(m - 7, 7, "to=self") == 0;      // a tool may be named "selfie"
            at = m + msg.size();
        }
        size_t e = t.size();
        for (const char * end : { "<|eom|>", "<|eot|>", "<|start|>" })
            e = std::min(e, t.find(end, at));
        const std::string body = t.substr(at, e - at);
        if (self)
            reasoning += e < t.size() ? trim(body.data(), body.size()) : body;
        else if (!body.empty())
            content += (content.empty() ? "" : "\n\n") + body;       // messages are paragraphs of the answer
        const size_t s = t.find(start, e);
        if (s == std::string::npos)
            break;
        at = s + start.size();
        head = true;
    }
    content.erase(0, std::min(content.find_first_not_of(" \t\r\n"), content.size()));
}

//------------------------------------------------------------
//Func : qml_chat_answer_split
//harmony: final and commentary without a recipient are content, analysis (and a call's text) reasoning
//  in: text, n — answer rendered with control tokens
//  in: content (out), reasoning (out)
//  in: open, close — reasoning markers (the chat format's think rule; "<think>" / "</think>" by default)
// out: none
//------------------------------------------------------------
void qml_chat_answer_split(const char * text, size_t n, std::string & content, std::string & reasoning, const char * open_m,
                           const char * close_m)
{
    const std::string t(text, n);
    content.clear();
    reasoning.clear();
    if (t.find("<|channel|>") != std::string::npos)
    {
        // harmony: [<|start|>assistant]<|channel|>NAME<|message|>TEXT(<|end|>|<|return|>|<|call|>|end)
        size_t at = 0;
        for (;;)
        {
            const size_t c = t.find("<|channel|>", at);
            if (c == std::string::npos)
                break;
            const size_t m = t.find("<|message|>", c);
            if (m == std::string::npos)
                break;
            const std::string ch = t.substr(c + 11, m - c - 11);
            size_t e = t.size();
            for (const char * end : { "<|end|>", "<|return|>", "<|call|>", "<|start|>" })
                e = std::min(e, t.find(end, m + 11));
            const std::string body = t.substr(m + 11, e - m - 11);
            // final, and commentary without a recipient (a preamble), are the answer: llama.cpp, vLLM and SGLang
            const bool answer = ch.compare(0, 5, "final") == 0 || (ch.compare(0, 10, "commentary") == 0 && ch.find(" to=") == std::string::npos);
            (answer ? content : reasoning) += body;
            at = e;
        }
        return;
    }
    if (qml_chat_by_recipient(open_m))
        return recipient_split(t, content, reasoning);
    const size_t ol = strlen(open_m), cl = strlen(close_m);
    const size_t open = t.find(open_m), close = t.find(close_m);
    if (close == std::string::npos)
    {
        if (open != std::string::npos)
            reasoning = t.substr(open + ol);              // still thinking (cut by length / stop)
        else
            content = t;
        return;
    }
    const size_t r0 = open != std::string::npos && open < close ? open + ol : 0;
    reasoning = trim(t.data() + r0, close - r0);
    content = t.substr(close + cl);
    content.erase(0, content.find_first_not_of(" \t\r\n") == std::string::npos ? content.size() : content.find_first_not_of(" \t\r\n"));
}
