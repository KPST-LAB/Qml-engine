// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// server/qml_server_chat.inc — chat and completion requests, VLA endpoints, request start.
// Part of server/qml_server.cpp (included inside its unnamed namespace; one translation unit).

//------------------------------------------------------------
//Func : asked_text_of
//the text a request asks with (script_asked, other_asked): its last user message (chat; the text parts of a content array),
//or its prompt (completions), not tool results or earlier turns
//  in: j — body
// out: the text ("" when none)
//------------------------------------------------------------
std::string asked_text_of(const qml_json_t & j)
{
    std::string t;
    auto text_of = [&t](const qml_json_t * c) {
        if (c && c->kind == qml_json_t::STR)
            t = c->str;
        else if (c && c->kind == qml_json_t::ARR)
            for (const qml_json_t & p : c->arr)
            {
                const qml_json_t * x = p.kind == qml_json_t::STR ? &p : p.get("text");
                if (x && x->kind == qml_json_t::STR)
                    t += x->str + "\n";
            }
    };
    if (const qml_json_t * ms = j.get("messages"); ms && ms->kind == qml_json_t::ARR)
    {
        for (size_t i = ms->arr.size(); i-- > 0;)
        {
            const qml_json_t * r = ms->arr[i].get("role");
            if (r && r->kind == qml_json_t::STR && r->str == "user")
            {
                text_of(ms->arr[i].get("content"));
                break;
            }
        }
    }
    else
        text_of(j.get("prompt"));
    return t;
}

//------------------------------------------------------------
//Func : script_asked
//qml_serve --block-char-china auto: what a request asks of the scripts kept out, read from its last user message (chat) or
//its prompt (completions), not from tool results or earlier turns: kana in it or a word naming Japanese or its scripts is
//Japanese; a simplified-only ideograph in it (k_han_simplified) or a word naming Chinese is Chinese (Hanja
//and Chinese apart, so a Hanja answer keeps the simplified-only ideographs out); another Han ideograph in it or a word naming
//Hanja / Hanmun is Hanja. The words are this list's (Korean and English); a request that wants such text without naming it
//stays without it
//  in: j — body
// out: 2 Japanese, 3 Chinese, 1 Hanja, 0 none of them
//------------------------------------------------------------
int script_asked(const qml_json_t & j)
{
    const std::string t = asked_text_of(j);
    bool hz = false, sc = false;
    for (size_t i = 0; i < t.size();)
    {
        const uint8_t c = QML_CAST(uint8_t, t[i]);
        const size_t n = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
        if (n == 1 || i + n > t.size())
        {
            i++;
            continue;
        }
        uint32_t cp = c & (n == 2 ? 0x1F : n == 3 ? 0x0F : 0x07);
        for (size_t q = 1; q < n; q++)
            cp = (cp << 6) | (QML_CAST(uint8_t, t[i + q]) & 0x3F);
        if ((cp >= 0x3041 && cp <= 0x30FF && cp != 0x30FB) || (cp >= 0x31F0 && cp <= 0x31FF) || (cp >= 0xFF66 && cp <= 0xFF9F))
            return 2;
        hz = hz || (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x20000 && cp <= 0x323AF);
        sc = sc || (cp >= 0x4E00 && cp <= 0x9FFF &&
                    std::binary_search(std::begin(k_han_simplified), std::end(k_han_simplified), QML_CAST(uint16_t, cp)));
        i += n;
    }
    std::string low = t;
    for (char & ch : low)
        ch = QML_CAST(char, tolower(QML_CAST(unsigned char, ch)));
    // a word, unless one of the words after it that only start with it ("한자리": one place, "한문장": one sentence)
    auto has = [&low](const char * w, std::initializer_list<const char *> not_ = {}) {
        for (size_t p = low.find(w); p != std::string::npos; p = low.find(w, p + 1))
        {
            bool other = false;
            for (const char * x : not_)
                other = other || low.compare(p, strlen(x), x) == 0;
            if (!other)
                return true;
        }
        return false;
    };
    for (const char * w : { "일본어", "일어로", "일어를", "일어는", "일어 번역", "히라가나", "가타카나", "일본 글자", "일본 문자", "japanese", "hiragana", "katakana", "nihongo" })
        if (has(w))
            return 2;
    if (sc)
        return 3;
    for (const char * w : { "중국어", "중국말", "간체", "chinese", "mandarin" })
        if (has(w))
            return 3;
    if (hz || has("한자", { "한자리", "한자루" }) || has("한문", { "한문장" }))
        return 1;
    for (const char * w : { "사자성어", "고사성어", "hanja", "kanji" })
        if (has(w))
            return 1;
    return 0;
}

//------------------------------------------------------------
//Func : other_asked
//qml_serve --block-char-other auto: whether a request asks for text of another letter script (is_other_script), read from
//asked_text_of: a letter of one in it, or a word naming such a language or script (this list's, Korean and English); a
//request that wants such text without naming it stays without it
//  in: j — body
// out: true when asked
//------------------------------------------------------------
bool other_asked(const qml_json_t & j)
{
    const std::string t = asked_text_of(j);
    for (size_t i = 0; i < t.size();)
    {
        const uint8_t c = QML_CAST(uint8_t, t[i]);
        const size_t n = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
        if (n == 1 || i + n > t.size())
        {
            i++;
            continue;
        }
        uint32_t cp = c & (n == 2 ? 0x1F : n == 3 ? 0x0F : 0x07);
        for (size_t q = 1; q < n; q++)
            cp = (cp << 6) | (QML_CAST(uint8_t, t[i + q]) & 0x3F);
        if (is_other_script(cp))
            return true;
        i += n;
    }
    std::string low = t;
    for (char & ch : low)
        ch = QML_CAST(char, tolower(QML_CAST(unsigned char, ch)));
    static const char * const words[] = {
        "러시아어", "러시아 말", "우크라이나어", "벨라루스어", "불가리아어", "세르비아어", "마케도니아어", "카자흐어", "키르기스어",
        "타지크어", "몽골어", "키릴", "아랍어", "아랍 문자", "아랍문자", "페르시아어", "파르시", "파슈토어",
        "우르두어", "히브리어", "이디시어", "시리아어", "아람어", "힌디어", "산스크리트", "데바나가리", "벵골어", "벵골 문자",
        "마라티어", "네팔어", "구자라트어", "펀자브어", "타밀어", "텔루구어", "칸나다어", "말라얄람어", "싱할라어", "태국어",
        "타이 문자", "라오어", "라오스어", "미얀마어", "버마어", "크메르어", "캄보디아어", "티베트어", "조지아어", "그루지야어",
        "아르메니아어", "암하라어", "에티오피아어", "russian", "ukrainian", "belarusian", "bulgarian", "serbian", "macedonian",
        "kazakh", "kyrgyz", "tajik", "mongolian", "cyrillic", "arabic", "persian", "farsi", "pashto", "urdu", "hebrew", "yiddish",
        "syriac", "aramaic", "hindi", "sanskrit", "devanagari", "bengali", "bangla", "marathi", "nepali", "gujarati", "punjabi",
        "tamil", "telugu", "kannada", "malayalam", "sinhala", "thai", "burmese", "khmer", "tibetan", "georgian", "armenian",
        "amharic", "ethiopic" };
    for (const char * w : words)
        if (low.find(w) != std::string::npos)
            return true;
    return false;
}

//------------------------------------------------------------
//Func : sampling_of
//sampling parameters and stop strings of a request body (chat and completions share them); a parameter the body does not
//name takes the model's recommended value (s->def_*)
//  in: s; j — body; c — request (stop strings kept); q (out) — sampling, stop, logprob callback
// out: "" or the error message
//------------------------------------------------------------
std::string sampling_of(const qml_server * s, const qml_json_t & j, chat_t * c, qml_request_t & q)
{
    q.sampling.temperature = QML_CAST(float, num(j, "temperature", s->def_temp));
    q.sampling.top_p = QML_CAST(float, num(j, "top_p", s->def_top_p));
    q.sampling.min_p = QML_CAST(float, num(j, "min_p", s->def_min_p));
    q.sampling.top_k = QML_CAST(int32_t, num(j, "top_k", s->def_top_k));
    q.sampling.repeat_penalty = QML_CAST(float, num(j, "repeat_penalty", 1.0));
    q.sampling.frequency_penalty = QML_CAST(float, num(j, "frequency_penalty", 0.0));
    q.sampling.presence_penalty = QML_CAST(float, num(j, "presence_penalty", 0.0));
    if (const qml_json_t * ie = j.get("ignore_eos"))               // vLLM / llama.cpp server
        q.sampling.ignore_eos = ie->kind == qml_json_t::BOOL && ie->b ? 1 : 0;
    // qml.block_char_china: tokens holding a Han ideograph or kana never drawn (Korean answers without Hanzi / Hanja /
    // Japanese); the server's --block-char-china when unnamed (auto, script_asked: for a request that asks for Japanese only
    // the simplified-only ideographs kept out, for Chinese only the kana, for Hanja the kana and the simplified-only ideographs)
    const int asked = s->p.block_char_china == 2 ? script_asked(j) : 0;
    q.sampling.block_char_china = s->p.block_char_china == 2 ? (asked == 2 ? 4 : asked == 3 ? 2 : asked == 1 ? 3 : 1) : s->p.block_char_china ? 1 : 0;
    if (const qml_json_t * bh = j.get("block_char_china"))
    {
        if (bh->kind != qml_json_t::BOOL)
            return "block_char_china: true or false";
        q.sampling.block_char_china = bh->b ? 1 : 0;
    }
    // qml.block_char_other: tokens holding a letter of another script (Cyrillic, Arabic, Thai, ...) never drawn; the server's
    // --block-char-other when unnamed (auto: off for a request that holds such a letter or names such a language, other_asked)
    q.sampling.block_char_other = s->p.block_char_other == 2 ? (other_asked(j) ? 0 : 1) : s->p.block_char_other ? 1 : 0;
    if (const qml_json_t * bo = j.get("block_char_other"))
    {
        if (bo->kind != qml_json_t::BOOL)
            return "block_char_other: true or false";
        q.sampling.block_char_other = bo->b ? 1 : 0;
    }
    // priority class: "background" (agents, batch work: after every waiting chat, a few at once) or "foreground"; a
    // number as vLLM's priority (0 = normal, larger = later) is background when above 0
    if (const qml_json_t * pr = j.get("priority"))
    {
        if (pr->kind == qml_json_t::STR && (pr->str == "background" || pr->str == "foreground"))
            q.priority = pr->str == "background" ? 1 : 0;
        else if (pr->kind == qml_json_t::NUM && pr->num >= -1e9 && pr->num <= 1e9)
            q.priority = pr->num > 0 ? 1 : 0;
        else if (pr->kind != qml_json_t::NUL)
            return "priority: \"background\", \"foreground\" or a number (vLLM: above 0 = background)";
    }
    const qml_json_t * seed = j.get("seed");
    int64_t seed_v = 0;
    q.sampling.seed = qml_json_int(seed, INT64_MIN / 2, INT64_MAX / 2, &seed_v) ? QML_CAST(uint64_t, seed_v) : std::random_device{}();
    if (q.sampling.temperature < 0 || q.sampling.temperature > 2 || q.sampling.top_p < 0 || q.sampling.top_p > 1 ||
        q.sampling.min_p < 0 || q.sampling.min_p > 1 || q.sampling.repeat_penalty < 0 ||
        q.sampling.frequency_penalty < -2 || q.sampling.frequency_penalty > 2 || q.sampling.presence_penalty < -2 ||
        q.sampling.presence_penalty > 2)
        return "sampling parameter out of range";
    if (const qml_json_t * sp = j.get("stop"))
    {
        bool ok = sp->kind == qml_json_t::NUL || sp->kind == qml_json_t::STR || sp->kind == qml_json_t::ARR;
        if (sp->kind == qml_json_t::STR && !sp->str.empty())
            c->stops.push_back(sp->str);
        if (sp->kind == qml_json_t::ARR)
            for (const auto & x : sp->arr)
            {
                ok = ok && x.kind == qml_json_t::STR;
                if (ok && !x.str.empty())
                    c->stops.push_back(x.str);
            }
        if (!ok || c->stops.size() > QML_MAX_STOP)
            return "stop: a string or an array of at most 16 strings";
        for (const auto & st : c->stops)
            c->stop_ptrs.push_back(st.c_str());
        q.stop = c->stop_ptrs.data();
        q.n_stop = QML_CAST(uint32_t, c->stop_ptrs.size());
    }
    if (const qml_json_t * nj = j.get("n"))
        if (nj->kind == qml_json_t::NUM && QML_FLOAT_NOT_EQ(nj->num, 1))
        {
            if (nj->num < 1 || nj->num > QML_MAX_CHOICES || QML_FLOAT_NOT_EQ(nj->num, QML_CAST(int, nj->num)))
                return "n: 1..8";
            q.n_choices = QML_CAST(uint32_t, nj->num);
            q.on_choice_token = on_choice_token;
            q.on_choice_done = on_choice_done;
            c->extra.resize(q.n_choices - 1);
        }
    // constrained decoding: "grammar" (GBNF) and "json_schema" (llama.cpp), "response_format" (OpenAI)
    const qml_json_t * schema = nullptr;
    const qml_json_t * gj = j.get("grammar");
    const qml_json_t * sj = j.get("json_schema");
    if (sj && sj->kind == qml_json_t::OBJ)
        schema = sj;
    static qml_json_t any_object = [] {
        qml_json_t o;
        qml_json_parse("{\"type\":\"object\"}", 17, &o, nullptr);
        return o;
    }();
    if (const qml_json_t * rf = j.get("response_format"))
        if (rf->kind == qml_json_t::OBJ)
        {
            const qml_json_t * t = rf->get("type");
            const std::string ty = t && t->kind == qml_json_t::STR ? t->str : "";
            if (ty == "json_object")
                schema = rf->get("schema") ? rf->get("schema") : &any_object;
            else if (ty == "json_schema")
            {
                const qml_json_t * w = rf->get("json_schema");
                schema = w ? w->get("schema") : nullptr;
                if (!schema)
                    return "response_format json_schema: json_schema.schema required";
            }
            else if (!ty.empty() && ty != "text")
                return "response_format type: text, json_object or json_schema";
        }
    if (gj && gj->kind == qml_json_t::STR && !gj->str.empty())
    {
        if (schema)
            return "grammar and json_schema / response_format together";
        c->grammar = gj->str;
    }
    else if (schema)
    {
        std::string err;
        if (qml_json_schema_to_gbnf(qml_json_dump(*schema).c_str(), c->grammar, &err) != QML_OK)
            return "json_schema: " + err;
    }
    if (!c->grammar.empty())
    {
        q.grammar = c->grammar.c_str();
        // reasoning models answer after their reasoning: the grammar starts after it
        c->trigger = c->grammar_all ? "" : c->fam == FAM_THINK ? c->r_close : c->fam == FAM_HARMONY ? "<|channel|>final<|message|>" : "";
        q.grammar_trigger = c->trigger.empty() ? nullptr : c->trigger.c_str();
    }
    return "";
}

//------------------------------------------------------------
//Func : router_prepare
///v1/completions with a session_id on a server with --router-store: the qml session of
//the router session is brought to the router's token log (back to their common start; the router's rest goes in with
//the prompt) and the request becomes a raw session turn: the router's rest + the prompt's tokens, no template
//  in: s; who; rs — the session_id member; c — chat (user_text: a text prompt); ids — a token prompt; q (in/out); why (out)
// out: 0, or the HTTP status of the refusal (why says why)
//------------------------------------------------------------
int router_prepare(qml_server * s, const qml_principal_t & who, const qml_json_t * rs, chat_t * c, std::vector<int32_t> & ids,
                   qml_request_t & q, std::string * why)
{
    if (!s->p.router_store[0])
        return *why = "session_id: only on a server started with --router-store", 400;
    if (rs->kind != qml_json_t::STR || rs->str.empty())
        return *why = "session_id: the router store's session id", 400;
    if (who.role != QML_PRINCIPAL_SERVICE && who.role != QML_PRINCIPAL_ROOT)
        return *why = "router store sessions: service or root callers only", 403;
    const std::string sid = rs->str;
    const size_t sep = sid.find("::");
    const std::string user = sep == std::string::npos ? "router" : sid.substr(0, sep);
    const std::string sess = sep == std::string::npos ? sid : sid.substr(sep + 2);
    const char * tenant = s->p.router_tenant[0] ? s->p.router_tenant : "router";
    if (qml_identity_set(&c->router_id, tenant, user.c_str(), "", sess.c_str()) != QML_OK)
        return *why = "session_id: not a session id this engine can hold", 400;
    // the turn runs as a service of the router tenant: token turns and turns in another user's session are a service's
    // (a root caller may only view another user's session)
    qml_principal_t as = who;
    as.role = QML_PRINCIPAL_SERVICE;
    snprintf(as.tenant_id, sizeof as.tenant_id, "%s", tenant);
    snprintf(as.user_id, sizeof as.user_id, "%s", user.c_str());
    as.agent_id[0] = 0;
    const std::string db = std::string(s->p.router_store) + "/qml.db";
    int32_t * r = nullptr;
    size_t nr = 0;
    int locked = 0;
    if (qml_interop_router_read(db.c_str(), sid.c_str(), &r, &nr, &locked) != QML_OK)
        return *why = std::string("router store: ") + qml_last_error_detail(), 500;
    std::vector<int32_t> router(r, r + nr);
    free(r);
    if (locked)
        return *why = "router session " + sid + " is held by another engine (LOCKED)", 409;
    int32_t * l = nullptr;
    size_t nl = 0;
    qml_status_t st = qml_engine_session_tokens(s->e, &as, &c->router_id, &l, &nl);
    if (st != QML_OK && !QML_IS(st, QML_E_NOT_FOUND))
        return *why = std::string("session: ") + qml_last_error_detail(), 500;
    size_t cp = 0;
    while (cp < nl && cp < nr && l[cp] == router[cp])
        cp++;
    free(l);
    if (cp < nl && (st = qml_engine_session_truncate(s->e, &as, &c->router_id, QML_CAST(uint32_t, cp))) != QML_OK)
        return *why = std::string("session: ") + qml_last_error_detail(), QML_IS(st, QML_E_BUSY) ? 409 : 500;
    std::vector<int32_t> prompt = ids;
    if (!c->user_text.empty())
    {
        int32_t * t = nullptr;
        size_t nt = 0;
        if (qml_engine_tokenize(s->e, c->user_text.data(), c->user_text.size(), nr == 0 ? 1 : 0, &t, &nt) != QML_OK)
            return *why = std::string("prompt: ") + qml_last_error_detail(), 400;
        prompt.assign(t, t + nt);
        free(t);
    }
    c->hist.assign(router.begin() + QML_CAST(std::ptrdiff_t, cp), router.end());
    c->hist.insert(c->hist.end(), prompt.begin(), prompt.end());
    q.ephemeral = 0;
    q.raw_session = 1;
    q.id = c->router_id;
    q.user_text = nullptr;
    q.new_tokens = c->hist.data();
    q.n_new_tokens = c->hist.size();
    c->router = true;
    c->router_sid = sid;
    c->router_user = user;
    c->router_base = nr;
    c->router_who = as;
    q.who = as;
    return 0;
}

//------------------------------------------------------------
//Func : router_write_back
//the turn's tokens (the router's rest, the prompt, the answer) back into the router store's session, once
//  in: c — chat of a router session, done
// out: none
//------------------------------------------------------------
void router_write_back(chat_t * c)
{
    c->router = false;
    int32_t * t = nullptr;
    size_t nt = 0;
    if (qml_engine_session_tokens(c->io->srv->e, &c->router_who, &c->router_id, &t, &nt) == QML_OK && nt > c->router_base)
    {
        const std::string db = std::string(c->io->srv->p.router_store) + "/qml.db";
        if (qml_interop_router_write(db.c_str(), c->router_sid.c_str(), c->router_user.c_str(), QML_CAST(uint32_t, c->router_base),
                                     t + c->router_base, nt - c->router_base) != QML_OK)
            qml_log(QML_LOG_WARN, "server", "router session %s: %s", c->router_sid.c_str(), qml_last_error_detail());
    }
    free(t);
}

//------------------------------------------------------------
//Func : qml_req_merge
//the request's "qml" object: its QML-only members join the top level under the same names, so
//the rest of the parsing reads one place; "client" is kept apart. The same member at the top level with another value,
//an unknown member, a "qml" that is not an object or a numeric qml.priority is refused
//  in: j — request object (changed); client (out) — "name/version" of qml.client ("" = none)
// out: "" or the 400 message
//------------------------------------------------------------
std::string qml_req_merge(qml_json_t & j, std::string * client)
{
    static const char * const names[] = {"session_id", "chat_id", "rig", "recall_range", "knowledge", "attachments", "shared_session_id",
                                         "shared_kind", "collab_inputs", "server_tools", "encrypt", "priority", "block_char_china",
                                         "block_char_other"};
    client->clear();
    const qml_json_t * qp = j.get("qml");
    if (!qp || qp->kind == qml_json_t::NUL)
        return std::string();
    if (qp->kind != qml_json_t::OBJ)
        return "qml: an object of QML-only extensions (docs/manual/api.md)";
    const qml_json_t qo = *qp;                              // copied: j.obj grows below
    for (const auto & m : qo.obj)
    {
        if (m.first == "client")
        {
            const qml_json_t * nm = m.second.kind == qml_json_t::OBJ ? m.second.get("name") : nullptr;
            const qml_json_t * vr = m.second.kind == qml_json_t::OBJ ? m.second.get("version") : nullptr;
            if (m.second.kind != qml_json_t::OBJ || !nm || nm->kind != qml_json_t::STR || nm->str.empty() || nm->str.size() > 64 ||
                (vr && (vr->kind != qml_json_t::STR || vr->str.size() > 32)))
                return "qml.client: {name (1..64 characters), version? (up to 32)}";
            *client = nm->str + (vr && !vr->str.empty() ? "/" + vr->str : std::string());
            continue;
        }
        if (std::find_if(std::begin(names), std::end(names), [&](const char * n) { return m.first == n; }) == std::end(names))
            return "qml." + m.first + ": not a QML extension (docs/manual/api.md)";
        if (m.first == "priority" && m.second.kind != qml_json_t::STR)
            return "qml.priority: \"background\" or \"foreground\" (a number is vLLM's priority, at the top level)";
        if (const qml_json_t * top = j.get(m.first.c_str()))
        {
            if (qml_json_dump(*top) != qml_json_dump(m.second))
                return "qml." + m.first + " and " + m.first + " differ";
            continue;
        }
        j.obj.emplace_back(m.first, m.second);
    }
    return std::string();
}

//------------------------------------------------------------
//Func : handle_completions
//POST /v1/completions: a raw prompt without a session (no template, nothing stored)
//  in: io — loop; req — request; who — principal
// out: none
//------------------------------------------------------------
void handle_completions(io_t * io, evhttp_request * req, const qml_principal_t & who)
{
    evbuffer * in = evhttp_request_get_input_buffer(req);
    const size_t n = evbuffer_get_length(in);
    const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(in, QML_CAST(ssize_t, n)));
    qml_json_t j;
    std::string err;
    if (!qml_json_parse(body ? body : "", n, &j, &err) || j.kind != qml_json_t::OBJ)
        return send_error(req, 400, "invalid JSON: " + err, "invalid_request_error");
    std::string client;
    err = qml_req_merge(j, &client);
    if (!err.empty())
        return send_error(req, 400, err, "invalid_request_error");
    chat_t * c = new chat_t;
    c->io = io;
    c->req = req;
    c->conn = evhttp_request_get_connection(req);
    c->created = now_s();
    c->completion = true;
    c->client = client;
    if (const qml_json_t * pr = j.get("priority"))
        if (pr->kind == qml_json_t::STR)
            c->client_ext.push_back("priority");
    if (j.get("block_char_china"))
        c->client_ext.push_back("block_char_china");
    if (j.get("block_char_other"))
        c->client_ext.push_back("block_char_other");
    memset(&c->res, 0, sizeof c->res);
    qml_request_t q;
    memset(&q, 0, sizeof q);
    q.who = who;
    q.ephemeral = 1;
    // prompt: a string, one string in an array, token ids, or one array of token ids
    std::vector<int32_t> ids;
    const qml_json_t * p = j.get("prompt");
    if (p && p->kind == qml_json_t::ARR && p->arr.size() == 1 && (p->arr[0].kind == qml_json_t::STR || p->arr[0].kind == qml_json_t::ARR))
        p = &p->arr[0];
    bool ok = p && (p->kind == qml_json_t::STR || p->kind == qml_json_t::ARR);
    if (ok && p->kind == qml_json_t::STR)
        c->user_text = p->str;
    if (ok && p->kind == qml_json_t::ARR)
        for (const auto & x : p->arr)
        {
            int64_t id = 0;
            ok = ok && qml_json_int(&x, 0, INT32_MAX, &id);
            if (ok)
                ids.push_back(QML_CAST(int32_t, id));
        }
    if (!ok || (c->user_text.empty() && ids.empty()))
    {
        delete c;
        return send_error(req, 400, "prompt: a non-empty string or token array (one prompt)", "invalid_request_error");
    }
    if (const qml_json_t * sx = j.get("suffix"))
        if (sx->kind != qml_json_t::NUL)
        {
            delete c;
            return send_error(req, 400, "suffix is not supported", "invalid_request_error");
        }
    std::string e = sampling_of(io->srv, j, c, q);
    if (!e.empty())
    {
        delete c;
        return send_error(req, 400, e, "invalid_request_error");
    }
    q.sampling.n_predict = QML_CAST(int32_t, num(j, "max_tokens", 16));  // OpenAI default
    // legacy logprobs: an integer 0..5 (alternatives per token)
    if (const qml_json_t * lp = j.get("logprobs"))
        if (lp->kind == qml_json_t::NUM)
        {
            if (lp->num < 0 || lp->num > 5)
            {
                delete c;
                return send_error(req, 400, "logprobs: 0..5", "invalid_request_error");
            }
            c->logprobs = true;
            q.top_logprobs = QML_CAST(uint8_t, lp->num);
            q.on_logprob = on_logprob;
        }
    const qml_json_t * echo = j.get("echo");
    if (echo && echo->kind == qml_json_t::BOOL && echo->b)
        c->echo = c->user_text;                     // token prompts are not echoed as text
    const qml_json_t * st = j.get("stream");
    c->stream = st && st->kind == qml_json_t::BOOL && st->b;
    // a router store's session (--router-store): its log, then the prompt, as a raw session turn
    if (const qml_json_t * rs = j.get("session_id"))
        if (rs->kind != qml_json_t::NUL)
        {
            std::string why;
            const int code = router_prepare(io->srv, who, rs, c, ids, q, &why);
            if (code)
            {
                delete c;
                return send_error(req, code, why, code == 403 ? "permission_error" : code == 409 ? "conflict" : "invalid_request_error");
            }
            q.render_control = 1;
            c->client_ext.insert(c->client_ext.begin(), "session_id");
            return start_request(io, req, c, q);
        }
    q.user_text = c->user_text.empty() ? nullptr : c->user_text.c_str();
    q.recall_query = c->recall_query.empty() ? nullptr : c->recall_query.c_str();
    c->hist.swap(ids);
    q.new_tokens = c->hist.empty() ? nullptr : c->hist.data();
    q.n_new_tokens = c->hist.size();
    q.render_control = 1;
    start_request(io, req, c, q);
}

//------------------------------------------------------------
//Func : handle_vla_info
//GET /v1/qml/vla: whether the model is a VLA model, and its action settings
//  in: s; req
// out: none
//------------------------------------------------------------
void handle_vla_info(qml_server * s, evhttp_request * req)
{
    std::string b = "{\"vla\":" + std::string(s->vla ? "true" : "false") + ",\"model\":";
    qml_json_escape(b, s->p.model_name, strlen(s->p.model_name));
    if (s->vla)
    {
        qml_vla_info_t vi;
        qml_vla_get_info(s->vla, &vi);
        b += ",\"action_dim\":" + std::to_string(vi.action_dim) + ",\"image_size\":" + std::to_string(vi.image_size) +
             ",\"reasoning\":" + (vi.prompt_style == 1 ? "true" : "false") + ",\"oft\":" + (vi.oft ? "true" : "false") +
             ",\"chunk\":" + std::to_string(vi.chunk) + ",\"proprio_dim\":" + std::to_string(vi.proprio_dim) + ",\"kind\":\"" +
             (vi.flow ? "flow" : vi.oft ? "oft" : "token") + "\",\"steps\":" + std::to_string(vi.steps) + ",\"cameras\":" + std::to_string(vi.cameras) +
             ",\"unnorm_keys\":[";
        for (uint32_t i = 0; i < vi.n_keys; i++)
        {
            const char * k = qml_vla_key(s->vla, i);
            if (i)
                b += ",";
            qml_json_escape(b, k, strlen(k));
        }
        b += "]";
    }
    send_json(req, 200, b + "}");
}

//------------------------------------------------------------
//Func : start_vla_oft
//POST /v1/qml/vla/actions on an OpenVLA-OFT model: BOS, each image's rows, the robot state row (a model with
//the projector), the prompt
//and token 29871, chunk x action_dim empty (all-zero) action rows and the stop token, as one ephemeral pass of bidirectional
//attention; the last hidden state of the rows from the one before the first action row (predict_action's slice) goes to
//the action head (send_vla_chunk)
//  in: io; req; who; c — the chat (key set); j — the body; bins — image bytes; pr — the robot state array
// out: none
//------------------------------------------------------------
void start_vla_oft(io_t * io, evhttp_request * req, const qml_principal_t & who, chat_t * c, const qml_json_t & j, const std::vector<std::string> & bins,
                   const qml_json_t * pr)
{
    qml_server * s = io->srv;
    qml_vla_info_t vi;
    qml_vla_get_info(s->vla, &vi);
    const size_t E = vi.n_embd, img = QML_CAST(size_t, vi.n_rows) * bins.size(), pro = vi.proprio_dim ? 1 : 0;
    c->vla_oft = true, c->vla_images = QML_CAST(uint32_t, bins.size());
    c->vla_rows.resize((img + pro) * E);
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < bins.size(); i++)
        if (qml_vla_encode(s->vla, QML_PTR_CAST(const uint8_t *, bins[i].data()), bins[i].size(), c->vla_rows.data() + i * vi.n_rows * E) != QML_OK)
        {
            const std::string why = qml_last_error_detail();
            delete c;
            return send_error(req, 400, "image " + std::to_string(i) + ": " + why, "invalid_request_error");
        }
    std::vector<float> st(vi.proprio_dim);
    for (uint32_t i = 0; i < vi.proprio_dim; i++)
        st[i] = QML_CAST(float, pr->arr[i].num);
    if (pro && qml_vla_proprio(s->vla, c->vla_key.c_str(), st.data(), vi.proprio_dim, c->vla_rows.data() + img * E) != QML_OK)
    {
        const std::string why = qml_last_error_detail();
        delete c;
        return send_error(req, 400, "proprio: " + why, "invalid_request_error");
    }
    c->vla_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const qml_json_t * ins = j.get("instruction");
    std::vector<char> pb(ins->str.size() + 512);
    qml_vla_prompt(s->vla, ins->str.c_str(), nullptr, pb.data(), pb.size());
    const std::string prompt = pb.data();
    int32_t * t = nullptr;
    size_t nt = 0;
    if (qml_engine_tokenize(s->e, prompt.data(), prompt.size(), 1, &t, &nt) != QML_OK || nt < 2)
    {
        free(t);
        delete c;
        return send_error(req, 500, std::string("prompt: ") + qml_last_error_detail(), "server_error");
    }
    c->hist.assign(t, t + 1);
    c->hist.insert(c->hist.end(), img + pro, 0);
    c->hist.insert(c->hist.end(), t + 1, t + nt);
    free(t);
    if (c->hist.back() != 29871)
        c->hist.push_back(29871);
    const uint32_t a0 = QML_CAST(uint32_t, c->hist.size()), na = vi.chunk * vi.action_dim;
    c->hist.insert(c->hist.end(), na, 1);                   // placeholders (zero rows below), as predict_action's ones
    c->hist.push_back(2);                                    // the stop token, as at training time
    c->vla_hidden.resize(QML_CAST(size_t, na) * E);
    qml_request_t q;
    memset(&q, 0, sizeof q);
    q.who = who;
    q.ephemeral = 1;
    q.new_tokens = c->hist.data();
    q.n_new_tokens = c->hist.size();
    q.embd_rows = c->vla_rows.data();
    q.embd_row0 = 1;
    q.embd_n_rows = QML_CAST(uint32_t, img + pro);
    q.zero_row0 = a0, q.zero_n_rows = na;
    q.full_attention = 1;
    q.hidden_out = c->vla_hidden.data(), q.hidden_row0 = a0 - 1, q.hidden_n_rows = na;
    q.sampling.temperature = 0.0f;
    q.sampling.top_p = 1.0f;
    q.sampling.repeat_penalty = 1.0f;
    q.sampling.n_predict = 1;                                // the pass only; its token is not used
    q.sampling.ignore_eos = 1;
    q.render_control = 1;
    start_request(io, req, c, q);
}

//------------------------------------------------------------
//Func : send_vla_flow
//POST /v1/qml/vla/actions on a flow matching policy (SmolVLA): the whole call here (vision, the
//language model over the prefix, the Euler steps of the action expert) on the policy's own stream, then the reply and one
//[qml][vla] log line. Runs on the I/O thread (some 80 ms on H200)
//  in: io; req; j — the body; bins — image bytes; pr — the robot state array
// out: none
//------------------------------------------------------------
void send_vla_flow(io_t * io, evhttp_request * req, const qml_json_t & j, const std::vector<std::string> & bins, const qml_json_t * pr)
{
    qml_server * s = io->srv;
    qml_vla_info_t vi;
    qml_vla_get_info(s->vla, &vi);
    if (bins.size() != vi.cameras)
        return send_error(req, 400, "images: " + std::to_string(vi.cameras) + " camera images in the policy's order (GET /v1/qml/vla cameras)",
                          "invalid_request_error");
    int64_t seed = 0;
    const qml_json_t * sd = j.get("seed"), * nz = j.get("noise");
    if (sd && sd->kind != qml_json_t::NUL && !qml_json_int(sd, 0, INT64_MAX, &seed))
        return send_error(req, 400, "seed: a whole number >= 0", "invalid_request_error");
    std::vector<float> noise;
    if (nz && nz->kind != qml_json_t::NUL)
    {
        const size_t want = QML_CAST(size_t, vi.chunk) * 32;
        for (size_t i = 0; nz->kind == qml_json_t::ARR && i < nz->arr.size(); i++)
            if (nz->arr[i].kind == qml_json_t::NUM)
                noise.push_back(QML_CAST(float, nz->arr[i].num));
            else
                for (const qml_json_t & x : nz->arr[i].arr)
                    noise.push_back(QML_CAST(float, x.num));
        if (noise.size() != want)
            return send_error(req, 400, "noise: " + std::to_string(want) + " numbers (chunk x 32), for tests", "invalid_request_error");
    }
    std::vector<float> st(vi.proprio_dim);
    for (uint32_t i = 0; i < vi.proprio_dim; i++)
        st[i] = QML_CAST(float, pr->arr[i].num);
    std::vector<const uint8_t *> ip;
    std::vector<size_t> is;
    for (const std::string & x : bins)
        ip.push_back(QML_PTR_CAST(const uint8_t *, x.data())), is.push_back(x.size());
    std::vector<float> act(QML_CAST(size_t, vi.chunk) * vi.action_dim);
    qml_vla_flow_times_t tm{};
    const qml_status_t r = qml_vla_flow(s->vla, ip.data(), is.data(), QML_CAST(uint32_t, ip.size()), j.get("instruction")->str.c_str(), st.data(),
                                        QML_CAST(uint32_t, st.size()), QML_CAST(uint64_t, seed), noise.empty() ? nullptr : noise.data(), act.data(), &tm);
    if (r != QML_OK)
        return send_error(req, QML_IS(r, QML_E_IO) ? 500 : 400, std::string("flow: ") + qml_last_error_detail(),
                          QML_IS(r, QML_E_IO) ? "server_error" : "invalid_request_error");
    std::string b = "{\"object\":\"qml.vla.action\",\"model\":";
    qml_json_escape(b, s->p.model_name, strlen(s->p.model_name));
    char t[64];
    std::string first;
    b += ",\"actions\":[";
    for (uint32_t k = 0; k < vi.chunk; k++)
    {
        std::string row = "[";
        for (uint32_t i = 0; i < vi.action_dim; i++)
        {
            snprintf(t, sizeof t, "%s%.9g", i ? "," : "", QML_CAST(double, act[QML_CAST(size_t, k) * vi.action_dim + i]));
            row += t;
        }
        row += "]";
        if (!k)
            first = row;
        b += (k ? "," : "") + row;
    }
    const double total = tm.vision_ms + tm.prefix_ms + tm.flow_ms;
    char q[320];
    snprintf(q, sizeof q, "],\"action\":%s,\"qml\":{\"vision_ms\":%.3f,\"prefix_ms\":%.3f,\"flow_ms\":%.3f,\"total_ms\":%.3f,\"prefix_rows\":%u,"
             "\"steps\":%u,\"seed\":%lld}}", first.c_str(), tm.vision_ms, tm.prefix_ms, tm.flow_ms, total, tm.prefix_rows, vi.steps, QML_CAST(long long, seed));
    b += q;
    qml_log(QML_LOG_INFO, "vla", "act: flow, %u prefix rows (%zu images), vision %.1f ms, prefix %.1f ms, %u steps %.1f ms, %u actions, first %.4f %.4f "
            "%.4f %.4f %.4f %.4f %.4f", tm.prefix_rows, bins.size(), tm.vision_ms, tm.prefix_ms, vi.steps, tm.flow_ms, vi.chunk, QML_CAST(double, act[0]), QML_CAST(double, act[1]), QML_CAST(double, act[2]),
            QML_CAST(double, act[3]), QML_CAST(double, act[4]), QML_CAST(double, act[5]), QML_CAST(double, act[6]));
    send_json(req, 200, b);
}

//------------------------------------------------------------
//Func : handle_vla_actions
//POST /v1/qml/vla/actions: one action from a camera image and an instruction. The image rows go in place of
//256 prompt rows after BOS, the language model draws 7 tokens greedily as an ephemeral request (nothing stored), and the
//reply (send_vla_action) turns them into the action
//  in: io; req; who
// out: none
//------------------------------------------------------------
void handle_vla_actions(io_t * io, evhttp_request * req, const qml_principal_t & who)
{
    qml_server * s = io->srv;
    if (!s->vla)
        return send_error(req, 400, "the model is not a VLA model (GET /v1/qml/vla)", "unsupported_model");
    evbuffer * in = evhttp_request_get_input_buffer(req);
    const size_t n = evbuffer_get_length(in);
    const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(in, QML_CAST(ssize_t, n)));
    qml_json_t j;
    std::string err;
    if (!qml_json_parse(body ? body : "", n, &j, &err) || j.kind != qml_json_t::OBJ)
        return send_error(req, 400, "invalid JSON: " + err, "invalid_request_error");
    const qml_json_t * im = j.get("image"), * ins = j.get("instruction"), * key = j.get("unnorm_key"), * rp = j.get("reasoning_prefix");
    const qml_json_t * ims = j.get("images"), * pr = j.get("proprio");
    if (!ins || ins->kind != qml_json_t::STR || ins->str.empty())
        return send_error(req, 400, "instruction: a non-empty string", "invalid_request_error");
    qml_vla_info_t vi;
    qml_vla_get_info(s->vla, &vi);
    // images: "image" (one), or "images" (OpenVLA-OFT: the main camera first, then the others, e.g. the wrist camera)
    std::vector<std::string> pics;
    if (ims && ims->kind == qml_json_t::ARR && !im && (vi.oft || vi.flow) && !ims->arr.empty() && ims->arr.size() <= 4)
        for (const qml_json_t & x : ims->arr)
            pics.push_back(x.kind == qml_json_t::STR ? x.str : std::string());
    else if (im && im->kind == qml_json_t::STR && !ims)
        pics.push_back(im->str);
    else
        return send_error(req, 400, vi.oft || vi.flow ? "image or images (1 .. 4): data:image/...;base64 URLs or base64 bytes"
                                           : "image: a data:image/...;base64 URL or base64 bytes", "invalid_request_error");
    std::vector<std::string> bins(pics.size());
    for (size_t i = 0; i < pics.size(); i++)
    {
        std::string mime;
        if (!(data_url(pics[i], &bins[i], &mime) || (b64_decode(pics[i], &bins[i]) && !bins[i].empty())))
            return send_error(req, 400, "image " + std::to_string(i) + ": a data:image/...;base64 URL or base64 bytes", "invalid_request_error");
    }
    const std::string & bytes = bins[0];
    if (vi.proprio_dim && (!pr || pr->kind != qml_json_t::ARR || pr->arr.size() != vi.proprio_dim))
        return send_error(req, 400, "proprio: the robot state, " + std::to_string(vi.proprio_dim) + " numbers (GET /v1/qml/vla proprio_dim)",
                          "invalid_request_error");
    if (!vi.proprio_dim && pr && pr->kind != qml_json_t::NUL)
        return send_error(req, 400, "proprio: for an OpenVLA-OFT model with a robot state projector only (GET /v1/qml/vla proprio_dim)", "invalid_request_error");
    if (vi.flow)
        return send_vla_flow(io, req, j, bins, pr);
    std::string k = key && key->kind == qml_json_t::STR ? key->str : "";
    if (k.empty() && vi.n_keys == 1)
        k = qml_vla_key(s->vla, 0);
    bool known = false;
    for (uint32_t i = 0; i < vi.n_keys; i++)
        known = known || k == qml_vla_key(s->vla, i);
    if (!known)
        return send_error(req, 400, "unnorm_key: one of GET /v1/qml/vla unnorm_keys", "invalid_request_error");
    chat_t * c = new chat_t;
    c->io = io;
    c->req = req;
    c->conn = evhttp_request_get_connection(req);
    c->created = now_s();
    c->completion = true;
    c->vla = true;
    c->vla_key = k;
    memset(&c->res, 0, sizeof c->res);
    if (vi.oft)
        return start_vla_oft(io, req, who, c, j, bins, pr);
    c->vla_rows.resize(QML_CAST(size_t, vi.n_rows) * vi.n_embd);
    const auto t0 = std::chrono::steady_clock::now();
    if (qml_vla_encode(s->vla, QML_PTR_CAST(const uint8_t *, bytes.data()), bytes.size(), c->vla_rows.data()) != QML_OK)
    {
        const std::string why = qml_last_error_detail();
        delete c;
        return send_error(req, 400, "image: " + why, "invalid_request_error");
    }
    c->vla_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    // reasoning (ECoT, Vicuna-style models): the answer starts with the prefix ("TASK:" or an earlier step's kept reasoning)
    // and runs to EOS
    if (rp && rp->kind != qml_json_t::NUL && (rp->kind != qml_json_t::STR || rp->str.empty() || vi.prompt_style != 1))
    {
        delete c;
        return send_error(req, 400, "reasoning_prefix: a non-empty string, for a model with the Vicuna chat prompt (prompt_style 1)", "invalid_request_error");
    }
    c->vla_reason = rp && rp->kind == qml_json_t::STR;
    // BOS, the image rows' places, the rest of the prompt; style 0 then the empty token 29871 as OpenVLA's predict_action adds it
    std::vector<char> pb(ins->str.size() + (c->vla_reason ? rp->str.size() : 0) + 512);
    qml_vla_prompt(s->vla, ins->str.c_str(), c->vla_reason ? rp->str.c_str() : nullptr, pb.data(), pb.size());
    const std::string prompt = pb.data();
    int32_t * t = nullptr;
    size_t nt = 0;
    if (qml_engine_tokenize(s->e, prompt.data(), prompt.size(), 1, &t, &nt) != QML_OK || nt < 2)
    {
        free(t);
        delete c;
        return send_error(req, 500, std::string("prompt: ") + qml_last_error_detail(), "server_error");
    }
    c->hist.assign(t, t + 1);
    c->hist.insert(c->hist.end(), vi.n_rows, 0);
    c->hist.insert(c->hist.end(), t + 1, t + nt);
    free(t);
    if (vi.prompt_style == 0 && c->hist.back() != 29871)
        c->hist.push_back(29871);
    qml_request_t q;
    memset(&q, 0, sizeof q);
    q.who = who;
    q.ephemeral = 1;
    q.new_tokens = c->hist.data();
    q.n_new_tokens = c->hist.size();
    q.embd_rows = c->vla_rows.data();
    q.embd_row0 = 1;
    q.embd_n_rows = vi.n_rows;
    q.sampling.temperature = 0.0f;                           // greedy, as the reference generate()
    q.sampling.top_p = 1.0f;
    q.sampling.repeat_penalty = 1.0f;
    if (c->vla_reason)
    {
        q.sampling.n_predict = QML_CAST(int32_t, std::min<double>(std::max<double>(num(j, "max_tokens", 1024), vi.action_dim + 1), 1536));
        q.sampling.ignore_eos = 0;                           // reasoning, the action, EOS
    }
    else
    {
        q.sampling.n_predict = QML_CAST(int32_t, vi.action_dim);
        q.sampling.ignore_eos = 1;                           // always the action's tokens
    }
    q.render_control = 1;
    start_request(io, req, c, q);
}

//------------------------------------------------------------
//Func : handle_chat
//POST /v1/chat/completions
//  in: io — loop; req — request; who — principal
// out: none
//------------------------------------------------------------
void handle_chat(io_t * io, evhttp_request * req, const qml_principal_t & who)
{
    qml_server * s = io->srv;
    const int64_t t_recv = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    evbuffer * in = evhttp_request_get_input_buffer(req);
    const size_t n = evbuffer_get_length(in);
    const char * body = QML_PTR_CAST(const char *, evbuffer_pullup(in, QML_CAST(ssize_t, n)));
    qml_json_t j;
    std::string err;
    if (!qml_json_parse(body ? body : "", n, &j, &err) || j.kind != qml_json_t::OBJ)
        return send_error(req, 400, "invalid JSON: " + err, "invalid_request_error");
    std::string client;
    err = qml_req_merge(j, &client);
    if (!err.empty())
        return send_error(req, 400, err, "invalid_request_error");
    const qml_json_t * msgs = j.get("messages");
    if (!msgs || msgs->kind != qml_json_t::ARR || msgs->arr.empty())
        return send_error(req, 400, "messages: non-empty array required", "invalid_request_error");
    chat_t * c = new chat_t;
    c->t_recv_us = t_recv;
    c->client = client;
    c->io = io;
    c->req = req;
    c->created = now_s();
    memset(&c->res, 0, sizeof c->res);
    // auto-continue: the new turn is the last user message, or the tool results after the last
    // assistant message; a system message seeds a new session
    std::vector<smsg_t> all;
    std::map<std::string, std::string> ids;
    for (const auto & m : msgs->arr)
    {
        smsg_t x;
        const std::string e = msg_from_json(m, ids, x);
        if (!e.empty())
        {
            delete c;
            return send_error(req, 400, e, "invalid_request_error");
        }
        all.push_back(std::move(x));
    }
    // attachments of the messages: stored (the same bytes again: the same attachment) and the
    // placeholders replaced by a marker the model reads; qml__read_attachment gives their text
    for (smsg_t & m : all)
        for (size_t k = 0; k < m.parts.size(); k++)
        {
            qml_attach_t * att = qml_engine_attachments(s->e);
            if (!att)
            {
                delete c;
                return send_error(req, 501, "attachments are not available on this server", "server_error");
            }
            att_part_t & p = m.parts[k];
            std::string chat;
            if (const qml_json_t * v = j.get("chat_id"))
                chat = v->kind == qml_json_t::STR ? v->str : "";
            if (chat.empty())
                chat = header(req, "X-QML-Chat-Id");
            if (chat.empty())
                chat = header(req, "X-OpenWebUI-Chat-Id");
            qml_attach_meta_t am;
            std::string name = p.name;
            if (p.file_id.empty() && (name == "image" || name == "video"))
            {
                const size_t sl = p.mime.find('/');
                name += "." + (sl == std::string::npos ? std::string("bin") : p.mime.substr(sl + 1));
            }
            const qml_status_t ar = !p.file_id.empty() ? qml_attach_get(att, &who, p.file_id, &am, nullptr)
                                                       : qml_attach_put(att, &who, chat, name, p.mime, p.data.data(), p.data.size(), &am);
            if (ar != QML_OK)
            {
                delete c;
                return send_error(req, 400, std::string("attachment: ") + qml_last_error_detail(), "invalid_request_error");
            }
            const std::string ph = "\x1e" + std::to_string(k) + "\x1f";
            // a stored image sent by id (a client that uploads first, then sends file_id): a picture the image decoder reads
            const bool stored_pic = !p.file_id.empty() && (am.mime == "image/png" || am.mime == "image/jpeg" || am.mime == "image/gif" ||
                                                           am.mime == "image/bmp");
            if (s->p.vision_path[0] && ((p.file_id.empty() && p.name == "image" && am.mime.compare(0, 6, "image/") == 0) || stored_pic))
            {
                // --vision: the image goes to the model as an image (qml_request_t.images); "#" keeps the request-wide index
                // apart from this message's places still to replace (taken out below). An image sent as
                // file_id too (before: an attachment marker and OCR text, so the model saw only the picture's words)
                const size_t at = m.text.find(ph);
                if (at != std::string::npos)
                    m.text.replace(at, ph.size(), "\x1e#" + std::to_string(c->images.size()) + "\x1f");
                c->images.push_back(am.id);
                p.data.clear();
                continue;
            }
            if (p.file_id.empty() && p.name == "video" && !has_video_input(s))
            {
                // a video the model cannot take: refused, not passed on as a file the model would not see
                delete c;
                return send_error(req, 400, "video_url: this model takes no video (" +
                                  std::string(s->p.vision_path[0] ? "its media spec declares none" : "no vision file") + "; see modalities of GET /v1/qml/props)",
                                  "invalid_request_error");
            }
            // a stored video sent by id (a file chosen from the user's files, or one a tool made): read as a video like one
            // sent as video_url, as a stored image is read as an image (before: an attachment marker the model could not read)
            const bool stored_vid = !p.file_id.empty() && am.mime.compare(0, 6, "video/") == 0 && has_video_input(s);
            if ((p.file_id.empty() && p.name == "video" && am.mime.compare(0, 6, "video/") == 0 && has_video_input(s)) || stored_vid)
            {
                // --vision on a Qwen3-VL vision file: the video's frames go to the model as one image place whose attachment
                // holds the frames (decode_video; the engine writes the frame pairs and their times); the frames of a video
                // decoded before are found by the video's attachment
                std::string fr;
                {
                    std::lock_guard<std::mutex> lk(s->video_mu);
                    const auto it = s->video_frames.find(am.id);
                    if (it != s->video_frames.end())
                        fr = it->second;
                }
                if (fr.empty())
                {
                    std::string frames, verr;
                    qml_attach_meta_t fm;
                    if (stored_vid && qml_attach_get(att, &who, p.file_id, &am, &p.data) != QML_OK)
                    {
                        delete c;
                        return send_error(req, 400, std::string("attachment: ") + qml_last_error_detail(), "invalid_request_error");
                    }
                    bool vok = decode_video(s, p.data, &frames, &verr, media_of(s).video.frames_max);
                    if (vok && qml_attach_put(att, &who, chat, "video-frames.png", "image/png", frames.data(), frames.size(), &fm) != QML_OK)
                        vok = false, verr = std::string("attachment: ") + qml_last_error_detail();
                    if (!vok)
                    {
                        delete c;
                        return send_error(req, 400, verr, "invalid_request_error");
                    }
                    fr = fm.id;
                    std::lock_guard<std::mutex> lk(s->video_mu);
                    if (s->video_frames.size() >= 256)
                        s->video_frames.clear();
                    s->video_frames[am.id] = fr;
                }
                const std::string places = "\x1e#" + std::to_string(c->images.size()) + "\x1f";
                c->images.push_back(fr);
                const size_t at = m.text.find(ph);
                if (at != std::string::npos)
                    m.text.replace(at, ph.size(), places);
                p.data.clear();
                continue;
            }
            char sz[32];
            snprintf(sz, sizeof sz, am.bytes >= (1u << 20) ? "%.1f MB" : "%.0f KB",
                     am.bytes >= (1u << 20) ? QML_CAST(double, am.bytes) / 1048576.0 : std::max(1.0, QML_CAST(double, am.bytes) / 1024.0));
            // the marker says how to read it: a model without vision (Qwen3, Llama) otherwise answers that it cannot see images
            const std::string marker = "[attachment " + qml_attach_label(am) + ": " + am.name + ", " + am.mime + ", " + sz +
                                       "; qml__read_attachment reads it]";
            const size_t at = m.text.find(ph);
            if (at != std::string::npos)
                m.text.replace(at, ph.size(), (at ? "\n" : "") + marker + "\n");
            c->has_att = true;
            if (s->p.file_inline_tokens && am.mime.compare(0, 6, "image/") != 0)
            {
                // --file-inline-tokens: the document's text now (extraction; a PDF without a text layer goes to OCR), kept with
                // the file for the engine to put after the marker
                std::string t, why, jerr;
                qml_status_t tst = QML_OK;
                att_text(s, am, p.data, &t, &why, &jerr, &tst);
            }
            if (am.index_state.empty())
                att_index_enqueue(s, who, am.id);                // its reference index (RAG) for later questions
            p.data.clear();
        }
    for (smsg_t & m : all)                                   // the images' places as the engine reads them: "\x1e" k "\x1f"
        for (size_t at = m.text.find("\x1e#"); at != std::string::npos; at = m.text.find("\x1e#", at))
            m.text.erase(at + 1, 1);
    for (const smsg_t & m : all)
        if (m.role == QML_TURN_USER && !m.text.empty())
        {
            c->title_seed = title_of(m.text);
            break;
        }
    bool has_system = false;
    for (const smsg_t & m : all)
        if (m.role == QML_TURN_SYSTEM)
        {
            c->system_text = m.text;
            has_system = true;
            break;
        }
    size_t first_new = all.size() - 1;                       // first message of the new turn
    if (all.back().role == QML_TURN_TOOL)
        while (first_new > 0 && all[first_new - 1].role == QML_TURN_TOOL)
            first_new--;
    else if (all.back().role == QML_TURN_USER)
    {
        c->user_text = all.back().text;
        while (first_new > 0 && all[first_new - 1].role == QML_TURN_TOOL)
            first_new--;                                     // results of the last calls, then the user message
        // Open WebUI's task requests (title, follow-ups, tags, queries...): one user message made from
        // its task template, which starts with "### Task:" (the chat itself goes inside it). They are not
        // the user's words: kept out of RIG, given none and no server tools
        bool only = true;
        for (size_t k = 0; k + 1 < all.size(); k++)
            only = only && all[k].role == QML_TURN_SYSTEM;
        c->housekeeping = only && c->user_text.compare(0, 9, "### Task:") == 0;
    }
    else
    {
        delete c;
        return send_error(req, 400, "the last message must be a user message or a tool result", "invalid_request_error");
    }
    for (size_t k = first_new; k < all.size(); k++)
        if (all[k].role == QML_TURN_TOOL)
            c->turns.push_back(all[k]);
    // MCP servers of the request (OpenAI tools[] {"type": "mcp"}): taken out of tools[] here, offered with the server tools
    // below; and the tenant's admin MCP connections (qml_server_mcp.inc)
    std::vector<mcp_conn_t> rq_conns;
    std::shared_ptr<qml_mcp_t> rq_client;
    {
        std::string merr;
        int mcode = 400;
        if (!mcp_request_servers(s, j, who, tool_policy_of(s, who.tenant_id), &rq_conns, &rq_client, &merr, &mcode))
        {
            delete c;
            return send_error(req, mcode, merr, mcode == 403 ? "permission_error" : "invalid_request_error");
        }
    }
    const std::shared_ptr<const mcp_tenant_t> conns = mcp_tenant_of(s, who.tenant_id);
    // tools: fixed for a session (its system turn), part of the prefix-caching key
    const qml_json_t * tj = j.get("tools");
    const qml_json_t * tcj = j.get("tool_choice");
    const std::string tool_choice = tcj && tcj->kind == qml_json_t::STR ? tcj->str : tcj && tcj->kind == qml_json_t::OBJ ? "function" : "auto";
    c->tkind = s->tkind;
    c->r_open = s->r_open;
    c->r_close = s->r_close;
    // tool gateway: the tenant's policy decides which tools the model sees
    c->gate = tool_policy_of(s, who.tenant_id);
    // the local user's policy is for the tool servers only: a request with tools of its own runs as without a policy (its
    // calls, arguments and results as before, no server tools)
    if (c->gate && tj && tj->kind == qml_json_t::ARR && !tj->arr.empty() && tool_policy_is_local(s, c->gate))
        c->gate = nullptr;
    qml_json_t shown;
    if (c->gate)
    {
        if (!qml_engine_tool_gate(s->e) && ((tj && tj->kind == qml_json_t::ARR && !tj->arr.empty()) || !c->turns.empty()))
        {
            delete c;
            return send_error(req, 503, "tool gateway unavailable (its key could not be read): tools refused", "server_error");
        }
        c->caller = caller_hash(who);
        c->role = role_name(who.role);
        c->agent = who.agent_id;
        if (tj && tj->kind == qml_json_t::ARR)
        {
            shown.kind = qml_json_t::ARR;
            for (const auto & tool : tj->arr)
            {
                const qml_json_t * f = tool.get("function");
                const qml_json_t * nm = f ? f->get("name") : nullptr;
                if (!nm || nm->kind != qml_json_t::STR)
                    continue;
                chat_t::exposed_t x;
                x.meta = qml_tool_meta_of(*c->gate, "client", nm->str);
                x.decision = qml_tool_decide(*c->gate, c->role, c->agent, x.meta);
                if (x.decision == QML_TOOL_DENY)
                {
                    c->gate_note += c->gate_note.empty() ? "" : ",";
                    c->gate_note += "{\"name\":";
                    qml_json_escape(c->gate_note, nm->str.data(), nm->str.size());
                    c->gate_note += ",\"decision\":\"deny\",\"reason\":\"not shown to the model (tool policy)\"}";
                    continue;
                }
                if (const qml_json_t * pa = f->get("parameters"))
                    x.params = *pa;
                c->exposed[nm->str] = x;
                shown.arr.push_back(tool);
            }
            tj = &shown;
        }
    }
    // server tools (MCP servers of this server): asked for by name, provider or "*", shown when the
    // tenant's policy allows them; their calls run here (round_of / run_round). A request that names
    // none (no field, no header) gets the policy's server_tools: clients such as Open WebUI send only
    // OpenAI fields; "server_tools": [] turns them off for one request. Not for a shared session (its
    // collaboration format decides the tools)
    std::vector<std::string> want_server;
    bool none_wanted = false;                                 // "server_tools": []: no server tool at all (the server's own too)
    bool from_request = true;                                 // the names came with the request (not the policy's list)
    const std::string want_header = header(req, "X-QML-Server-Tools");
    if (const qml_json_t * st = j.get("server_tools"))
    {
        if (st->kind == qml_json_t::ARR)
            for (const auto & x : st->arr)
                if (x.kind == qml_json_t::STR && !x.str.empty())
                    want_server.push_back(x.str);
        none_wanted = st->kind == qml_json_t::ARR && want_server.empty();
    }
    else if (want_header.empty())
    {
        from_request = false;
        if (c->gate && !c->housekeeping && header(req, "X-QML-Shared-Session").empty() && !j.get("shared_session_id"))
            want_server = c->gate->server_tools;
    }
    else
        for (const std::string & h = want_header; !h.empty();)
        {
            size_t a = 0;
            while (a <= h.size())
            {
                size_t b = h.find(',', a);
                if (b == std::string::npos)
                    b = h.size();
                std::string x = h.substr(a, b - a);
                x.erase(0, x.find_first_not_of(' '));
                x.erase(x.find_last_not_of(' ') + 1);
                if (!x.empty())
                    want_server.push_back(x);
                a = b + 1;
            }
            break;
        }
    // the server's own tools (provider qml, "qml__...") are chosen by name like MCP tools but need neither a tool policy nor
    // tool servers; MCP tools named by the request need both. "*" takes whatever there is
    auto own_name = [](const std::string & w) { return w == "qml" || w.compare(0, 5, "qml__") == 0; };
    auto own_wanted = [&](const char * tool) {
        for (const std::string & w : want_server)
            if (w == "*" || w == "qml" || w == std::string("qml__") + tool)
                return true;
        return false;
    };
    // a name of an admin MCP connection (its label, or label__tool) needs neither a tool policy nor --mcp-config
    auto conn_name = [&](const std::string & w) {
        for (const mcp_conn_t & cn : conns->conns)
            if (w == cn.label || w.compare(0, cn.label.size() + 2, cn.label + "__") == 0)
                return true;
        return false;
    };
    bool mcp_wanted = false, mcp_named = false;
    for (const std::string & w : want_server)
    {
        mcp_wanted = mcp_wanted || !own_name(w);
        mcp_named = mcp_named || (!own_name(w) && w != "*" && !conn_name(w));
    }
    if (mcp_named && from_request && !c->gate)
    {
        delete c;
        return send_error(req, 403, "server_tools: the tenant has no tool policy (server tools must be allowed by one)", "permission_error");
    }
    if (mcp_named && from_request && !s->mcp)
    {
        delete c;
        return send_error(req, 400, "server_tools: this server runs no tool servers (--mcp-config)", "invalid_request_error");
    }
    if (mcp_wanted && c->gate && s->mcp)
    {
        if (shown.kind != qml_json_t::ARR)
        {
            shown.kind = qml_json_t::ARR;
            if (tj && tj->kind == qml_json_t::ARR)
                shown.arr = tj->arr;
        }
        for (const qml_mcp_tool_t & t : qml_mcp_catalog(s->mcp))
        {
            bool asked = false;
            for (const std::string & w : want_server)
                asked = asked || w == "*" || w == t.provider || w == t.exposed;
            if (!asked || c->exposed.count(t.exposed))
                continue;
            chat_t::exposed_t x;
            x.meta = qml_tool_meta_of(*c->gate, t.provider, t.name);
            x.decision = qml_tool_decide(*c->gate, c->role, c->agent, x.meta);
            x.server = true;
            if (x.decision == QML_TOOL_DENY || (x.decision == QML_TOOL_APPROVE && !c->gate->approval_wait))
            {
                // approve without the policy's "approval": "wait": not shown either (no one would be asked)
                c->gate_note += c->gate_note.empty() ? "" : ",";
                c->gate_note += "{\"name\":";
                qml_json_escape(c->gate_note, t.exposed.data(), t.exposed.size());
                c->gate_note += std::string(",\"decision\":\"") + qml_tool_decision_name(x.decision) + "\",\"reason\":\"" +
                                (x.decision == QML_TOOL_DENY ? "not shown to the model (tool policy)" : "server tools needing approval are not shown") +
                                "\"}";
                continue;
            }
            x.params = t.schema;
            std::string fj = "{\"type\":\"function\",\"function\":{\"name\":";
            qml_json_escape(fj, t.exposed.data(), t.exposed.size());
            fj += ",\"description\":";
            qml_json_escape(fj, t.description.data(), t.description.size());
            fj += ",\"parameters\":" + (t.schema.kind == qml_json_t::OBJ ? qml_json_dump(t.schema) : std::string("{\"type\":\"object\"}")) + "}}";
            qml_json_t f;
            if (!qml_json_parse(fj.data(), fj.size(), &f, nullptr))
                continue;
            shown.arr.push_back(f);
            c->exposed[t.exposed] = x;
        }
        tj = &shown;
    }
    // admin MCP connections the caller may use: asked for by name like the server tools, and on when the request names
    // no server_tools (as the policy's list); the request's own MCP servers: every tool their objects keep
    if (!none_wanted && !c->housekeeping && header(req, "X-QML-Shared-Session").empty() && !j.get("shared_session_id"))
    {
        const std::vector<std::string> every = { "*" };
        mcp_offer(c, conns->client, conns->conns, true, from_request ? &want_server : &every, who.user_id, shown, tj);
    }
    if (rq_client)
        mcp_offer(c, rq_client, rq_conns, false, nullptr, who.user_id, shown, tj);
    // the server's own tools (provider "qml"): without a tool policy offered as is, with one the policy decides
    auto offer_builtin = [&](const char * tool, const char * def) {
        const std::string exposed = std::string("qml__") + tool;
        if (c->exposed.count(exposed))
            return;
        chat_t::exposed_t x;
        x.meta = c->gate ? qml_tool_meta_of(*c->gate, "qml", tool) : qml_tool_meta_t();
        x.meta.provider = "qml";
        x.meta.name = tool;
        x.decision = c->gate ? qml_tool_decide(*c->gate, c->role, c->agent, x.meta) : QML_TOOL_ALLOW;
        x.server = x.builtin = true;
        qml_json_t f;
        if (x.decision == QML_TOOL_ALLOW && qml_json_parse(def, strlen(def), &f, nullptr))
        {
            if (shown.kind != qml_json_t::ARR)
            {
                shown.kind = qml_json_t::ARR;
                if (tj && tj->kind == qml_json_t::ARR)
                    shown.arr = tj->arr;
            }
            x.params = *f.get("function")->get("parameters");
            shown.arr.push_back(f);
            c->exposed[exposed] = x;
            tj = &shown;
        }
    };
    // the tool that reads attachments (the caller's own files only): offered in every turn of a chat that has a file,
    // not only in the turn that carries it, so a file of an earlier turn can be read again (its text may have left
    // the context); a chat with a file in an earlier message (the client sent the whole list) or stored under its
    // chat id. Chats without files do not get it (Llama 3.1 calls an offered tool even for a greeting)
    // files named by the request ("attachments") or the agent's default files count as the chat's files
    const std::vector<std::string> agent_att = c->housekeeping ? std::vector<std::string>() : att_agent_files(s, who);
    const qml_json_t * req_att = j.get("attachments");
    bool chat_has_att = c->has_att || !agent_att.empty() || (req_att && req_att->kind == qml_json_t::ARR && !req_att->arr.empty());
    if (!chat_has_att && qml_engine_attachments(s->e) && !c->housekeeping)
    {
        for (const smsg_t & m : all)
            chat_has_att |= m.text.find("[attachment FILE-") != std::string::npos || m.text.find("[attachment att_") != std::string::npos;
        std::string chat;
        if (const qml_json_t * v = j.get("chat_id"))
            chat = v->kind == qml_json_t::STR ? v->str : "";
        if (chat.empty())
            chat = header(req, "X-QML-Chat-Id");
        if (chat.empty())
            chat = header(req, "X-OpenWebUI-Chat-Id");
        // --vision: images the model sees as images are no files to read (the tool made the model read them with OCR)
        const bool vision = s->p.vision_path[0] != 0, video = has_video_input(s);
        auto files_in = [vision, video](const std::vector<qml_attach_meta_t> & v) {
            for (const qml_attach_meta_t & m : v)
                if ((!vision || m.mime.compare(0, 6, "image/") != 0) && (!video || m.mime.compare(0, 6, "video/") != 0))
                    return true;
            return false;
        };
        const uint32_t k_list = vision ? 64 : 1;
        std::vector<qml_attach_meta_t> have;
        if (!chat_has_att && !chat.empty() && qml_attach_list(qml_engine_attachments(s->e), &who, chat, k_list, &have) == QML_OK)
            chat_has_att = files_in(have);
        // a client sending only the new message (session_id) names no file; a file of another chat used again keeps its
        // first chat id: any file of the user offers the tool, except to a model that calls whatever it is offered
        // (Llama 3 template) when the request has no tools
        const qml_json_t * ct = j.get("tools");
        const bool req_tools = (ct && ct->kind == qml_json_t::ARR && !ct->arr.empty()) || !want_server.empty();
        have.clear();
        if (!chat_has_att && (req_tools || !qml_engine_tools_in_user(s->e)) &&
            qml_attach_list(qml_engine_attachments(s->e), &who, "", k_list, &have) == QML_OK)
            chat_has_att = files_in(have);
    }
    // files chosen for the chat without a marker in its messages (the request's "attachments", the chat's settings, the
    // agent's default files): their labels and names go in the tool's description, so the model knows they are there and
    // reads them (before, it answered "please attach the document" to a question about one). The messages stay as the
    // client sent them: a marker added to them would make a client that sends the whole list differ from the session
    std::string chosen;
    if (!c->housekeeping && !none_wanted)
        if (qml_attach_t * att = qml_engine_attachments(s->e))
        {
            std::vector<std::string> ref_ids;
            if (req_att && req_att->kind == qml_json_t::ARR)
                for (const qml_json_t & v : req_att->arr)
                    if (v.kind == qml_json_t::STR)
                        ref_ids.push_back(v.str);
            ref_ids.insert(ref_ids.end(), agent_att.begin(), agent_att.end());
            std::string chat;
            if (const qml_json_t * v = j.get("chat_id"))
                chat = v->kind == qml_json_t::STR ? v->str : "";
            if (chat.empty())
                chat = header(req, "X-QML-Chat-Id");
            if (chat.empty())
                chat = header(req, "X-OpenWebUI-Chat-Id");
            char * keys = nullptr;
            int rig = 1, found = 0;
            if (qml_knowledge_t * kn = qml_engine_knowledge(s->e))
                if (!chat.empty() && qml_kn_settings_get(kn, &who, chat.c_str(), &keys, &rig, &found) == QML_OK && keys)
                    for (const char * l = keys; *l;)
                    {
                        const char * e = strchr(l, '\n');
                        const std::string line(l, e ? QML_CAST(size_t, e - l) : strlen(l));
                        const size_t sl = line.rfind('/');
                        const std::string cid = sl == std::string::npos ? line : line.substr(sl + 1);
                        if (cid.size() == 18 && cid.compare(0, 2, "f-") == 0)
                            ref_ids.push_back("att_" + cid.substr(2));
                        l = e ? e + 1 : l + strlen(l);
                    }
            free(keys);
            std::vector<std::string> seen;
            for (const std::string & id : ref_ids)
            {
                qml_attach_meta_t m;
                if (std::find(seen.begin(), seen.end(), id) != seen.end() || qml_attach_get(att, &who, id, &m, nullptr) != QML_OK ||
                    (s->p.vision_path[0] && m.mime.compare(0, 6, "image/") == 0) ||
                    (m.mime.compare(0, 6, "video/") == 0 && has_video_input(s)))
                    continue;
                seen.push_back(id);
                chosen += (chosen.empty() ? "" : ", ") + qml_attach_label(m) + " (" + m.name + ")";
            }
            chat_has_att = chat_has_att || !chosen.empty();
        }
    std::string read_def;
    {
        std::string d = "Read a file "
                        "attached to this chat: documents as their text, images (photos, screenshots, scans) and scanned PDFs as "
                        "the text OCR finds in them. You cannot see an attachment otherwise: when the user refers to one (read, "
                        "analyze, summarize, translate it), call this with the label of its [attachment FILE-n: ...] marker (FILE-n) before answering. "
                        "A long file comes in parts: the result says the offset of the rest.";
        if (!chosen.empty())
            d += " Files chosen for this chat: " + chosen + ".";
        read_def = "{\"type\":\"function\",\"function\":{\"name\":\"qml__read_attachment\",\"description\":";
        qml_json_escape(read_def, d.data(), d.size());
        read_def += ",\"parameters\":{\"type\":\"object\",\"properties\":{\"id\":{\"type\":"
                      "\"string\",\"description\":\"the attachment's label FILE-n, as its marker shows it\"},\"offset\":{\"type\":\"integer\",\"description\":"
                      "\"where to continue in a long text (from the previous result), 0 = the start\"}},\"required\":[\"id\"],"
                      "\"additionalProperties\":false}}}";
    }
    if (chat_has_att && !c->housekeeping && !none_wanted)
        offer_builtin("read_attachment", read_def.c_str());
    // RIG per chat: the user's other chats are referred to through a tool (qml_engine_recall), not
    // injected; not for shared sessions (their format decides the tools) or a client's own requests. Only when the
    // request or the tenant policy's list names it: a tool definition nobody asked for made answers shorter
    // (2,456 -> 1,145 characters), and llama.cpp / vLLM / SGLang add no tool of their own
    // A model whose template asks for a call whenever tools are listed (Llama 3.x) gets it only when the request
    // already has tools (the client's or server tools): offered alone, it is called for greetings and every question
    const qml_json_t * ctools = j.get("tools");
    const bool has_tools = (ctools && ctools->kind == qml_json_t::ARR && !ctools->arr.empty()) || !want_server.empty();
    if (qml_engine_rig_per_chat(s->e) && own_wanted("search_chats") && !c->housekeeping && header(req, "X-QML-Shared-Session").empty() &&
        !j.get("shared_session_id") && (has_tools || !qml_engine_tools_in_user(s->e)))
        // a request that names qml__read_chat works on the stored chats: searching them is its task, not an exception
        offer_builtin("search_chats", std::find(want_server.begin(), want_server.end(), "qml__read_chat") != want_server.end() ?
                      "{\"type\":\"function\",\"function\":{\"name\":\"qml__search_chats\",\"description\":\"Search the stored "
                      "records of the user's other chats by meaning and words. Returns up to 10 pieces with their chat and turn.\","
                      "\"parameters\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\"}},"
                      "\"required\":[\"query\"],\"additionalProperties\":false}}}" :
                      "{\"type\":\"function\",\"function\":{\"name\":\"qml__search_chats\",\"description\":\"Search the user's "
                      "OTHER, earlier chats (separate conversations) for what was said there. Only when the user refers to another "
                      "conversation. Never for something said earlier in this chat: those messages are already above, read them.\","
                      "\"parameters\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\",\"description\":"
                      "\"what to look for, in the user's words\"}},\"required\":[\"query\"],\"additionalProperties\":false}}}");
    // the turns a found row stands in: only when named itself ("*" and "qml" leave it out: chats that ask for every tool
    // keep the tools they had)
    if (qml_engine_rig_per_chat(s->e) && !c->housekeeping && header(req, "X-QML-Shared-Session").empty() && !j.get("shared_session_id") &&
        std::find(want_server.begin(), want_server.end(), "qml__read_chat") != want_server.end())
        offer_builtin("read_chat",
                      "{\"type\":\"function\",\"function\":{\"name\":\"qml__read_chat\",\"description\":\"Read the full text of "
                      "turns of one of the user's other chats. qml__search_chats shows only the beginning of a record: read the "
                      "turns, and the ones before and after them, before relying on it.\",\"parameters\":{\"type\":\"object\","
                      "\"properties\":{\"chat\":{\"type\":\"string\",\"description\":\"ID of a found row's [chat ID turn N]\"},"
                      "\"turn\":{\"type\":\"integer\",\"description\":\"first turn to read (N, or an earlier or later one)\"},"
                      "\"last_turn\":{\"type\":\"integer\",\"description\":\"only to read further than the text turn "
                      "stands in, which is always shown whole\"},\"offset\":{\"type\":\"integer\",\"description\":\"where to continue in a long text (from the "
                      "previous result), 0 = the start\"}},\"required\":[\"chat\",\"turn\"],\"additionalProperties\":false}}}");
    if (c->gate)
    {
        {
            if (tcj && tcj->kind == qml_json_t::OBJ)
                if (const qml_json_t * f = tcj->get("function"))
                    if (const qml_json_t * nm = f->get("name"))
                        if (nm->kind == qml_json_t::STR && !c->exposed.count(nm->str))
                        {
                            delete c;
                            return send_error(req, 403, "tool_choice: " + nm->str + " is not allowed by the tool policy", "permission_error");
                        }
            if (tj && tj->kind == qml_json_t::ARR && tj->arr.empty() && (tool_choice == "required" || tool_choice == "function"))
            {
                delete c;
                return send_error(req, 403, "tool_choice: no tool of the request is allowed by the tool policy", "permission_error");
            }
        }
    }
    // a template without a tool format (Gemma 3): the tools are ignored, as llama.cpp does
    if (tj && tj->kind == qml_json_t::ARR && !tj->arr.empty() && s->tools_ok)
    {
        c->tools = qml_json_dump(*tj);
        c->tools_on = true;                         // "none": the prompt keeps the tools, no call is parsed
        c->tools_parse = tool_choice != "none";
        // a forced call: its JSON follows the schema (harmony: a control-token header; a model's own call
        // syntax such as Gemma 4's is not JSON: left to the model there)
        const bool by_rcpt = qml_chat_by_recipient(s->r_open.c_str()) && s->syntax && s->syntax->mode == qml_call_syntax_t::TAG_ARGS;
        if ((tool_choice == "required" || tool_choice == "function") && (s->forced != "none" || by_rcpt))
        {
            // a call is forced: the call's JSON follows the schema of the tool(s) (harmony: the call is
            // a control-token header, left to the model)
            std::string want;
            if (tool_choice == "function")
                if (const qml_json_t * f = tcj->get("function"))
                    if (const qml_json_t * nm = f->get("name"))
                        want = nm->kind == qml_json_t::STR ? nm->str : "";
            if (by_rcpt)
            {
                const std::string gerr = recipient_grammar(*s->syntax, *tj, want, &c->grammar);
                if (!gerr.empty())
                {
                    delete c;
                    return send_error(req, 400, "tool_choice: " + gerr, "invalid_request_error");
                }
                c->grammar_all = true;
            }
            else if (s->forced == "dsml")
            {
                // DeepSeek-V4.1: a <｜DSML｜ calls> block after the content's "\n\n" (its encoder's form), each invoke one of the
                // tools by name with parameters named from its schema ("string" true or false, values without "<")
                const auto & lit = gbnf_text;
                std::string rules, alts;
                int n_inv = 0;
                for (const auto & tool : tj->arr)
                {
                    const qml_json_t * f = tool.get("function");
                    const qml_json_t * nm = f ? f->get("name") : nullptr;
                    if (!nm || nm->kind != qml_json_t::STR || (!want.empty() && nm->str != want))
                        continue;
                    const qml_json_t * pa = f->get("parameters");
                    const qml_json_t * pr = pa ? pa->get("properties") : nullptr;
                    std::string keys;
                    for (size_t k = 0; pr && pr->kind == qml_json_t::OBJ && k < pr->obj.size(); k++)
                        keys += (k ? " | " : "") + lit(pr->obj[k].first);
                    const std::string id = std::to_string(n_inv++);
                    alts += (alts.empty() ? "" : " | ") + std::string("inv") + id;
                    rules += "inv" + id + " ::= " + lit("<｜DSML｜ invoke name=\"" + nm->str + "\">\n") + " (par" + id + " (\"\\n\" par" + id +
                             ")*)? " + lit("\n</｜DSML｜ invoke>") + "\n";
                    rules += "par" + id + " ::= " + lit("<｜DSML｜ parameter name=\"") + " " + (keys.empty() ? std::string("key") : "(" + keys + ")") +
                             " " + lit("\" string=\"") + " (\"true\" | \"false\") " + lit("\">") + " val " + lit("</｜DSML｜ parameter>") + "\n";
                }
                if (!n_inv)
                {
                    delete c;
                    return send_error(req, 400, "tool_choice: no such tool", "invalid_request_error");
                }
                c->grammar = "root ::= " + lit("\n\n<｜DSML｜ calls>\n") + " inv (\"\\n\" inv)* " + lit("\n</｜DSML｜ calls>") + "\ninv ::= " + alts +
                             "\n" + rules + "key ::= [^\"\\n<]+\nval ::= [^<]*\n";
            }
            else
            {
                std::string any = "{\"anyOf\":[";
                int n_any = 0;
                for (const auto & tool : tj->arr)
                {
                    const qml_json_t * f = tool.get("function");
                    const qml_json_t * nm = f ? f->get("name") : nullptr;
                    if (!nm || nm->kind != qml_json_t::STR || (!want.empty() && nm->str != want))
                        continue;
                    const qml_json_t * pa = f->get("parameters");
                    std::string nj;
                    qml_json_escape(nj, nm->str.data(), nm->str.size());
                    any += std::string(n_any++ ? "," : "") + "{\"type\":\"object\",\"properties\":{\"name\":{\"const\":" + nj + "},\"" +
                           (s->forced == "json_params" ? "parameters" : "arguments") + "\":" +
                           (pa ? qml_json_dump(*pa) : std::string("{\"type\":\"object\"}")) + "},\"required\":[\"name\",\"" +
                           (s->forced == "json_params" ? "parameters" : "arguments") + "\"]}";
                }
                any += "]}";
                std::string gb, gerr;
                if (!n_any || qml_json_schema_to_gbnf(any.c_str(), gb, &gerr) != QML_OK)
                {
                    delete c;
                    return send_error(req, 400, "tool_choice: " + (n_any ? gerr : std::string("no such tool")), "invalid_request_error");
                }
                const size_t nl = gb.find('\n');
                const std::string expr = gb.substr(9, nl - 9);                   // "root ::= " ...
                c->grammar = s->forced == "tag_json"
                    ? "root ::= tc (\"\\n\" tc)*\ntc ::= \"<tool_call>\\n\" call-value \"\\n</tool_call>\"\ncall-value ::= " + expr + gb.substr(nl)
                    : "root ::= " + expr + gb.substr(nl);
            }
        }
    }
    // earlier messages (standard clients send the whole list): the prefix-caching hash and, for a
    // list no session holds, the turns of a new session. System text counts in the hash only.
    // A chat id (chat_id / X-QML-Chat-Id / X-OpenWebUI-Chat-Id) starts the hash: two chats that began with the same
    // messages (the same question answered the same way) hash alike otherwise, and the second chat's next message
    // would continue the first chat's session (serv)
    uint64_t conv_key = 0;
    {
        std::string chat_id;
        if (const qml_json_t * v = j.get("chat_id"))
            if (v->kind == qml_json_t::STR)
                chat_id = v->str;
        if (chat_id.empty())
            chat_id = header(req, "X-QML-Chat-Id");
        if (chat_id.empty())
            chat_id = header(req, "X-OpenWebUI-Chat-Id");
        if (!chat_id.empty())
            conv_key = qml_conv_hash(conv_key, QML_TURN_SYSTEM, ("chat:" + chat_id).data(), chat_id.size() + 5);
        c->chat_id = chat_id;
    }
    if (c->tools_on)
        conv_key = qml_conv_hash(conv_key, QML_TURN_SYSTEM, c->tools.data(), c->tools.size());
    for (size_t k = 0; k < first_new; k++)
    {
        const smsg_t & m = all[k];
        const std::string t = canon(img_key_text(m.text, c->images), m.calls);   // an image counts by its attachment
        conv_key = qml_conv_hash(conv_key, m.role, t.data(), t.size());
        if (m.role != QML_TURN_SYSTEM)
            c->history.push_back(m);
    }
    const qml_json_t * st = j.get("stream");
    c->stream = st && st->kind == qml_json_t::BOOL && st->b;
    qml_request_t q;
    memset(&q, 0, sizeof q);
    q.who = who;
    bool ext_kn = false, ext_kn_set = false, ext_att = false;   // for qml.client_ext
    // reference data (QML extension): an explicit list ("knowledge" / X-QML-Knowledge),
    // else the chat's settings (chat_id / X-QML-Chat-Id / X-OpenWebUI-Chat-Id), else the caller's default;
    // every collection checked for the caller here and again in the engine
    if (qml_knowledge_t * kn = qml_engine_knowledge(s->e))
    {
        std::vector<std::string> refs;
        if (!str_list(j.get("knowledge"), refs))
        {
            delete c;
            return send_error(req, 400, "knowledge: an array of collection ids", "invalid_request_error");
        }
        for (const std::string & h = header(req, "X-QML-Knowledge"); refs.empty() && !h.empty();)
        {
            size_t a = 0;
            while (a <= h.size())
            {
                size_t b = h.find(',', a);
                if (b == std::string::npos)
                    b = h.size();
                std::string x = h.substr(a, b - a);
                while (!x.empty() && x.front() == ' ')
                    x.erase(0, 1);
                while (!x.empty() && x.back() == ' ')
                    x.pop_back();
                if (!x.empty())
                    refs.push_back(x);
                a = b + 1;
            }
            break;
        }
        if (has_file_ref(refs))
        {
            delete c;
            return send_error(req, 400, "knowledge: the index of an attached file is chosen with attachments", "invalid_request_error");
        }
        std::string chat;
        if (const qml_json_t * v = j.get("chat_id"))
            if (v->kind == qml_json_t::STR)
                chat = v->str;
        if (chat.empty())
            chat = header(req, "X-QML-Chat-Id");
        if (chat.empty())
            chat = header(req, "X-OpenWebUI-Chat-Id");
        std::vector<const char *> rp;
        for (const auto & r : refs)
            rp.push_back(r.c_str());
        char * keys = nullptr;
        int rig = 1;
        const qml_status_t ks = qml_kn_resolve(kn, &who, rp.data(), rp.size(), chat.c_str(), &keys, &rig);
        if (ks != QML_OK)
        {
            delete c;
            return send_status(req, ks);
        }
        c->knowledge = keys ? keys : "";
        free(keys);
        ext_kn = !refs.empty();
        ext_kn_set = refs.empty() && (!c->knowledge.empty() || !rig);   // the chat's or the caller's settings chose them
        // files chosen for this request (QML extension "attachments": ids): their reference index
        // joins the collections (RAG; relevant pieces only, for this turn), whatever the chat's settings hold
        std::vector<std::string> files;
        if (!str_list(j.get("attachments"), files))
        {
            delete c;
            return send_error(req, 400, "attachments: an array of attachment ids", "invalid_request_error");
        }
        ext_att = !files.empty();
        ext_kn_set = ext_kn_set || !agent_att.empty();
        for (const std::string & f : agent_att)
            if (std::find(files.begin(), files.end(), f) == files.end())
                files.push_back(f);
        if (!files.empty())
        {
            std::vector<std::string> frefs;
            for (const std::string & f : files)
            {
                if (!att_index_enqueue(s, who, f))
                {
                    delete c;
                    return send_error(req, 404, "no attachment " + f + " of this user (or no reference data store)", "invalid_request_error");
                }
                if (!att_encrypted(s, who, f))
                    frefs.push_back(att_coll_id(f));             // an encrypted file: read through the tool only
            }
            std::vector<const char *> fp;
            for (const auto & r : frefs)
                fp.push_back(r.c_str());
            char * fk = nullptr;
            int frig = 1;
            if (qml_kn_resolve(kn, &who, fp.data(), fp.size(), "", &fk, &frig) == QML_OK && fk && *fk)
                c->knowledge += (c->knowledge.empty() || c->knowledge.back() == '\n' ? "" : "\n") + std::string(fk);
            free(fk);
            c->has_att = true;                                   // and qml__read_attachment for the whole file
        }
        q.knowledge = c->knowledge.empty() ? nullptr : c->knowledge.c_str();
        q.rig_off = rig ? 0 : 1;
        att_keep_unindexed(s, who, c->knowledge);
    }
    // "rig": false in the request turns RIG off for this turn as the chat setting does (the member was read by
    // /v1/qml/import only; a chat request's was ignored)
    if (const qml_json_t * rq = j.get("rig"))
        if (rq->kind == qml_json_t::BOOL && !rq->b)
            q.rig_off = 1;
    if (c->housekeeping)
        q.rig_off = q.rig_skip = 1;
    {
        // a shared session: the caller must take part in it (the engine checks again when it selects the records)
        c->shared_session_id = header(req, "X-QML-Shared-Session");
        if (const qml_json_t * v = j.get("shared_session_id"))
            if (v->kind == qml_json_t::STR)
                c->shared_session_id = v->str;
        if (const qml_json_t * v = j.get("shared_kind"))
            if (v->kind == qml_json_t::STR)
                c->shared_kind = v->str;
        if (!c->shared_session_id.empty())
        {
            qml_ss_store_t * rs = qml_engine_shared_sessions(s->e);
            std::vector<qml_ss_record_t> probe;
            const qml_status_t rr = rs ? qml_ss_records(rs, &who, c->shared_session_id, INT64_MAX, 1, &probe) : QML_ERR_NOT_FOUND;
            if (rr != QML_OK)
            {
                delete c;
                return ss_status(req, rr);
            }
            q.shared_session_id = c->shared_session_id.c_str();
            q.shared_kind = c->shared_kind.empty() ? nullptr : c->shared_kind.c_str();
        }
    }
    std::string sid = header(req, "X-QML-Session");
    if (const qml_json_t * v = j.get("qml_recall_query"))
        if (v->kind == qml_json_t::STR && !v->str.empty())
            c->recall_query = v->str;
    q.recall_query = c->recall_query.empty() ? nullptr : c->recall_query.c_str();
    if (const qml_json_t * v = j.get("session_id"))
        if (v->kind == qml_json_t::STR)
            sid = v->str;
    if (!sid.empty())
    {
        if (session_key(s, &who, sid, &q.id) != QML_OK)
        {
            delete c;
            return send_error(req, 400, "bad session id", "invalid_request_error");
        }
        c->sid_given = true;
        // the session holds the history: every message after the last assistant message is new (before, only the last user
        // message and the tool results right before it went in; the user messages in between were lost)
        if (all.back().role == QML_TURN_USER)
        {
            size_t from = all.size() - 1;
            while (from > 0 && (all[from - 1].role == QML_TURN_USER || all[from - 1].role == QML_TURN_TOOL))
                from--;
            if (from < first_new)
            {
                std::vector<smsg_t> nt;
                for (size_t k = from; k + 1 < all.size(); k++)
                    nt.push_back(all[k]);
                c->turns.swap(nt);
            }
        }
        rig_policy_get(s, q.id, q.rig_mode, c->rig_match);      // the session's RIG policy (PUT .../sessions/{id} rig)
        q.rig_match = c->rig_match.empty() ? nullptr : c->rig_match.c_str();
        if (const qml_json_t * v = j.get("recall_range"))
        {
            // time range recall: the session's exchanges whose requests came in within [from_ms, to_ms)
            int64_t from = -1, to = -1, budget = 0;
            const qml_json_t * b = v->kind == qml_json_t::OBJ ? v->get("budget") : nullptr;
            if (v->kind != qml_json_t::OBJ || !qml_json_int(v->get("from_ms"), 0, INT64_MAX / 1000 - 1, &from) ||
                !qml_json_int(v->get("to_ms"), 0, INT64_MAX / 1000 - 1, &to) || from >= to || (b && !qml_json_int(b, 64, 1 << 20, &budget)))
            {
                delete c;
                return send_error(req, 400, "recall_range: {from_ms, to_ms (> from_ms), budget? (64 or more tokens)}", "invalid_request_error");
            }
            q.recall_range = 1;
            q.recall_from_ms = from;
            q.recall_to_ms = to;
            q.recall_budget = QML_CAST(uint32_t, budget);
        }
    }
    else
    {
        snprintf(q.id.tenant_id, sizeof q.id.tenant_id, "%s", who.tenant_id);
        snprintf(q.id.user_id, sizeof q.id.user_id, "%s", who.user_id);
        snprintf(q.id.agent_id, sizeof q.id.agent_id, "%s", who.agent_id);
        // no session id: prefix caching (the session holding these messages continues)
        q.conv = 1;
        q.conv_key = conv_key;
        engine_msgs(c, c->history, c->hist_msgs);
        q.history = c->hist_msgs.data();
        q.n_history = c->hist_msgs.size();
    }
    // tool results of calls that waited for a person (QML_API_APPROVALS): the recorded result goes in, whatever the client sent
    for (size_t k = 0; k < c->turns.size(); k++)
    {
        std::string why;
        const int code = apr_fill(s, who, q.id.hash, !sid.empty(), c->turns[k], &why);
        if (code)
        {
            delete c;
            return send_error(req, code, "tool result " + std::to_string(k) + ": " + why, code == 409 ? "conflict" : "permission_error");
        }
    }
    // tool results of the new turn answer calls this server returned: each must carry its capability
    // token (the call id) when the tenant's policy requires one; the token names the tool and the session
    if (c->gate && c->gate->require_token)
    {
        qml_tool_gate_t * g = qml_engine_tool_gate(s->e);
        const int64_t now = now_s();
        for (size_t k = 0; k < c->turns.size(); k++)
        {
            smsg_t & m = c->turns[k];
            if (m.role != QML_TURN_TOOL)
                continue;                                      // a user message of the new turn (session_id requests)
            std::string name, why;
            uint64_t from = 0;
            why = m.call_id.empty() ? std::string("missing") : qml_tool_token_check(g, c->caller, m.call_id, now, &name, &from, nullptr);
            if (why.empty() && !m.name.empty() && m.name != name)
                why = "names another tool";
            if (why.empty() && !sid.empty() && from != q.id.hash)
                why = "issued in another session";
            if (!why.empty())
            {
                unspend(s, c);
                delete c;
                return send_error(req, 403, "tool result " + std::to_string(k) + ": tool_call_id is not a valid capability token (" + why + ")",
                                  "permission_error");
            }
            c->spent.push_back(m.call_id);
            m.name = name;                                     // the verified tool name is what the template writes
            qml_tool_gate_result(g, from, qml_tool_meta_of(*c->gate, "client", name));
        }
    }
    q.user_text = c->user_text.empty() ? nullptr : c->user_text.c_str();
    for (const std::string & id : c->images)                 // --vision: the images of the messages
        c->image_ids.push_back(id.c_str());
    q.images = c->image_ids.empty() ? nullptr : c->image_ids.data();
    q.n_images = QML_CAST(uint32_t, c->image_ids.size());
    engine_msgs(c, c->turns, c->turn_msgs);
    q.turns = c->turn_msgs.data();
    q.n_turns = c->turn_msgs.size();
    if (c->tools_on)
    {
        q.tools = c->tools.c_str();
        q.answer_key = answer_key_cb;
    }
    q.system_text = has_system ? c->system_text.c_str() : nullptr;
    // encryption option of a new session: "encrypt": true or X-QML-Encrypt: 1
    const qml_json_t * enc = j.get("encrypt");
    q.encrypt = (enc && enc->kind == qml_json_t::BOOL && enc->b) || header(req, "X-QML-Encrypt") == "1";
    {
        // QML-only client extensions applied to this request, however they came (qml object, top level, header)
        auto has = [&](const char * k) { const qml_json_t * v = j.get(k); return v && v->kind != qml_json_t::NUL; };
        const qml_json_t * rq = j.get("rig");
        const qml_json_t * pr = j.get("priority");
        std::string chat_id = has("chat_id") && j.get("chat_id")->kind == qml_json_t::STR ? j.get("chat_id")->str : std::string();
        if (chat_id.empty())
            chat_id = header(req, "X-QML-Chat-Id") + header(req, "X-OpenWebUI-Chat-Id");
        static const char * const policy[] = {"", "rig_policy:every_turn", "rig_policy:on_match", "rig_policy:off"};
        const std::pair<bool, const char *> ext[] = {
            {c->sid_given, "session_id"},
            {!chat_id.empty(), "chat_id"},
            {rq && rq->kind == qml_json_t::BOOL && !rq->b, "rig"},
            {q.recall_range != 0, "recall_range"},
            {ext_kn, "knowledge"},
            {ext_att, "attachments"},
            {!c->shared_session_id.empty(), "shared_session_id"},
            {!c->shared_session_id.empty() && has("shared_kind"), "shared_kind"},
            {has("collab_inputs"), "collab_inputs"},
            {has("server_tools"), "server_tools"},
            {q.encrypt != 0, "encrypt"},
            {pr && pr->kind == qml_json_t::STR, "priority"},
            {has("block_char_china"), "block_char_china"},
            {has("block_char_other"), "block_char_other"},
            {c->sid_given && q.rig_mode >= 1 && q.rig_mode <= 3, q.rig_mode <= 3 ? policy[q.rig_mode] : ""},
            {ext_kn_set, "knowledge_settings"},
        };
        for (const auto & x : ext)
            if (x.first)
                c->client_ext.push_back(x.second);
    }
    c->fam = s->fam;
    if (const qml_json_t * rf = j.get("reasoning_format"))
        if (rf->kind == qml_json_t::STR && rf->str == "none")
            c->fam = FAM_NONE;
    // a generation prompt ending with <think>: the answer starts in the reasoning (llama.cpp parses the
    // answer after the generation prompt the same way)
    c->sstate = c->fam == FAM_THINK && s->gen_think ? SS_THINK : 0;
    std::string serr = sampling_of(s, j, c, q);
    if (!serr.empty())
    {
        unspend(s, c);
        delete c;
        return send_error(req, 400, serr, "invalid_request_error");
    }
    if (!c->shared_session_id.empty())
    {
        int ccode = 400;
        serr = collab_setup(s, j, who, c, q, &ccode);
        if (!serr.empty())
        {
            unspend(s, c);
            delete c;
            return send_error(req, ccode, serr, ccode == 403 ? "permission_error" : "invalid_request_error");
        }
    }
    // thinking: chat_template_kwargs enable_thinking (llama.cpp, vLLM); a collaboration format answers without it
    // unless asked (its replies carry their own "reasoning")
    {
        const qml_json_t * ctk = j.get("chat_template_kwargs");
        const qml_json_t * et = ctk && ctk->kind == qml_json_t::OBJ ? ctk->get("enable_thinking") : nullptr;
        const bool set = et && et->kind == qml_json_t::BOOL;
        c->no_think = s->fam == FAM_THINK && *qml_engine_think_off(s->e) && (set ? !et->b : c->collab);
        // a template that reads enable_thinking: the request's setting, else llama.cpp's default (true); a
        // collaboration format answers without thinking unless asked
        c->think = !qml_engine_think_vars(s->e) ? -1 : set ? (et->b ? 1 : 0) : c->collab ? 0 : 1;
        think_off(s, c, q);
        // reasoning_effort (OpenAI, vLLM, SGLang; llama.cpp reads chat_template_kwargs.reasoning_effort): gpt-oss's
        // "Reasoning:" line
        const qml_json_t * re = j.get("reasoning_effort");
        if (!re && ctk && ctk->kind == qml_json_t::OBJ)
            re = ctk->get("reasoning_effort");
        if (re && re->kind != qml_json_t::NUL)
        {
            const std::string v = re->kind == qml_json_t::STR ? re->str : std::string();
            c->effort = v == "low" ? 1 : v == "medium" ? 2 : v == "high" ? 3 : 0;
            if (!c->effort)
            {
                unspend(s, c);
                delete c;
                return send_error(req, 400, "reasoning_effort: low, medium or high", "invalid_request_error");
            }
        }
        q.reasoning_effort = c->effort;
    }
    q.sampling.n_predict = QML_CAST(int32_t, num(j, "max_completion_tokens", num(j, "max_tokens", 0)));
    // "logprobs" / "top_logprobs" (0..20, needs logprobs)
    const qml_json_t * lpj = j.get("logprobs");
    c->logprobs = lpj && lpj->kind == qml_json_t::BOOL && lpj->b;
    const double top = num(j, "top_logprobs", 0.0);
    if (top < 0 || top > QML_MAX_TOP_LOGPROBS || (top > 0 && !c->logprobs))
    {
        unspend(s, c);
        delete c;
        return send_error(req, 400, "top_logprobs: 0..20, and logprobs must be true", "invalid_request_error");
    }
    q.top_logprobs = QML_CAST(uint8_t, top);
    q.on_logprob = c->logprobs ? on_logprob : nullptr;
    // reasoning split as llama.cpp's reasoning_format (default auto; "none" streams the raw text)
    q.render_control = 1;                       // harmony markers are control tokens
    if (const qml_json_t * so = j.get("stream_options"))
        if (const qml_json_t * iu = so->get("include_usage"))
            c->include_usage = iu->kind == qml_json_t::BOOL && iu->b;
    start_request(io, req, c, q);
}

//------------------------------------------------------------
//Func : start_request
//registers the request with its connection and submits it to the engine
//  in: io — loop; req — HTTP request; c — chat (filled); q — engine request (filled but callbacks)
// out: none (the reply is sent by chat_wake, or an error now); called on a chat worker it runs on the request's loop
//------------------------------------------------------------
void start_request(io_t * io, evhttp_request * req, chat_t * c, qml_request_t & q)
{
    if (t_io)
        return io_run(io, [&] { start_request(io, req, c, q); });
    qml_server * s = io->srv;
    c->conn = evhttp_request_get_connection(req);
    if (!c->conn)
    {
        // the client left while the request was parsed (libevent detached the request): nothing to run
        unspend(s, c);
        evhttp_send_reply(req, 499, "Client Closed Request", nullptr);
        delete c;
        return;
    }
    q.on_token = on_token;
    q.on_done = on_done;
    // early reply for a plain answer (no tool rounds, no collaboration format, one answer, not the router path), named session
    // or not: the engine replies once the turn is logged and hashed for prefix caching and gives a prefix-caching hit's
    // session back then, so the next request continues it (before, a request without a session id waited for the KV capture)
    q.on_reply = !c->collab && !c->tools_on && c->extra.empty() && !c->router && q.n_choices <= 1 ? on_reply : nullptr;
    q.user = c;
    c->ev = event_new(io->base, -1, 0, chat_wake, c);
    c->drain = evtimer_new(io->base, chat_drain, c);
    if (c->stream && !c->completion && !c->vla)
    {
        c->t_out_us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        c->wait_ev = evtimer_new(io->base, chat_wait, c);
        timeval tv = { k_wait_s, 0 };
        evtimer_add(c->wait_ev, &tv);
    }
    {
        std::lock_guard<std::mutex> g(s->mu);
        s->chats.insert(c);
        s->by_conn[c->conn] = c;
    }
    evhttp_connection_set_closecb(c->conn, conn_closed, s);
    // callbacks may run before submit returns: req_id is set under the chat lock
    std::unique_lock<std::mutex> g(c->mu);
    c->q0 = q;                                                // follow-up rounds of the server tool loop copy it
    c->owner = q.who;
    c->t_start_us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    if (const char * h = evhttp_find_header(evhttp_request_get_input_headers(req), "X-Request-Id"))
        c->rid.assign(h, strnlen(h, 128));
    if (const char * h = evhttp_find_header(evhttp_request_get_input_headers(req), "X-QML-Run"))
        c->run_tag.assign(h, strnlen(h, 128));
    c->auth = auth_used(s, req);
    qml_status_t r = qml_engine_submit_async(s->e, &q, &c->req_id, &c->sess);
    const std::string r_detail = r != QML_OK ? std::string(qml_last_error_detail()) : std::string();   // before unspend's calls
    c->req_id0 = c->req_id;
    g.unlock();
    if (r != QML_OK)
    {
        unspend(s, c);                                         // not run: the same results may be sent again
        send_status(req, r, r_detail.c_str());
        chat_free(c);
    }
}

//------------------------------------------------------------
//Func : work_push
//puts a request in the chat workers' queue
//  in: io — loop; req — HTTP request; who — principal; kind — what the worker does; key — CJOB_FORK: session id
// out: none
//------------------------------------------------------------
void work_push(io_t * io, evhttp_request * req, const qml_principal_t & who, cjob_kind_t kind, const std::string & key)
{
    qml_server * s = io->srv;
    cjob_t * m = new cjob_t;
    m->kind = kind;
    m->key = key;
    m->io = io;
    m->req = req;
    m->who = who;
    {
        std::lock_guard<std::mutex> g(s->cw_mu);
        s->cw_queue.push_back(m);
    }
    s->cw_cv.notify_one();
}

void handle_import(qml_server * s, evhttp_request * req, const qml_principal_t & who);
void handle_session_fork(qml_server * s, evhttp_request * req, const qml_principal_t & who, const std::string & key);

//------------------------------------------------------------
//Func : chat_work
//chat worker thread: takes the waiting requests and handles them (handle_chat, handle_import, handle_session_fork) off the
//loops. Imports and forks run on cw_long_max workers at most; a chat behind waiting ones goes first. Requests still
//waiting at the stop end with 503
//  in: s — server
// out: none
//------------------------------------------------------------
void chat_work(qml_server * s)
{
    // the first request this worker may take now (under cw_mu)
    const auto next = [s] {
        return std::find_if(s->cw_queue.begin(), s->cw_queue.end(), [s](const cjob_t * j) {
            return j->kind == CJOB_CHAT || s->cw_long < s->cw_long_max || s->cw_stop;
        });
    };
    while (true)
    {
        cjob_t * m;
        {
            std::unique_lock<std::mutex> lk(s->cw_mu);
            s->cw_cv.wait(lk, [&] { return s->cw_stop || next() != s->cw_queue.end(); });
            const auto it = next();
            if (it == s->cw_queue.end())
                return;
            m = *it;
            s->cw_queue.erase(it);
            if (m->kind != CJOB_CHAT)
                s->cw_long++;
        }
        t_io = m->io;
        if (s->stopping.load())
            send_error(m->req, 503, "server stopping", "server_error");
        else if (m->kind == CJOB_IMPORT)
            handle_import(s, m->req, m->who);
        else if (m->kind == CJOB_FORK)
            handle_session_fork(s, m->req, m->who, m->key);
        else
            handle_chat(m->io, m->req, m->who);
        t_io = nullptr;
        if (m->kind != CJOB_CHAT)
        {
            std::lock_guard<std::mutex> g(s->cw_mu);
            s->cw_long--;
            s->cw_cv.notify_one();                             // a waiting import or fork
        }
        delete m;
    }
}
