// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// server/qml_server_tools.inc — built-in tools, collaboration formats, tool rounds and their worker.
// Part of server/qml_server.cpp (included inside its unnamed namespace; one translation unit).

//------------------------------------------------------------
//Func : search_chats
//the server's tool qml__search_chats (RIG per chat): what the user said in their other chats, by the
//RIG (qml_engine_recall; the asking session's own rows are left out)
//  in: s — server; c — chat (res.id is the asking session); args — {"query"}; text (out); is_error (out); err (out)
// out: QML_OK (text / is_error set)
//------------------------------------------------------------
qml_status_t search_chats(qml_server * s, chat_t * c, const std::string & args, std::string * text, bool * is_error, std::string * err)
{
    (void) err;
    *is_error = true;
    qml_json_t j;
    const qml_json_t * qv = qml_json_parse(args.data(), args.size(), &j, nullptr) ? j.get("query") : nullptr;
    if (!qv || qv->kind != qml_json_t::STR || qv->str.empty())
    {
        *text = "query required";
        return QML_OK;
    }
    qml_identity_t id;
    {
        std::lock_guard<std::mutex> lk(c->mu);
        id = c->res.id;
    }
    char * out = nullptr;
    int n = 0;
    const qml_status_t r = qml_engine_recall(s->e, &id, qv->str.c_str(), 0, &out, &n);
    if (r != QML_OK)
        *text = std::string("search failed: ") + qml_last_error_detail();
    else
    {
        *is_error = false;
        *text = n ? "Records from the user's other chats (most relevant first):\n" + std::string(out)
                  : "nothing about \"" + qv->str + "\" in the user's other chats";
    }
    free(out);
    return QML_OK;
}

//------------------------------------------------------------
//Type : chat_turns_t — messages collected by read_chat
//------------------------------------------------------------
struct chat_turns_t
{
    struct msg_t
    {
        int64_t     turn;
        uint8_t     role;
        std::string text;
    };
    std::vector<msg_t> v;
};

//------------------------------------------------------------
//Func : chat_turn
//qml_engine_messages callback of read_chat
//  in: user — chat_turns_t; m — message
// out: none
//------------------------------------------------------------
void chat_turn(void * user, const qml_message_t * m)
{
    QML_PTR_CAST(chat_turns_t *, user)->v.push_back({ m->turn, m->role, m->text });
}

// a stored message without its call markup, reasoning and image marks (server/qml_server_control.inc)
std::string content_json(const qml_server * s, const qml_principal_t & who, const std::string & text, std::string * plain);
std::vector<std::pair<std::string, std::string>> calls_of(const qml_server * s, const std::string & text, std::string * content);
void stored_reasoning(const qml_server * s, std::string & text, std::string & reasoning);

const int64_t k_chat_pages = 20;            // pages of messages read on each side for one user message's whole run
const int64_t k_chat_turns = 100;           // turns of one qml__read_chat call at most (its text in parts of k_att_text_model)

//------------------------------------------------------------
//Func : read_chat
//the server's tool qml__read_chat (RIG per chat): the stored text of turns of one of the user's chats, at the place a
//row of qml__search_chats names. The same rows as the search reaches: the asking session's tenant, user and agent; not
//with retrieval off for the tenant, not a session with the encryption option
//  in: s; c — chat (res.id is the asking session, q0.who the caller); args — {"chat", "turn", "last_turn", "offset"}
//  in: text (out); is_error (out)
// out: QML_OK (text / is_error set)
//------------------------------------------------------------
qml_status_t read_chat(qml_server * s, chat_t * c, const std::string & args, std::string * text, bool * is_error)
{
    *is_error = true;
    qml_json_t j;
    const bool ok = qml_json_parse(args.data(), args.size(), &j, nullptr);
    const auto num = [&](const char * key, int64_t dflt) {
        const qml_json_t * v = j.get(key);
        // a number, or its digits as a string (some models quote every argument)
        if (v && v->kind == qml_json_t::STR && !v->str.empty() && v->str.size() < 16 && v->str.find_first_not_of("0123456789") == std::string::npos)
            return QML_CAST(int64_t, atoll(v->str.c_str()));
        return v && v->kind == qml_json_t::NUM && v->num >= 0 && v->num < 1e15 ? QML_CAST(int64_t, v->num) : dflt;
    };
    const qml_json_t * cv = ok ? j.get("chat") : nullptr;
    const int64_t first = ok ? num("turn", 0) : 0;
    if (!cv || cv->kind != qml_json_t::STR || cv->str.empty() || first < 1)
    {
        *text = "chat and turn required, as a row of qml__search_chats shows them: [chat ID turn N]";
        return QML_OK;
    }
    const int64_t asked_last = num("last_turn", 0);
    const int64_t last = std::min(asked_last ? std::max(asked_last, first) : first + k_chat_turns - 1, first + k_chat_turns - 1);
    const qml_principal_t & who = c->q0.who;
    qml_identity_t own, id;
    {
        std::lock_guard<std::mutex> lk(c->mu);
        own = c->res.id;
    }
    qml_session_meta_t meta;
    qml_tenant_policy_t pol;
    qml_store_t * st = qml_engine_store(s->e);
    if (qml_identity_set(&id, own.tenant_id, own.user_id, own.agent_id, cv->str.c_str()) != QML_OK ||
        qml_engine_session_info(s->e, &who, &id, &meta) != QML_OK || meta.encrypted ||
        (st->ops->tenant_get(st, own.tenant_id, &pol) == QML_OK && !pol.retrieval_enabled))
    {
        *text = "no chat " + cv->str + " to read";
        return QML_OK;
    }
    // the page after the last message a turn below the first can have; a session imported with its archive numbered apart
    // has ids "at" / "lt"
    chat_turns_t got;
    qml_message_page_t pg;
    qml_status_t r = QML_OK;
    int64_t repeats = 0, run_next = 0;
    bool run = false;                           // got holds one user message's whole run
    for (const char * part : { "", "a", "l" })
    {
        const std::string after = part + ("t" + std::to_string(first - 1)) + ".1000000";
        got.v.clear();
        r = qml_engine_messages(s->e, &who, &id, nullptr, after.c_str(), 2 * QML_CAST(uint32_t, k_chat_turns), chat_turn, &got, &pg);
        if (r != QML_OK || got.v.empty())
            continue;
        // one message sent again and again (a long text stored in pieces) is read as a whole: the messages around the
        // asked turn that follow the same user message; a range (last_turn) reaches to both ends of the texts it cuts.
        // An exchange of its own stays as it is
        std::string same;
        bool named = false;
        std::vector<chat_turns_t::msg_t> front;
        const auto is_user = [](const chat_turns_t::msg_t & m) { return m.role == QML_TURN_USER; };
        if (is_user(got.v.front()))
        {
            same = got.v.front().text;
            named = true;
        }
        bool more = true;
        for (int64_t b = got.v.front().turn, n = 0; more && b > 1 && n < k_chat_pages; n++)
        {
            chat_turns_t old;
            qml_message_page_t op;
            const int64_t lo = std::max<int64_t>(b - k_chat_turns, 1);
            const std::string at = part + ("t" + std::to_string(lo - 1)) + ".1000000";
            if (qml_engine_messages(s->e, &who, &id, nullptr, at.c_str(), 2 * QML_CAST(uint32_t, k_chat_turns), chat_turn, &old, &op) != QML_OK)
                break;
            if (old.v.empty() || old.v.back().turn < b - 1)      // more messages than one page holds: not read across a gap
                break;
            while (!old.v.empty() && old.v.back().turn >= b)
                old.v.pop_back();
            size_t keep = old.v.size();
            for (size_t i = old.v.size(); more && i-- > 0;)
            {
                if (!is_user(old.v[i]))
                    continue;
                if (named && old.v[i].text != same)
                    more = false;
                else
                {
                    same = old.v[i].text;
                    named = true;
                    keep = i;
                    repeats++;
                }
            }
            front.insert(front.begin(), old.v.begin() + QML_CAST(ptrdiff_t, keep), old.v.end());
            more = more && keep < old.v.size();
            b = keep < old.v.size() ? old.v[keep].turn : lo;
        }
        const size_t shown = got.v.size();
        std::string tail = same;                // the user message the last asked turn follows
        for (const chat_turns_t::msg_t & m : got.v)
            if (asked_last && m.turn <= last && is_user(m))
                tail = m.text;
        for (int64_t n = 0; named && n < k_chat_pages; n++)
        {
            size_t i = 0;
            while (i < got.v.size() && (!is_user(got.v[i]) || got.v[i].text == tail || (asked_last && got.v[i].turn <= last)))
                i++;
            if (i < got.v.size())
            {
                run_next = got.v[i].turn;
                got.v.resize(i);
                break;
            }
            chat_turns_t on;
            const std::string at = part + ("t" + std::to_string(got.v.back().turn)) + ".1000000";
            if (qml_engine_messages(s->e, &who, &id, nullptr, at.c_str(), 2 * QML_CAST(uint32_t, k_chat_turns), chat_turn, &on, &pg) != QML_OK || on.v.empty())
                break;
            got.v.insert(got.v.end(), on.v.begin(), on.v.end());
        }
        const std::string * before = &same;
        for (size_t i = 0; i < got.v.size(); i++)
            if (is_user(got.v[i]))
            {
                repeats += i && got.v[i].text == *before;
                before = &got.v[i].text;
            }
        // the question of an asked answer is no repetition
        run = repeats > (is_user(got.v.front()) ? 0 : 1);
        if (run)
            got.v.insert(got.v.begin(), front.begin(), front.end());
        else
            run_next = 0;
        if (!run && got.v.size() < shown)       // cut at the next question above: read on as far as one result holds
        {
            got.v.clear();
            r = qml_engine_messages(s->e, &who, &id, nullptr, after.c_str(), 2 * QML_CAST(uint32_t, k_chat_turns), chat_turn, &got, &pg);
        }
        break;
    }
    static const char * const names[] = { "", "system", "user", "assistant", "tool", "user" };
    std::string t;
    int64_t from = 0, to = 0, next = 0;
    const std::string * asked = nullptr;        // the last user message shown
    size_t asked_at = 0;                        // where the asked turn stands in t
    for (const chat_turns_t::msg_t & m : got.v)
    {
        if (m.turn > last && !run)
            break;
        std::string body = m.text, reasoning, plain;
        std::vector<std::pair<std::string, std::string>> calls;
        if (m.role == QML_TURN_ASSISTANT)
        {
            calls = calls_of(s, m.text, &body);
            stored_reasoning(s, body, reasoning);
        }
        content_json(s, who, body, &plain);
        const bool again = m.role == QML_TURN_USER && asked && *asked == m.text;      // the same message again: shown once
        if (m.role == QML_TURN_USER)
            asked = &m.text;
        std::string row = again ? std::string() : "[turn " + std::to_string(m.turn) + "] " + (m.role < 6 ? names[m.role] : "") + ": " + plain + "\n";
        for (const auto & call : calls)
            row += "called " + call.first + " " + call.second + "\n";
        // without last_turn: as many whole turns as one result holds (fewer calls to read on)
        if (!asked_last && !run && from && t.size() + row.size() > k_att_text_model)
        {
            next = m.turn;
            break;
        }
        if (m.turn <= first)
            asked_at = t.size();
        t += row;
        from = from ? from : m.turn;
        to = m.turn;
    }
    if (r != QML_OK || t.empty())
    {
        *text = "no turn " + std::to_string(first) + " in chat " + cv->str +
                (r == QML_OK ? " (its last turn is " + std::to_string(pg.last_turn) + ")" : std::string());
        return QML_OK;
    }
    // long texts in parts, as qml__read_attachment
    // a run without an offset: the part that holds the asked turn
    size_t off = std::min(t.size(), QML_CAST(size_t, num("offset", run ? QML_CAST(int64_t, asked_at / k_att_text_model * k_att_text_model) : 0)));
    while (off < t.size() && (QML_CAST(unsigned char, t[off]) & 0xC0) == 0x80)
        off++;
    const std::string piece = qml_utf8_cut(t.substr(off), k_att_text_model);   // a chat is read in several calls: small parts
    *is_error = false;
    *text = "[chat " + cv->str + ", turns " + std::to_string(from) + " to " + std::to_string(to) + "; its last turn is " +
            std::to_string(pg.last_turn) +
            (run ? asked_last ? "; whole texts, from the start of the first to the end of the last" : "; one user message and all that follows it" : "") +
            "]\n" + piece;
    if (off + piece.size() < t.size())
        *text += "\n[bytes " + std::to_string(off) + " to " + std::to_string(off + piece.size()) + " of " + std::to_string(t.size()) +
                 "; the rest: call qml__read_chat again with offset " + std::to_string(off + piece.size()) + "]";
    else if (off && run)
        *text += "\n[bytes " + std::to_string(off) + " to " + std::to_string(t.size()) + " of " + std::to_string(t.size()) + "; offset 0 is the start]";
    if (off + piece.size() >= t.size() && (next || run_next))
        *text += "\n[goes on at turn " + std::to_string(next ? next : run_next) + "]";
    return QML_OK;
}

//------------------------------------------------------------
//Func : tool_files
//files a server tool returned (an image it made, a document's blob) kept as the caller's attachments of the chat: each
//one's marker and download path follow the tool's text, and outputs lists them (qml.outputs, or the direct call's reply)
//  in: s; who — the caller; chat_id — the app's chat ("" = none); files — the tool result's files; text (in/out) — the
//      result the model reads; outputs (in/out) — JSON objects {"id", "name", "mime", "bytes", "url"}, comma-separated;
//      pictures (out, optional) — the attachment ids of the kept PNG / JPEG pictures
// out: none (a file that could not be kept is named in text)
//------------------------------------------------------------
void tool_files(qml_server * s, const qml_principal_t & who, const std::string & chat_id, const std::vector<qml_mcp_file_t> & files,
                std::string * text, std::string * outputs, std::vector<std::string> * pictures = nullptr)
{
    qml_attach_t * att = qml_engine_attachments(s->e);
    for (const qml_mcp_file_t & f : files)
    {
        std::string data;
        qml_attach_meta_t am;
        if (!f.data.empty())
            data = f.data;                                     // a kind-http tool's bytes as they came
        if (!att || (f.data.empty() && !b64_decode(f.b64, &data)) || data.empty() ||
            qml_attach_put(att, &who, chat_id, f.name, f.mime, data.data(), data.size(), &am) != QML_OK)
        {
            *text += "\n[file " + f.name + " could not be kept]";
            continue;
        }
        char sz[32];
        snprintf(sz, sizeof sz, am.bytes >= (1u << 20) ? "%.1f MB" : "%.0f KB",
                 am.bytes >= (1u << 20) ? QML_CAST(double, am.bytes) / 1048576.0 : std::max(1.0, QML_CAST(double, am.bytes) / 1024.0));
        const std::string url = "/v1/qml/attachments/" + am.id + "/content";
        // not the attachment marker ("[attachment FILE-n: ..."): that one offers qml__read_attachment for the file
        *text += "\n[made " + qml_attach_label(am) + ": " + am.name + ", " + am.mime + ", " + sz + "] the user downloads it from " + url;
        std::string o = "{\"id\":";
        qml_json_escape(o, am.id.data(), am.id.size());
        o += ",\"name\":";
        qml_json_escape(o, am.name.data(), am.name.size());
        o += ",\"mime\":";
        qml_json_escape(o, am.mime.data(), am.mime.size());
        o += ",\"bytes\":" + std::to_string(am.bytes) + ",\"url\":";
        qml_json_escape(o, url.data(), url.size());
        *outputs += (outputs->empty() ? "" : ",") + o + "}";
        if (pictures && (am.mime == "image/png" || am.mime == "image/jpeg"))
            pictures->push_back(am.id);
    }
}

//------------------------------------------------------------
//Type : k_image_tool — image__create of qml_serve --image-gen (tools/mcp/image.py's definition: the same arguments and answer)
//------------------------------------------------------------
const char k_image_tool[] =
    "{\"name\":\"create\",\"description\":\"Make a picture (photo, illustration, scene, icon-style figure) from a text description. Write the "
    "prompt in English and concretely: the objects and their places, the style the user asked for, background and colors, and any words only "
    "as short English labels in quotes. Not for diagrams with many words, boxes and arrows: use slide__create or diagram__create. The server "
    "keeps the image and gives the user its link.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"prompt\":{\"type\":\"string\","
    "\"description\":\"in English, concrete: the objects and where they are (left / center / right), the style the user asked for (or, when "
    "none was asked, one that fits the purpose), background, colors; words to show in the picture only as short English labels in quotes\"},"
    "\"width\":{\"type\":\"integer\",\"description\":\"pixels, a multiple of 64 from 512 to 1536 (default 1024)\"},\"height\":{\"type\":"
    "\"integer\",\"description\":\"pixels, a multiple of 64 from 512 to 1536 (default 1024)\"}},\"required\":[\"prompt\"],"
    "\"additionalProperties\":false},\"annotations\":{\"readOnlyHint\":false,\"openWorldHint\":false,\"idempotentHint\":false}}";

//------------------------------------------------------------
//Func : image_create
//image__create on the model's generation layers (qml_engine_gen_image): the PNG as a file of the result named from the
//description's first English words and the time (as tools/mcp/image.py's _png_part)
//  in: s; args; text (out); is_error (out); err (out); files (out)
// out: QML_OK (text / is_error set), or the generation's failure
//------------------------------------------------------------
qml_status_t image_create(qml_server * s, const std::string & args, std::string * text, bool * is_error, std::string * err,
                          std::vector<qml_mcp_file_t> * files)
{
    qml_json_t a;
    const qml_json_t * pr = qml_json_parse(args.data(), args.size(), &a, nullptr) ? a.get("prompt") : nullptr;
    if (!pr || pr->kind != qml_json_t::STR || pr->str.find_first_not_of(" \t\r\n") == std::string::npos)
    {
        *text = "prompt required", *is_error = true;
        return QML_OK;
    }
    uint32_t side[2] = { 1024, 1024 };
    const char * key[2] = { "width", "height" };
    for (int k = 0; k < 2; k++)
        if (const qml_json_t * v = a.get(key[k]))
        {
            if (v->kind != qml_json_t::NUM || v->num < 512 || v->num > 1536 || QML_CAST(int64_t, v->num) % 64)
            {
                *text = std::string(key[k]) + ": a multiple of 64 from 512 to 1536", *is_error = true;
                return QML_OK;
            }
            side[k] = QML_CAST(uint32_t, v->num);
        }
    std::string prompt = pr->str.substr(0, 2000);
    while (!prompt.empty() && (QML_CAST(unsigned char, prompt.back()) & 0xC0) == 0x80)
        prompt.pop_back();                                     // not cut inside a UTF-8 sequence
    std::random_device rd;
    const uint64_t seed = rd() & 0x7FFFFFFFu;
    uint8_t * rgb = nullptr;
    const qml_status_t r = qml_engine_gen_image(s->e, prompt.c_str(), side[0], side[1], seed, &rgb);
    if (r != QML_OK)
    {
        *err = qml_last_error_detail();
        return r;
    }
    const std::string png = qml_png_encode(rgb, side[0], side[1]);
    free(rgb);
    std::string name, w;
    for (size_t i = 0, words = 0; i <= prompt.size() && words < 6; i++)
    {
        const unsigned char c = i < prompt.size() ? QML_CAST(unsigned char, prompt[i]) : ' ';
        if (c < 128 && isalnum(c))
            w += QML_CAST(char, tolower(c));
        else if (!w.empty())
        {
            if (name.size() + w.size() > 40)
                break;
            name += (name.empty() ? "" : "-") + w, words++, w.clear();
        }
    }
    char tb[16];
    const time_t now = time(nullptr);
    struct tm lt;
    localtime_r(&now, &lt);
    strftime(tb, sizeof tb, "%H%M%S", &lt);
    files->push_back({ (name.empty() ? std::string("image") : name) + "-" + tb + ".png", "image/png", base64(QML_PTR_CAST(const uint8_t *, png.data()), png.size()), "" });
    *text = "made a " + std::to_string(side[0]) + "x" + std::to_string(side[1]) + " image (seed " + std::to_string(seed) + ")";
    return QML_OK;
}

//------------------------------------------------------------
//Func : run_builtin
//one call of a server's own tool (provider "qml")
//  in: s; c; name — exposed name (qml__...); args; text (out); is_error (out); err (out)
// out: QML_OK (text / is_error set)
//------------------------------------------------------------
qml_status_t run_builtin(qml_server * s, chat_t * c, const std::string & name, const std::string & args, std::string * text,
                         bool * is_error, std::string * err)
{
    if (name == "qml__search_chats")
        return search_chats(s, c, args, text, is_error, err);
    if (name == "qml__read_chat")
        return read_chat(s, c, args, text, is_error);
    return read_attachment(s, c, args, text, is_error, err);
}

//------------------------------------------------------------
//Func : collab_call
//  in: s; c; reply; text (out); is_err (out); err (out)
// out: QML_OK, or the tool call's failure
//------------------------------------------------------------
qml_status_t collab_call(qml_server * s, chat_t * c, const std::string & reply, std::string * text, bool * is_err, std::string * err)
{
    *is_err = true;
    qml_json_t j;
    qml_json_parse(reply.data(), reply.size(), &j, nullptr);
    const std::string tool = j.get("tool") ? j.get("tool")->str : "";
    qml_json_t args;
    if (const qml_json_t * a = j.get("args"))
        args = *a;
    if (args.kind != qml_json_t::OBJ)
    {
        args = qml_json_t();
        args.kind = qml_json_t::OBJ;
    }
    std::string data_arg = "values";
    for (const qml_collab_tool_t & t : c->cf_tools)
        if (t.name == tool)
            data_arg = t.data_arg;
    const qml_json_t * ref = j.get("data");
    qml_json_t v;
    std::string why;
    const qml_collab_ref_fn one = [&](const qml_json_t & x, qml_json_t * o, std::string * e) { return collab_data(s, c, x, o, e); };
    if (qml_collab_args(&args, one, &why) < 0)
    {
        *text = "args: " + why;
        return QML_OK;
    }
    const int got = qml_collab_data(ref, one, &v, &why);
    if (got < 0)
    {
        *text = "data: " + why;
        return QML_OK;
    }
    if (got > 0)
    {
        bool set = false;
        for (auto & m : args.obj)
            if (m.first == data_arg)
                m.second = v, set = true;
        if (!set)
            args.obj.emplace_back(data_arg, v);
    }
    const std::string a = qml_json_dump(args);
    auto ex = c->exposed.find(tool);
    const qml_status_t r = ex != c->exposed.end() && ex->second.builtin ? run_builtin(s, c, tool, a, text, is_err, err)
                                                                       : qml_mcp_call(s->mcp, tool, a, text, is_err, err, nullptr,
                                                                                      [c] { return c->gone.load() || c->aborted.load(); });
    if (r == QML_OK && *is_err && (!ref || ref->kind == qml_json_t::NUL))
    {
        // a tool that got no data: say where the agent's data is
        std::vector<std::string> names;
        if (qml_ss_store_t * rs = qml_engine_shared_sessions(s->e))
            qml_ss_value_names(rs, &c->q0.who, c->shared_session_id, &names);
        std::string ins;
        for (const std::string & n : names)
            if (n.compare(0, 6, "input.") == 0)
                ins += (ins.empty() ? "" : ", ") + n.substr(6);
        *text += "\n(Point to the data with \"data\", e.g. {\"source\": \"inputs\", \"name\": \"" + (ins.empty() ? std::string("N") : ins.substr(0, ins.find(','))) +
                 "\"} or {\"source\": \"records\", \"field\": F}; your inputs: " + (ins.empty() ? std::string("none") : ins) + ".)";
    }
    if (r != QML_OK || *is_err)
        return r;
    if (const qml_json_t * sv = j.get("save_as"))
        if (sv->kind == qml_json_t::STR && !sv->str.empty())
        {
            // a result {"ok", "result"} is saved as its result, any other as it is
            qml_json_t res;
            std::string val = *text;
            if (qml_json_parse(text->data(), text->size(), &res, nullptr))
                val = res.get("result") ? qml_json_dump(*res.get("result")) : qml_json_dump(res);
            else
            {
                val.clear();
                qml_json_escape(val, text->data(), text->size());
            }
            qml_ss_store_t * rs = qml_engine_shared_sessions(s->e);
            if (rs && qml_ss_value_put(rs, &c->q0.who, c->shared_session_id, "store." + sv->str, val) == QML_OK)
                *text += "\n(saved as \"" + sv->str + "\")";
            else
                *text += "\n(not saved: " + std::string(qml_last_error_detail()) + ")";
        }
    return QML_OK;
}

//------------------------------------------------------------
//Func : collab_formats_load
//  in: s; tenant; doc (out) — the tenant's formats document {"formats": [...]} (empty list when none)
// out: QML_OK, store errors
//------------------------------------------------------------
qml_status_t collab_formats_load(qml_server * s, const std::string & tenant, qml_json_t * doc)
{
    qml_store_t * st = qml_engine_store(s->e);
    *doc = qml_json_t();
    char * text = nullptr;
    const qml_status_t r = st->ops->tenant_doc_get ? st->ops->tenant_doc_get(st, tenant.c_str(), "collab_formats", &text) : QML_ERR_NOT_FOUND;
    if (r == QML_OK && text && qml_json_parse(text, strlen(text), doc, nullptr) && doc->get("formats") &&
        doc->get("formats")->kind == qml_json_t::ARR)
    {
        free(text);
        return QML_OK;
    }
    free(text);
    qml_json_parse("{\"formats\":[]}", 14, doc, nullptr);
    return r == QML_OK || QML_STATUS_CODE(r) == QML_E_NOT_FOUND ? QML_OK : r;
}

//------------------------------------------------------------
//Func : collab_format_find
//  in: s; tenant; id; f (out)
// out: true when the tenant has the format
//------------------------------------------------------------
bool collab_format_find(qml_server * s, const std::string & tenant, const std::string & id, qml_collab_format_t * f)
{
    qml_json_t doc;
    if (collab_formats_load(s, tenant, &doc) != QML_OK)
        return false;
    std::string err;
    for (const qml_json_t & x : doc.get("formats")->arr)
        if (x.get("id") && x.get("id")->str == id)
            return qml_collab_format_parse(x, f, &err);
    return false;
}

//------------------------------------------------------------
//Func : collab_tool_defs
//the tools of a format as the agents see them: an MCP tool of this server, or the server's own qml__read_attachment
//  in: s; f; out (out); missing (out) — names this server does not have
// out: none
//------------------------------------------------------------
void collab_tool_defs(qml_server * s, const qml_collab_format_t & f, std::vector<qml_collab_tool_t> * out, std::vector<std::string> * missing)
{
    out->clear();
    for (const auto & t : f.tools)
    {
        qml_collab_tool_t d;
        d.name = t.first;
        d.data_arg = t.second;
        bool found = false;
        if (t.first == "qml__read_attachment")
        {
            d.description = "Read the text of a file attached to this chat (documents; images and scanned PDFs by OCR).";
            const char * sc = "{\"type\":\"object\",\"properties\":{\"id\":{\"type\":\"string\"}},\"required\":[\"id\"],\"additionalProperties\":false}";
            qml_json_parse(sc, strlen(sc), &d.schema, nullptr);
            found = true;
        }
        else if (s->mcp)
            for (const qml_mcp_tool_t & m : qml_mcp_catalog(s->mcp))
                if (m.exposed == t.first)
                {
                    d.description = m.description;
                    d.schema = m.schema;
                    found = true;
                }
        if (found)
            out->push_back(d);
        else if (missing)
            missing->push_back(t.first);
    }
}

//------------------------------------------------------------
//Func : collab_setup
//a chat request in an agents shared session with a collaboration format: the tools allowed, the inputs kept, the
//start text of a new session, the reply grammar
//  in: s; j — body; who; c; q; code (out) — HTTP status on failure
// out: "" or the reason the request is refused
//------------------------------------------------------------
std::string collab_setup(qml_server * s, const qml_json_t & j, const qml_principal_t & who, chat_t * c, qml_request_t & q, int * code)
{
    *code = 400;
    qml_ss_store_t * rs = qml_engine_shared_sessions(s->e);
    qml_ss_info_t info;
    if (!rs || qml_ss_get(rs, &who, c->shared_session_id, &info, nullptr) != QML_OK || info.format_id.empty() || info.kind != QML_SS_AGENTS)
        return "";
    if (!collab_format_find(s, info.tenant, info.format_id, &c->cf))
        return *code = 409, "the shared session's collaboration format " + info.format_id + " does not exist";
    if (c->stream)
        return "a shared session with a collaboration format answers whole (stream: false)";
    if (!c->grammar.empty())
        return "a shared session with a collaboration format decides the reply format (no response_format / json_schema / grammar)";
    if (c->tools_on || !c->exposed.empty())
        return "a shared session with a collaboration format decides the tools (no tools / server_tools)";
    std::vector<std::string> missing;
    std::vector<qml_collab_tool_t> defs;
    collab_tool_defs(s, c->cf, &defs, &missing);
    if (!missing.empty())
        return *code = 409, "collaboration format " + c->cf.id + ": tool " + missing[0] + " is not on this server (--mcp-config)";
    for (const qml_collab_tool_t & d : defs)
    {
        chat_t::exposed_t x;
        x.server = true;
        x.builtin = d.name == "qml__read_attachment";
        if (x.builtin)
        {
            x.meta.provider = "qml";
            x.meta.name = "read_attachment";
        }
        else
            for (const qml_mcp_tool_t & m : qml_mcp_catalog(s->mcp))
                if (m.exposed == d.name)
                {
                    x.meta = c->gate ? qml_tool_meta_of(*c->gate, m.provider, m.name) : qml_tool_meta_t();
                    x.meta.provider = m.provider;
                    x.meta.name = m.name;
                    // without a tenant tool policy only tools that read nothing outside and change nothing run
                    const qml_json_t * ro = m.annotations.get("readOnlyHint");
                    const qml_json_t * ow = m.annotations.get("openWorldHint");
                    if (!c->gate && !(ro && ro->b && !(ow && ow->b)))
                        return *code = 403, "tool " + d.name + " needs a tenant tool policy that allows it (it is not a closed read-only tool)";
                }
        if (c->gate)
        {
            x.decision = qml_tool_decide(*c->gate, c->role, c->agent, x.meta);
            if (x.decision != QML_TOOL_ALLOW)
                return *code = 403, "tool " + d.name + ": the tenant's tool policy does not allow it";
        }
        c->exposed[d.name] = x;
        c->cf_tools.push_back(d);
    }
    // the agent's inputs: {"name": value} kept as its own values of the shared session
    if (const qml_json_t * in = j.get("collab_inputs"))
    {
        if (in->kind != qml_json_t::OBJ)
            return "collab_inputs: an object {name: value}";
        for (const auto & m : in->obj)
            if (qml_ss_value_put(rs, &who, c->shared_session_id, "input." + m.first, qml_json_dump(m.second)) != QML_OK)
                return *code = http_code(QML_ERR_INVALID_ARG), "collab_inputs " + m.first + ": " + qml_last_error_detail();
    }
    c->cf_key.clear();
    for (char ch : info.tag)
        c->cf_key.push_back(QML_CAST(char, tolower(QML_CAST(unsigned char, ch))));
    c->cf_recorded = qml_ss_has_record(rs, &who, c->shared_session_id, c->shared_kind);
    if (!q.id.session_id[0])
    {
        // a new session starts with the format's rules (after the client's own system text)
        std::vector<std::string> names, inputs;
        qml_ss_value_names(rs, &who, c->shared_session_id, &names);
        for (const std::string & n : names)
            if (n.compare(0, 6, "input.") == 0)
                inputs.push_back(n.substr(6));
        const std::string intro = qml_collab_intro(c->cf, c->cf_tools, c->cf_key, inputs);
        c->system_text = q.system_text ? std::string(q.system_text) + "\n\n" + intro : intro;
        q.system_text = c->system_text.c_str();
    }
    const std::string err = collab_grammar(c, !c->cf_tools.empty() && c->cf.max_steps > 1);
    if (!err.empty())
        return *code = 500, err;
    q.grammar = c->grammar.c_str();
    c->trigger = c->fam == FAM_THINK ? c->r_close : c->fam == FAM_HARMONY ? "<|channel|>final<|message|>" : "";
    q.grammar_trigger = c->trigger.empty() ? nullptr : c->trigger.c_str();
    c->collab = true;
    return "";
}

//------------------------------------------------------------
//Func : own_pictures_in
//the caller's own picture files named in a call to a tool server of this server's configuration go to it as data: URLs:
//a tool server reads no file of the engine and fetches nothing, so a document or slide could not show a picture the
//user attached or image__create made. Each link ".../v1/qml/attachments/ID/content" (ID an id or a label FILE-n as
//qml__read_attachment takes it; whatever the model wrote before the path: a host, "sandbox:") of a PNG / JPEG / WebP /
//GIF file the caller may read becomes data:MIME;base64,BYTES;
//an MP3 or WAV file goes the same way when the link is the whole string of an argument (a link to a sound inside a text stays a link);
//links of other files, of files the caller may not read, and past the size caps stay as they were (the tool refuses them)
//  in: s; who — the caller; args — the call's arguments (JSON object text)
// out: args with the pictures put in
//------------------------------------------------------------
std::string own_pictures_in(qml_server * s, const qml_principal_t & who, const std::string & args)
{
    static const std::string path = "/v1/qml/attachments/", tail = "/content";
    static const std::string stop = "\"'()<>[] \t\r\n\\";       // ends a link inside a JSON string, markdown or HTML
    const size_t k_one = 8u << 20, k_all = 16u << 20;           // bytes of one picture, of all pictures of a call
    qml_attach_t * att = qml_engine_attachments(s->e);
    if (!att || args.find(path) == std::string::npos)
        return args;
    std::string out;
    size_t at = 0, used = 0;
    for (size_t p = args.find(path); p != std::string::npos; p = args.find(path, p + path.size()))
    {
        size_t id_end = p + path.size();
        while (id_end < args.size() && (isalnum(QML_CAST(unsigned char, args[id_end])) || args[id_end] == '_' || args[id_end] == '-'))
            id_end++;
        if (id_end == p + path.size() || args.compare(id_end, tail.size(), tail) != 0)
            continue;
        size_t b = p;                                            // the link's start: what the model wrote before the path
        while (b > at && stop.find(args[b - 1]) == std::string::npos)
            b--;
        size_t e = id_end + tail.size();                         // and after it (a query)
        while (e < args.size() && stop.find(args[e]) == std::string::npos)
            e++;
        qml_attach_meta_t m;
        std::string data;
        std::string id;
        if (qml_attach_resolve(att, &who, args.substr(p + path.size(), id_end - p - path.size()), &id) != QML_OK ||
            qml_attach_get(att, &who, id, &m, nullptr) != QML_OK ||
            !((m.mime == "image/png" || m.mime == "image/jpeg" || m.mime == "image/webp" || m.mime == "image/gif") ? m.bytes <= k_one
              : (m.mime == "audio/mpeg" || m.mime == "audio/wav" || m.mime == "audio/x-wav") && b > 0 && args[b - 1] == '"' && e < args.size() && args[e] == '"') ||
            used + m.bytes > k_all || qml_attach_get(att, &who, id, &m, &data) != QML_OK)
            continue;
        used += data.size();
        out.append(args, at, b - at);
        out += "data:" + m.mime + ";base64," + base64(QML_PTR_CAST(const uint8_t *, data.data()), data.size());
        at = e;
    }
    if (out.empty())
        return args;
    out.append(args, at, std::string::npos);
    return out;
}

//------------------------------------------------------------
//Func : run_round
//tool worker: runs a round's calls on their MCP servers, then the session continues with the
//results as its next turn (same slot: the conversation's KV is not computed again)
//  in: s — server; c — chat in a tool round
// out: none (the chat ends through on_done as usual)
//------------------------------------------------------------
void run_round(qml_server * s, chat_t * c)
{
    qml_tool_gate_t * g = qml_engine_tool_gate(s->e);
    uint64_t session;
    {
        std::lock_guard<std::mutex> lk(c->mu);
        session = c->res.id.hash;
    }
    std::vector<smsg_t> results;
    std::string runs;
    // --tool-images on a --vision model: the pictures of this round's results go to the next round as images
    const bool see = s->p.tool_images && s->p.vision_path[0] && s->media.image && !c->collab;
    std::vector<std::string> pictures;
    for (const auto & call : c->run_calls)
    {
        if (c->gone.load() || c->aborted.load() || s->stopping.load())
            break;
        {
            std::lock_guard<std::mutex> lk(c->mu);
            c->tool_now = call.first;                           // chat_wait names it
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::string text, err;
        bool is_err = false;
        auto ex = c->exposed.find(call.first);
        auto refused = c->call_errors.find(call.first + "\n" + call.second);
        const std::string key = call.first + "\n" + call.second;
        const bool again = !c->collab && std::find(c->ran_calls.begin(), c->ran_calls.end(), key) != c->ran_calls.end();
        if (refused != c->call_errors.end())
            text = "tool call refused: " + refused->second +
                   (refused->second.compare(0, 11, "call budget") == 0 ? std::string() : " (see the tool's parameters)"),
            is_err = true;   // not run
        else if (again)
        {
            // the same call (name and arguments) ran in this request already: not run again; the model answers from
            // what it has (Llama-3.1-8B and Llama-3.3-70B called web__search for a greeting round after round)
            text = "this tool call already ran in this request with the same arguments; its result is above. Do not call it "
                   "again: answer the user now from what you have.";
            is_err = true;
        }
        else
        {
            std::vector<qml_mcp_file_t> files;
            const qml_status_t r = c->collab ? collab_call(s, c, call.second, &text, &is_err, &err)
                                   : ex != c->exposed.end() && ex->second.builtin ? run_builtin(s, c, call.first, call.second, &text, &is_err, &err)
                                                                                  : qml_mcp_call(ex != c->exposed.end() && ex->second.via ? ex->second.via.get() : s->mcp,
                                                                                                 call.first,
                                                                                                 // pictures only to this server's own tool servers, not to a tenant's remote MCP
                                                                                                 ex != c->exposed.end() && ex->second.via ? call.second
                                                                                                                                          : own_pictures_in(s, c->owner, call.second),
                                                                                                 &text, &is_err, &err, &files,
                                                                                                 [c] { return c->gone.load() || c->aborted.load(); });   // an aborted request stops its tool
            if (r != QML_OK)
                text = "tool call failed: " + err, is_err = true;
            else if (is_err)
                text = "tool error: " + text;
            else if (!files.empty())
            {
                const size_t had = pictures.size();
                tool_files(s, c->owner, c->chat_id, files, &text, &c->outputs_note, see ? &pictures : nullptr);
                if (pictures.size() > had)
                    text += "\n[what was made, shown below as picture" + std::string(pictures.size() - had > 1 ? "s" : "") +
                            ": check that it is what the user asked for and looks right; if not, call again with the problems fixed]";
                for (size_t k = had; k < pictures.size(); k++)
                    text += "\x1e" + std::to_string(k) + "\x1f";
            }
            c->ran_calls.push_back(key);
        }
        if (!c->collab && c->rounds >= s->p.tool_rounds)
            text += "\n\n(note from the server: this was the last tool round of this request; no more tool calls are possible. "
                    "Answer the user now with the results you have.)";
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        smsg_t m;
        m.role = QML_TURN_TOOL;
        m.name = call.first;
        m.text = text;
        results.push_back(m);
        char t[96];
        snprintf(t, sizeof t, ",\"ms\":%.1f,\"error\":%s}", ms, is_err ? "true" : "false");
        runs += std::string(runs.empty() ? "" : ",") + "{\"round\":" + std::to_string(c->rounds) + ",\"name\":";
        qml_json_escape(runs, call.first.data(), call.first.size());
        runs += std::string(",\"kind\":\"") + (c->collab ? "collab" : ex != c->exposed.end() && ex->second.builtin ? "builtin" : "mcp") + "\"";
        if (c->collab)
        {
            // collaboration format: the agent's step (tool, args, data reference, save_as) and the result's start
            qml_json_t step;
            if (qml_json_parse(call.second.data(), call.second.size(), &step, nullptr))
            {
                std::string st = "{";
                for (const auto & m_in : step.obj)
                    if (m_in.first != "reasoning" && m_in.first != "action")
                    {
                        st += st.size() > 1 ? "," : "";
                        qml_json_escape(st, m_in.first.data(), m_in.first.size());
                        st += ":" + qml_json_dump(m_in.second);
                    }
                runs += ",\"step\":" + st + "}";
            }
            const std::string head = qml_utf8_cut(text, 300);
            runs += ",\"result\":";
            qml_json_escape(runs, head.data(), head.size());
        }
        runs += t;
        auto it = c->exposed.find(call.first);
        if (g && it != c->exposed.end())
            qml_tool_gate_result(g, session, it->second.meta);    // a sensitive result taints the session
    }
    {
        std::lock_guard<std::mutex> lk(c->mu);
        c->tool_now.clear();
        c->t_tok_us.store(0);                                   // --stall-ms counts again from the next round's first token
                                                                // (its slot wait and prompt are not a stall)
        c->runs_note += std::string(c->runs_note.empty() || runs.empty() ? "" : ",") + runs;
        if (c->gone.load() || c->aborted.load() || s->stopping.load() || results.size() < c->run_calls.size())
        {
            // the round's results are not used and the turn ends at its calls: the cause in the log
            qml_log(QML_LOG_INFO, "server", "request chatcmpl-%llu session %s: tool round %u ended before its results were used (%s; %zu of %zu calls ran)",
                    QML_CAST(unsigned long long, c->req_id0), c->res.id.session_id, c->rounds,
                    c->gone.load() ? "the client left" : c->aborted.load() ? "stopped by abort" : s->stopping.load() ? "server stopping" : "calls not run",
                    results.size(), c->run_calls.size());
            c->res.finish = QML_FINISH_CANCELLED;
            c->done = true;
        }
        else
        {
            if (c->stream)
                c->out += chunk_json(c, "{}", nullptr, ",\"qml\":{\"tool_runs\":[" + runs + "]}");
            // the next answer is read from the start (reasoning split, call parsing)
            c->raw_all.clear();
            c->said_before = c->said;
            c->msg_text = c->msg_next = false;
            c->sstate = c->fam == FAM_THINK && (c->think >= 0 && qml_engine_think_vars(s->e) ? qml_engine_think_open(s->e, c->think) != 0
                                                                                                : s->gen_think && !c->no_think) ? SS_THINK : 0;
            c->sbuf.clear();
            c->chan.clear();
            c->hdr.clear();
            c->strip_lead = false;
            c->run_results.swap(results);
            engine_msgs(c, c->run_results, c->run_msgs);
            c->round_images.swap(pictures);
            c->round_image_ids.clear();
            for (const std::string & id : c->round_images)
                c->round_image_ids.push_back(id.c_str());
            qml_request_t q = c->q0;
            q.id = c->res.id;                                      // the session the answer came from
            q.conv = 0;
            q.conv_key = 0;
            q.history = nullptr;
            q.n_history = 0;
            q.user_text = nullptr;
            q.system_text = nullptr;
            q.new_tokens = nullptr;
            q.n_new_tokens = 0;
            q.images = c->round_image_ids.empty() ? nullptr : c->round_image_ids.data();   // --tool-images
            q.n_images = QML_CAST(uint32_t, c->round_image_ids.size());
            q.turns = c->run_msgs.data();
            q.n_turns = c->run_msgs.size();
            q.grammar = nullptr;                                   // a forced call applied to the first answer only
            q.grammar_trigger = nullptr;
            if (c->collab)
            {
                // the next reply: the format again (no tool branch after a repeated step or at the last step)
                if (collab_grammar(c, c->cf_repeats < 1 && c->rounds + 1 < c->cf.max_steps).empty())
                {
                    q.grammar = c->grammar.c_str();
                    q.grammar_trigger = c->trigger.empty() ? nullptr : c->trigger.c_str();
                }
            }
            else if (c->rounds >= s->p.tool_rounds)
            {
                // the last round's results are in: the reply must be an answer, not another call (Llama-3.3-70B and
                // Llama-3.1-8B called web__search for a greeting round after round and the request ended with an empty
                // answer). A JSON call opens with "{", a tagged one with "<": the reply may not start with either.
                // A model that writes its calls in tags may start with "{": the user may have asked for a JSON answer
                const bool tagged = c->tkind == QML_TMPL_CHATML || c->tkind == QML_TMPL_JINJA;
                c->grammar = tagged ? "root ::= [^<] .*\n" : "root ::= [^{<] .*\n";
                q.grammar = c->grammar.c_str();
                // a reasoning model's reply opens its reasoning block first ("<think>", which the grammar refused: the
                // answer came as reasoning without the block, "Quel est le ton de la réponse? ...", until the context
                // was full; RTX 4090 Qwen4-35B-A3B): the grammar from the end of that block, as a first
                // answer's grammar (think_off drops it for an answer without reasoning)
                c->trigger = c->fam == FAM_THINK ? c->r_close : c->fam == FAM_HARMONY ? "<|channel|>final<|message|>" : "";
                q.grammar_trigger = c->trigger.empty() ? nullptr : c->trigger.c_str();
            }
            think_off(s, c, q);
            q.n_choices = 1;
            q.knowledge = nullptr;
            q.rig_off = 1;
            // agents shared session: the peers' records are put in for one turn only, so every step gets them again
            q.shared_session_id = c->collab ? c->shared_session_id.c_str() : nullptr;
            q.shared_kind = c->collab && !c->shared_kind.empty() ? c->shared_kind.c_str() : nullptr;
            q.conv = 0;
            if (c->q0.conv)
            {
                // a client that sends the whole conversation holds its question and the final answer:
                // the session's hash becomes that, so its next request finds the session again
                uint64_t k = c->q0.conv_key;
                for (size_t t = 0; t < c->q0.n_turns; t++)
                    k = qml_conv_hash(k, c->q0.turns[t].role, c->q0.turns[t].text, strlen(c->q0.turns[t].text));
                if (c->q0.user_text)
                {
                    const std::string u = img_key_text(c->q0.user_text, c->images);   // as the engine holds it
                    k = qml_conv_hash(k, QML_TURN_USER, u.data(), u.size());
                }
                q.conv = 1;
                q.conv_key = k;
                q.conv_answer_only = 1;
            }
            const qml_status_t r = qml_engine_submit_async(s->e, &q, &c->req_id, &c->sess);
            if (r != QML_OK)
            {
                c->res.status = r;
                c->done = true;
            }
        }
    }
    event_active(c->ev, EV_READ, 0);
}

//------------------------------------------------------------
//Func : tool_worker
//runs tool rounds queued by on_done until the server stops
//  in: s — server
// out: none
//------------------------------------------------------------
void tool_worker(qml_server * s)
{
    while (true)
    {
        chat_t * c;
        {
            std::unique_lock<std::mutex> lk(s->tw_mu);
            s->tw_cv.wait(lk, [&] { return s->tw_stop || !s->tw_queue.empty(); });
            if (s->tw_queue.empty())
                return;
            c = s->tw_queue.front();
            s->tw_queue.pop_front();
        }
        run_round(s, c);
    }
}

const uint32_t k_emb_per_tenant = 4;        // /v1/embeddings requests of one tenant computed at a time
const uint32_t k_emb_queue_per_tenant = 256; // ... and held (the others wait; more: 429). Clients send one request per
                                             // chunk at once (Open WebUI file indexing) and give up on any error
const size_t   k_emb_max_bytes = 8u << 20;  // input text of one /v1/embeddings request
