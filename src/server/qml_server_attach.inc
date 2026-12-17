// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// server/qml_server_attach.inc — attachments: text, index jobs, read_attachment.
// Part of server/qml_server.cpp (included inside its unnamed namespace; one translation unit).

//------------------------------------------------------------
//Func : att_text
//the text of an attachment, read once and kept with it: a document by text extraction (docx / pptx / xlsx / html /
//text; PDF through pdftotext), an image or a PDF without a text layer by the OCR tool server (an MCP server named
//"ocr", tools/mcp/ocr.py). Used by qml__read_attachment, the reference index of a file (RAG) and GET .../text
//  in: s; m — the attachment; data — its bytes (read when its text is not kept yet; "" allowed then); t (out)
//  in: why (out) — why there is no text; err (out) — tool error text; st (out) — a tool call failure
// out: true when t holds the text
//------------------------------------------------------------
bool att_text(qml_server * s, const qml_attach_meta_t & m, const std::string & data, std::string * t, std::string * why, std::string * err,
              qml_status_t * st)
{
    qml_attach_t * att = qml_engine_attachments(s->e);
    *st = QML_OK;
    if (qml_attach_text_get(att, m.id, t) == QML_OK)
        return true;
    t->clear();
    const bool image = m.mime.compare(0, 6, "image/") == 0;
    const bool pdf = m.mime == "application/pdf";
    if (!image)
    {
        std::string fmt;
        if (m.mime.compare(0, 5, "text/") == 0)
            *t = data;
        else if (qml_extract_text(QML_PTR_CAST(const uint8_t *, data.data()), data.size(), m.name, s->p.pdf_tool, t, &fmt) != QML_OK)
            t->clear();
    }
    // images, and PDFs without a text layer: OCR
    if (image || (pdf && t->size() < 20))
    {
        std::string ocr;
        for (const qml_mcp_tool_t & tl : qml_mcp_catalog(s->mcp))
            if (tl.provider == "ocr" && tl.name == "read")
                ocr = tl.exposed;
        if (ocr.empty())
        {
            // say which part is missing: a PDF with a text layer needs only the PDF tool (pdftotext, --pdf-tool)
            *why = pdf ? "the PDF text could not be read (no PDF tool: pdftotext / qml_serve --pdf-tool, or a scanned PDF) and "
                         "there is no OCR on this server (an MCP server named \"ocr\", tools/mcp/ocr.py, in --mcp-config)"
                       : "no OCR on this server (an MCP server named \"ocr\", tools/mcp/ocr.py, in --mcp-config)";
            return false;
        }
        std::string a = "{\"data\":\"" + base64(QML_PTR_CAST(const uint8_t *, data.data()), data.size()) + "\",\"mime\":";
        qml_json_escape(a, m.mime.data(), m.mime.size());
        a += ",\"name\":";
        qml_json_escape(a, m.name.data(), m.name.size());
        a += "}";
        bool oe = false;
        *st = qml_mcp_call(s->mcp, ocr, a, t, &oe, err);
        if (*st != QML_OK)
            return false;
        if (oe)
        {
            *why = "OCR failed: " + *t;
            t->clear();
            return false;
        }
    }
    if (t->empty())
    {
        *why = "no text could be read from " + m.name + " (" + m.mime + ")";
        return false;
    }
    qml_attach_text_put(att, m.id, qml_utf8_cut(*t, k_att_text_keep));
    return true;
}

std::vector<std::string> chunks_of(const std::string & t, size_t max);

//------------------------------------------------------------
//Func : att_coll_id
//  in: id — attachment id (att_ + 16 hex digits)
// out: the id of its reference collection: "f-" + the 16 hex digits (the owner's USER layer)
//------------------------------------------------------------
std::string att_coll_id(const std::string & id)
{
    return "f-" + (id.size() > 4 ? id.substr(4) : id);
}

//------------------------------------------------------------
//Func : att_owner
//  in: m — attachment
// out: the principal that owns its reference collection: a USER principal of its owner, or for a tenant file a TENANT
//      principal of the tenant (a SYSTEM collection: every user of the tenant may refer to it through the file's ACL)
//------------------------------------------------------------
qml_principal_t att_owner(const qml_attach_meta_t & m)
{
    qml_principal_t o;
    memset(&o, 0, sizeof o);
    o.role = m.scope == "tenant" ? QML_PRINCIPAL_TENANT : QML_PRINCIPAL_USER;   // a tenant file: the tenant's collection
    snprintf(o.tenant_id, sizeof o.tenant_id, "%s", m.tenant.c_str());
    snprintf(o.user_id, sizeof o.user_id, "%s", m.user.c_str());
    return o;
}

//------------------------------------------------------------
//Func : att_index_enqueue
//queues the reference index of a file (RAG): its USER collection is made now (empty), so a chat may select it at
//once; the indexer fills it (att_index_run) and the records join from the next question
//  in: s; who — caller (may read the file); id
// out: true when queued (or already queued / ready)
//------------------------------------------------------------
bool att_index_enqueue(qml_server * s, const qml_principal_t & who, const std::string & id)
{
    qml_attach_t * att = qml_engine_attachments(s->e);
    qml_knowledge_t * kn = qml_engine_knowledge(s->e);
    qml_attach_meta_t m;
    if (!att || !kn || qml_attach_get(att, &who, id, &m, nullptr) != QML_OK)
        return false;
    if (m.encrypted)
    {
        // a file of a tenant that encrypts at rest gets no reference index (the reference data store keeps text and
        // vectors in the clear, as RIG leaves encrypted sessions out); its text is still read once and kept encrypted
        if (m.index_state != "encrypted" && m.index_state != "pending")
        {
            qml_attach_index_put(att, id, "pending", 0, "");
            {
                std::lock_guard<std::mutex> g(s->ix_mu);
                s->ix_q.emplace_back(who, id);
            }
            s->ix_cv.notify_one();
        }
        return true;
    }
    const qml_principal_t o = att_owner(m);
    const std::string ref = att_coll_id(id);
    qml_kn_coll_t c;
    if (qml_kn_coll_get(kn, &o, ref.c_str(), &c) != QML_OK)
    {
        memset(&c, 0, sizeof c);
        snprintf(c.tenant_id, sizeof c.tenant_id, "%s", o.tenant_id);
        snprintf(c.coll_id, sizeof c.coll_id, "%s", ref.c_str());
        c.layer = m.scope == "tenant" ? QML_KN_SYSTEM : QML_KN_USER;
        if (c.layer == QML_KN_USER)
            snprintf(c.owner, sizeof c.owner, "%s", o.user_id);
        snprintf(c.name, sizeof c.name, "%s", qml_utf8_cut(m.name, sizeof c.name - 1).c_str());
        snprintf(c.description, sizeof c.description, "%s", "attached file");
        if (qml_kn_coll_create(kn, &o, &c) != QML_OK && qml_kn_coll_get(kn, &o, ref.c_str(), &c) != QML_OK)
            return false;
    }
    if (m.index_state == "ready" || m.index_state == "pending")
        return true;
    qml_attach_index_put(att, id, "pending", 0, "");
    {
        std::lock_guard<std::mutex> g(s->ix_mu);
        s->ix_q.emplace_back(who, id);
    }
    s->ix_cv.notify_one();
    return true;
}

//------------------------------------------------------------
//Func : att_encrypted
//  in: s; who; id
// out: true for a file stored encrypted (no reference index: chats read it with qml__read_attachment only)
//------------------------------------------------------------
bool att_encrypted(qml_server * s, const qml_principal_t & who, const std::string & id)
{
    qml_attach_meta_t m;
    qml_attach_t * att = qml_engine_attachments(s->e);
    return att && qml_attach_get(att, &who, id, &m, nullptr) == QML_OK && m.encrypted;
}

//------------------------------------------------------------
//Func : att_agent_files
//an agent's default files (attachments/agents/{agent}) that the caller may read (members of the tenant's files);
//the others are left out without an error
//  in: s — server; who — the caller (its agent_id)
// out: attachment ids
//------------------------------------------------------------
std::vector<std::string> att_agent_files(qml_server * s, const qml_principal_t & who)
{
    std::vector<std::string> ids, out;
    qml_attach_t * att = qml_engine_attachments(s->e);
    if (!att || !who.agent_id[0] || qml_attach_agent_get(att, &who, who.agent_id, &ids) != QML_OK)
        return out;
    for (const std::string & id : ids)
    {
        qml_attach_meta_t m;
        if (qml_attach_get(att, &who, id, &m, nullptr) == QML_OK)
            out.push_back(id);
    }
    return out;
}

//------------------------------------------------------------
//Func : att_keep_unindexed
//--file-inline-tokens: the text of each chosen file ("tenant/f-..." keys) whose reference index is not ready is read now
//(kept with the file), so the engine can put a short one in whole for a question asked right after the upload
//  in: s; who — caller; keys — the chat's collection keys
// out: none
//------------------------------------------------------------
void att_keep_unindexed(qml_server * s, const qml_principal_t & who, const std::string & keys)
{
    qml_attach_t * att = qml_engine_attachments(s->e);
    if (!s->p.file_inline_tokens || !att)
        return;
    for (size_t at = 0, f; (f = keys.find("/f-", at)) != std::string::npos; at = f + 3)
    {
        size_t eol = keys.find('\n', f);
        const std::string id = "att_" + keys.substr(f + 3, eol == std::string::npos ? std::string::npos : eol - f - 3);
        qml_attach_meta_t m;
        std::string data;
        if (qml_attach_get(att, &who, id, &m, nullptr) != QML_OK || m.has_text || m.encrypted || m.index_state == "ready" ||
            qml_attach_get(att, &who, id, &m, &data) != QML_OK)
            continue;
        std::string t, why, err;
        qml_status_t st = QML_OK;
        att_text(s, m, data, &t, &why, &err, &st);
    }
}

//------------------------------------------------------------
//Func : att_index_run
//the reference index of one file: its text (att_text), cut into pieces of 1200 characters, embedded, as the records of
//its USER collection (the earlier records of the file replaced); the collection's description is the text's beginning,
//so a question about the document by its subject finds it (knowledge: collection names by meaning)
//  in: s; who; id
// out: none (the state is kept with the attachment: ready / empty / failed)
//------------------------------------------------------------
void att_index_run(qml_server * s, const qml_principal_t & who, const std::string & id)
{
    qml_attach_t * att = qml_engine_attachments(s->e);
    qml_knowledge_t * kn = qml_engine_knowledge(s->e);
    qml_attach_meta_t m;
    std::string data;
    if (!att || qml_attach_get(att, &who, id, &m, &data) != QML_OK)
        return;
    if (!kn)
    {
        qml_attach_index_put(att, id, "failed", 0, "no reference data store");
        return;
    }
    std::string t, why, err;
    qml_status_t st = QML_OK;
    if (!att_text(s, m, data, &t, &why, &err, &st))
    {
        qml_attach_index_put(att, id, st == QML_OK && why.compare(0, 15, "no text could b") == 0 ? "empty" : "failed", 0,
                             why.empty() ? (err.empty() ? std::string(qml_last_error_detail()) : err) : why);
        return;
    }
    if (m.encrypted)
    {
        qml_attach_index_put(att, id, "encrypted", 0, "the tenant encrypts at rest: no reference index (the text is kept encrypted)");
        return;
    }
    const qml_principal_t o = att_owner(m);
    const std::string ref = att_coll_id(id);
    qml_kn_rec_delete(kn, &o, ref.c_str(), 0, id.c_str(), nullptr);              // records of an index made before labels
    qml_kn_rec_delete(kn, &o, ref.c_str(), 0, qml_attach_label(m).c_str(), nullptr);
    const std::vector<std::string> pieces = chunks_of(t, 1200);
    const uint32_t dim = qml_engine_embed_dim(s->e);
    std::vector<float> v;
    if (dim && !pieces.empty())
    {
        v.resize(QML_CAST(size_t, dim) * pieces.size());
        for (size_t a = 0; a < pieces.size(); a += 32)
        {
            std::vector<const char *> tp;
            std::vector<size_t> tl;
            for (size_t i = a; i < pieces.size() && i < a + 32; i++)
            {
                tp.push_back(pieces[i].c_str());
                tl.push_back(pieces[i].size());
            }
            uint64_t n_tok = 0;
            if (qml_engine_embed(s->e, tp.data(), tl.data(), tp.size(), v.data() + QML_CAST(size_t, dim) * a, &n_tok) != QML_OK)
            {
                v.clear();                                      // BM25 only
                break;
            }
        }
    }
    std::vector<const char *> tx, so, ti;
    const std::string label = qml_attach_label(m);
    for (const std::string & p : pieces)
    {
        tx.push_back(p.c_str());
        so.push_back(label.c_str());                           // the reference line shows it: [name / FILE-n]
        ti.push_back(m.name.c_str());
    }
    std::vector<int64_t> ids(pieces.size());
    st = pieces.empty() ? QML_OK
                        : qml_kn_rec_add(kn, &o, ref.c_str(), pieces.size(), tx.data(), so.data(), ti.data(), v.empty() ? nullptr : v.data(),
                                         v.empty() ? 0 : dim, ids.data());
    if (st != QML_OK)
    {
        qml_attach_index_put(att, id, "failed", 0, qml_last_error_detail());
        return;
    }
    qml_attach_index_put(att, id, "ready", QML_CAST(uint32_t, pieces.size()), "");
    qml_log(QML_LOG_INFO, "attach", "%s (%s): reference index of %zu pieces%s", id.c_str(), m.name.c_str(), pieces.size(),
            v.empty() ? " (BM25 only)" : "");
}

//------------------------------------------------------------
//Func : ix_worker
//indexes queued files until the server stops
//  in: s
// out: none
//------------------------------------------------------------
void ix_worker(qml_server * s)
{
    while (true)
    {
        std::pair<qml_principal_t, std::string> job;
        {
            std::unique_lock<std::mutex> lk(s->ix_mu);
            s->ix_cv.wait(lk, [&] { return s->ix_stop || !s->ix_q.empty(); });
            if (s->ix_stop)
                return;
            job = s->ix_q.front();
            s->ix_q.pop_front();
        }
        att_index_run(s, job.first, job.second);
    }
}

//------------------------------------------------------------
//Func : read_attachment
//the server's tool qml__read_attachment: the text of one of the caller's attachments. Documents by text
//extraction (docx / pptx / xlsx / html / text; PDF through pdftotext); images and PDFs without a text
//layer by the OCR tool server (an MCP server named "ocr", tools/mcp/ocr.py). The text is kept with
//the attachment.
//  in: s — server; c — chat (q0.who is the caller); args — {"id"}; text (out); is_error (out); err (out)
// out: QML_OK (text / is_error set)
//------------------------------------------------------------
qml_status_t read_attachment(qml_server * s, chat_t * c, const std::string & args, std::string * text, bool * is_error, std::string * err)
{
    *is_error = true;
    qml_attach_t * att = qml_engine_attachments(s->e);
    qml_json_t j;
    const qml_json_t * id = qml_json_parse(args.data(), args.size(), &j, nullptr) ? j.get("id") : nullptr;
    if (!att || !id || id->kind != qml_json_t::STR)
    {
        *text = "the label of an attachment (FILE-n, from its [attachment FILE-n: ...] marker) required";
        return QML_OK;
    }
    // the label (or an id) inside what the model wrote: small models copy the whole marker, change the case, or (with
    // the former hex ids) leave out the "att_" prefix
    std::string aid;
    if (qml_attach_resolve(att, &c->q0.who, id->str, &aid) != QML_OK)
    {
        *text = "no attachment " + id->str + " of this user";
        return QML_OK;
    }
    qml_attach_meta_t m;
    std::string data;
    if (qml_attach_get(att, &c->q0.who, aid, &m, &data) != QML_OK)
    {
        *text = "no attachment " + id->str + " of this user";
        return QML_OK;
    }
    std::string t;
    {
        std::string why;
        qml_status_t r = QML_OK;
        if (!att_text(s, m, data, &t, &why, err, &r))
        {
            if (r != QML_OK)
                return r;
            *text = why;
            return QML_OK;
        }
    }
    // one part of the text: about a third of the context (English ~4 bytes a token, Korean ~3), from "offset" on;
    // the rest is read by calling again (a whole paper does not have to fit one result)
    size_t off = 0;
    if (const qml_json_t * o = j.get("offset"))
        if (o->kind == qml_json_t::NUM && o->num > 0)
            off = std::min(t.size(), QML_CAST(size_t, o->num));
    while (off < t.size() && (QML_CAST(unsigned char, t[off]) & 0xC0) == 0x80)
        off++;                                                 // a character's start
    const size_t part = std::max(k_att_text_model, QML_CAST(size_t, qml_engine_max_ctx(s->e)) * 4 / 3);
    const std::string piece = qml_utf8_cut(t.substr(off), part);
    *is_error = false;
    *text = "[attachment " + qml_attach_label(m) + ": " + m.name + ", " + m.mime + "]\n" + piece;
    if (off + piece.size() < t.size())
        *text += "\n[bytes " + std::to_string(off) + " to " + std::to_string(off + piece.size()) + " of " + std::to_string(t.size()) +
                 "; the rest: call qml__read_attachment again with offset " + std::to_string(off + piece.size()) + "]";
    else if (off)
        *text += "\n[bytes " + std::to_string(off) + " to the end (" + std::to_string(t.size()) + ")]";
    return QML_OK;
}
