// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// engine/shared/qml_shared_session.h — shared sessions: who may refer to whom
//
// A shared session is an object of a tenant with participants (user, agent) and a policy. Participants keep their
// own sessions; what they share is what they post to the shared session (records), never their sessions. Two kinds:
//   agents — multi-agent work: a participant's turn gets the newest record of each other
//            participant (one per participant, of the asked kind, newer than what its session already has)
//   group  — a chat of several people: a participant's turn gets the messages of others since its own
//            last message; G1 = one shared assistant session, G2 = each participant's own session
// What a session already received is kept per session (ledger, record number), so a record goes into a
// session once. Records are numbered per shared session (gseq) and per participant (seq); a newer record of the same
// participant and kind replaces the earlier one in agents shared sessions (superseded).
//
// Permission is decided by qml_ss_allowed alone (pure, property-tested), from the shared session, its participant
// list and the caller: every operation looks it up again, so a participant taken out is out on its next
// request. Tenants never cross.

#ifndef QML_SHARED_SESSION_H
#define QML_SHARED_SESSION_H

#include "qml/qml_identity.h"

#include <cstdint>
#include <string>
#include <vector>

//------------------------------------------------------------
//Type : qml_ss_kind_t
//------------------------------------------------------------
typedef enum
{
    QML_SS_AGENTS = 0,
    QML_SS_GROUP  = 1,
} qml_ss_kind_t;

//------------------------------------------------------------
//Type : qml_ss_role_t — a participant's role, ordered by what it may do
//------------------------------------------------------------
typedef enum
{
    QML_SS_OBSERVER = 0, // reads
    QML_SS_AGENT    = 1, // reads and posts (an agent of a participant user)
    QML_SS_MEMBER   = 2, // reads and posts
    QML_SS_ADMIN    = 3, // + participants (up to member)
    QML_SS_OWNER    = 4, // + policy, delete, admins; one per shared session
} qml_ss_role_t;

//------------------------------------------------------------
//Type : qml_ss_action_t
//------------------------------------------------------------
typedef enum
{
    QML_SS_READ    = 0, // shared session, participants, records; reference in a turn
    QML_SS_POST    = 1, // post a record / message
    QML_SS_MEMBERS = 2, // add, remove, change participants
    QML_SS_MANAGE  = 3, // policy, name, delete
} qml_ss_action_t;

//------------------------------------------------------------
//Type : qml_ss_history_t — what a participant reads of the time before it joined
//------------------------------------------------------------
typedef enum
{
    QML_SHARED_SESSION_HIST_ALL        = 0,
    QML_SHARED_SESSION_HIST_SINCE_JOIN = 1,
} qml_ss_history_t;

//------------------------------------------------------------
//Type : qml_ss_info_t — a shared session and its policy
//------------------------------------------------------------
struct qml_ss_info_t
{
    std::string tenant, id, name;
    int         kind = QML_SS_AGENTS;     // qml_ss_kind_t
    std::string owner_user, owner_agent;
    int         history = QML_SHARED_SESSION_HIST_ALL; // qml_ss_history_t
    uint32_t    budget = 2000;              // characters put into one turn
    uint32_t    max_peers = 8;              // agents: participants referred to in one turn
    int         mode = 0;                   // group: 0 = G1 one assistant session, 1 = G2 own sessions
    std::string tag = "RECORD";             // agents: an answer's last line "TAG: ..." is its author's record
    std::string format_id;                  // collaboration format of the tenant, "" = none
    int64_t     version = 1;
    int64_t     created = 0;
};

//------------------------------------------------------------
//Type : qml_ss_member_t
//------------------------------------------------------------
struct qml_ss_member_t
{
    std::string user, agent;
    int         role = QML_SS_MEMBER;     // qml_ss_role_t
    int64_t     joined = 0;
};

//------------------------------------------------------------
//Type : qml_ss_record_t — a posted record or message
//------------------------------------------------------------
struct qml_ss_record_t
{
    int64_t     gseq = 0;                   // number in the shared session
    std::string from_user, from_agent;
    int64_t     seq = 0;                    // number of the participant's records
    std::string kind;                       // "record", "message", or the caller's own kinds
    std::string text;
    int64_t     ts = 0;
    bool        superseded = false;
    std::string src_session;                // "" = the text was posted; else the record is the tagged line of
    int64_t     src_turn = -1;              // turn src_turn of this session (its author's), read when referred to
};

//------------------------------------------------------------
//Type : qml_ss_log_t — one row of the log
//------------------------------------------------------------
struct qml_ss_log_t
{
    int64_t     id = 0, ts = 0;
    std::string actor_user, actor_agent, action, detail;
};

struct qml_ss_store;
typedef struct qml_ss_store qml_ss_store_t;

//------------------------------------------------------------
//Type : qml_ss_resolve_fn — the text of a record that points into its author's session
//  in: user; tenant; session_key — the author's session; turn; tag; text (out) — the tagged line's value
// out: true when the turn could be read and carries the tagged line
//------------------------------------------------------------
typedef bool (*qml_ss_resolve_fn)(void * user, const std::string & tenant, const std::string & session_key, int64_t turn,
                                  const std::string & tag, std::string * text);

//------------------------------------------------------------
//Func : qml_ss_allowed
//the permission rule (permissions):
//  same tenant only; root and the tenant's administrators manage and change participants of every shared session of
//  the tenant but read records only as participants; the owner manages; owner / admin change participants;
//  member / agent / owner / admin post; every participant reads (observer included). An agent participant
//  counts only while its user is a participant too (the user lets its agent in).
//  in: r — shared session; members — its participants; who — caller; act — qml_ss_action_t
//  in: why (out, NULL = not written) — reason when refused
// out: true when allowed
//------------------------------------------------------------
QML_API bool qml_ss_allowed(const qml_ss_info_t & r, const std::vector<qml_ss_member_t> & members, const qml_principal_t * who,
                      int act, std::string * why);

//------------------------------------------------------------
//Func : qml_ss_role_of
//  in: members; who
// out: the caller's role, -1 when not a participant (an agent whose user left counts as none)
//------------------------------------------------------------
int qml_ss_role_of(const std::vector<qml_ss_member_t> & members, const qml_principal_t * who);

//------------------------------------------------------------
//Func : qml_ss_grant_ok
//whether a caller may give a role: below its own role (owner gives admin and below, admin gives member
//and below, tenant administrators and root as owner); the owner role is never given (one per shared session)
//  in: members; who; role — role to give
// out: true when allowed
//------------------------------------------------------------
bool qml_ss_grant_ok(const std::vector<qml_ss_member_t> & members, const qml_principal_t * who, int role);

//------------------------------------------------------------
//Func : qml_ss_open
//  in: dir — store directory (shared_sessions.db is made there); out (out)
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_ss_open(const char * dir, qml_ss_store_t ** out);

//------------------------------------------------------------
//Func : qml_ss_close
//  in: rs (NULL allowed)
// out: none
//------------------------------------------------------------
void qml_ss_close(qml_ss_store_t * rs);

//------------------------------------------------------------
//Func : qml_ss_create
//a shared session with the caller as its owner (participant OWNER)
//  in: rs; who; in — id ("" = made: "shared session_" + 16 hex digits), kind, name, policy; out (out)
// out: QML_OK, QML_ERR_INVALID_ARG (id, kind, policy), QML_ERR_STATE (the id exists), QML_ERR_DENIED (agent principal
//      without a user, service), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_ss_create(qml_ss_store_t * rs, const qml_principal_t * who, const qml_ss_info_t & in, qml_ss_info_t * out);

//------------------------------------------------------------
//Func : qml_ss_get
//  in: rs; who; id; out (out); members (out, NULL = not read)
// out: QML_OK, QML_ERR_NOT_FOUND (none, or not readable by the caller), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_ss_get(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, qml_ss_info_t * out,
                          std::vector<qml_ss_member_t> * members);

//------------------------------------------------------------
//Func : qml_ss_list
//  in: rs; who; limit (0 = 100); out (out) — shared sessions the caller is a participant of (tenant administrators and
//      root: every shared session of the tenant), newest first
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_ss_list(qml_ss_store_t * rs, const qml_principal_t * who, uint32_t limit, std::vector<qml_ss_info_t> * out);

//------------------------------------------------------------
//Func : qml_ss_update
//name and policy, at the version the caller read
//  in: rs; who; in — id, version, name, history, budget, max_peers, mode; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED, QML_ERR_MISMATCH (version moved), QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_ss_update(qml_ss_store_t * rs, const qml_principal_t * who, const qml_ss_info_t & in, qml_ss_info_t * out);

//------------------------------------------------------------
//Func : qml_ss_delete
//the shared session with its participants, records and ledgers (the log keeps the deletion)
//  in: rs; who; id
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_ss_delete(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id);

//------------------------------------------------------------
//Func : qml_ss_member_put
//adds a participant or changes its role (qml_ss_grant_ok); the owner's role does not change
//  in: rs; who; id; user, agent — participant ("" agent = the user); role
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_ss_member_put(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, const std::string & user,
                                 const std::string & agent, int role);

//------------------------------------------------------------
//Func : qml_ss_member_del
//takes a participant out (MEMBERS permission and a role above the participant's, or the participant itself);
//a user's agents leave with it; the owner cannot leave (delete the shared session instead)
//  in: rs; who; id; user, agent
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_ss_member_del(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, const std::string & user,
                                 const std::string & agent);

//------------------------------------------------------------
//Func : qml_ss_post
//a record from the caller: numbered in the shared session and for the caller; in an agents shared session the caller's earlier
//records of the same kind are superseded
//  in: rs; who; id; kind ("" = "record" in agents shared sessions, "message" in group shared sessions); text; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED, QML_ERR_INVALID_ARG (empty, kind), QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_ss_post(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, const std::string & kind,
                           const std::string & text, qml_ss_record_t * out);

//------------------------------------------------------------
//Func : qml_ss_post_ref
//persistent-session reference: the caller's record is a line of one of its own turns. Nothing is copied:
//the record points to (session, turn) and its text is the turn's last "TAG: ..." line, read from the caller's
//token log whenever it is referred to (the engine adds these at the end of a turn whose answer has the line)
//  in: rs; who; id; kind ("" = "record"); session_key — the caller's session; turn; out (out)
// out: as qml_ss_post
//------------------------------------------------------------
qml_status_t qml_ss_post_ref(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, const std::string & kind,
                             const std::string & session_key, int64_t turn, qml_ss_record_t * out);

//------------------------------------------------------------
//Func : qml_ss_set_resolver
//how records that point into sessions get their text (set by the engine, which reads token logs)
//  in: rs; fn; user
// out: none
//------------------------------------------------------------
void qml_ss_set_resolver(qml_ss_store_t * rs, qml_ss_resolve_fn fn, void * user);

//------------------------------------------------------------
//Func : qml_ss_tag_line
//  in: text — an answer; tag
// out: the value of its last line "TAG: value" (markdown emphasis removed; an empty value takes the next
//      non-empty line), "" when none
//------------------------------------------------------------
std::string qml_ss_tag_line(const std::string & text, const std::string & tag);

//------------------------------------------------------------
//Func : qml_ss_record_text
//the record an answer carries: an answer that is a JSON object from its first "{" to its end (a collaboration
//format, 12.2; a turn read back from a token log may start with its header text) gives its member
//named as the tag in lower case ("record"), compact JSON, unless its "action" is another one; any other answer
//gives its tagged line (qml_ss_tag_line)
//  in: text — the answer (reasoning removed); tag
// out: the record text, "" when the answer has none
//------------------------------------------------------------
std::string qml_ss_record_text(const std::string & text, const std::string & tag);

//------------------------------------------------------------
//Func : qml_ss_value_put / qml_ss_value_get / qml_ss_value_names
//a participant's own named values in the shared session (collaboration inputs "input.<name>" and saved tool results
//"store.<name>"): JSON text, read and written by the participant itself only
//  in: rs; who — the participant (POST permission to write, READ to read); id; name ([A-Za-z0-9_.-], at most 64);
//      value (in / out, JSON text, at most 1 MiB); names (out)
// out: QML_OK, QML_ERR_NOT_FOUND (no such shared session, or no such value), QML_ERR_DENIED, QML_ERR_INVALID_ARG,
//      QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_ss_value_put(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, const std::string & name,
                              const std::string & value);
QML_API qml_status_t qml_ss_value_get(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, const std::string & name,
                              std::string * value);
QML_API qml_status_t qml_ss_value_names(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, std::vector<std::string> * names);

//------------------------------------------------------------
//Func : qml_ss_has_record
//  in: rs; who; id; kind ("" = "record")
// out: true when the caller has a record of the kind that is not superseded
//------------------------------------------------------------
QML_API bool qml_ss_has_record(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, const std::string & kind);

//------------------------------------------------------------
//Func : qml_ss_latest_all
//every participant's newest readable record of a kind, the caller's included (tool data references)
//  in: rs; who (READ permission); id; kind ("" = "record"); out (out) — oldest author first, texts resolved
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_ss_latest_all(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, const std::string & kind,
                               std::vector<qml_ss_record_t> * out);

//------------------------------------------------------------
//Func : qml_ss_records
//records after a record number, oldest first (since-join shared sessions: from the caller's join)
//  in: rs; who; id; after — gseq; limit (0 = 100); out (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_ss_records(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, int64_t after, uint32_t limit,
                              std::vector<qml_ss_record_t> * out);

//------------------------------------------------------------
//Func : qml_ss_select
//what a turn of the caller's session gets from the shared session:
//  agents — the newest record of the kind of each other participant (at most max_peers, newest first), on
//           every request (persistent-session reference: the records are put in for the turn only and
//           taken out of the session before it is stored, so they are not in its history; no ledger)
//  group  — the messages of others since the caller's own last message and after the session's ledger
//           (oldest first; when they exceed the budget, the newest that fit); kept in the session
//the texts together stay within the budget (characters; a longer single record is cut)
//  in: rs; who; id; session_key — the caller's session; kind ("" = as qml_ss_post); out (out)
//  in: block (out) — the records as one text: "[from_user/from_agent · seq] text" per line block
//  in: info (out, NULL = not written) — the shared session (kind, tag)
// out: QML_OK (none = empty), QML_ERR_NOT_FOUND, QML_ERR_DENIED, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_ss_select(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, const std::string & session_key,
                           const std::string & kind, std::vector<qml_ss_record_t> * out, std::string * block, qml_ss_info_t * info = nullptr);

//------------------------------------------------------------
//Func : qml_ss_ledger_commit
//the session has received records up to gseq (after its turn committed; read for group sessions only: agents
//records are referred to again on every request); logs the injection
//  in: rs; who; id; session_key; recs — the records put into the turn
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_ss_ledger_commit(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id,
                                    const std::string & session_key, const std::vector<qml_ss_record_t> & recs);

//------------------------------------------------------------
//Func : qml_ss_ledger_get
//  in: rs; tenant; id; session_key
// out: the last record number the session received (0 = none)
//------------------------------------------------------------
int64_t qml_ss_ledger_get(qml_ss_store_t * rs, const std::string & tenant, const std::string & id, const std::string & session_key);

//------------------------------------------------------------
//Func : qml_ss_forget_session
//a deleted session's ledgers
//  in: rs; tenant; session_key
// out: QML_OK, QML_ERR_IO
//------------------------------------------------------------
qml_status_t qml_ss_forget_session(qml_ss_store_t * rs, const std::string & tenant, const std::string & session_key);

//------------------------------------------------------------
//Func : QML_SS_ASSISTANT
//the user id of a G1 shared session's assistant: its posts and its session identity (tenant :: @shared :: <id>);
//ids starting with "@" are the server's own, refused from clients (security/qml_auth.cpp)
//------------------------------------------------------------
#define QML_SS_ASSISTANT "@shared"

//------------------------------------------------------------
//Func : qml_ss_session_get / qml_ss_session_set
//the shared assistant session of a G1 group shared session (the store's session number; "" = none yet)
//  in: rs; tenant; id; session (out / in)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_ss_session_get(qml_ss_store_t * rs, const std::string & tenant, const std::string & id, std::string * session);
QML_API qml_status_t qml_ss_session_set(qml_ss_store_t * rs, const std::string & tenant, const std::string & id, const std::string & session);

//------------------------------------------------------------
//Func : qml_ss_pending
//G1 group shared session: the messages the assistant session has not received (everyone's but the assistant's), oldest
//first; when they exceed the budget, the newest that fit. No permission check: the caller (the server)
//checked the participant that asked for the assistant.
//  in: rs; tenant; id; session_key — the assistant session; out (out); block (out) — "[user · seq] text" lines
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_ss_pending(qml_ss_store_t * rs, const std::string & tenant, const std::string & id, const std::string & session_key,
                              std::vector<qml_ss_record_t> * out, std::string * block);

//------------------------------------------------------------
//Func : qml_ss_post_assistant
//a message of the shared session assistant (QML_SS_ASSISTANT) in a group shared session; no participant check (the server's own)
//  in: rs; tenant; id; text; out (out)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_INVALID_ARG, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_ss_post_assistant(qml_ss_store_t * rs, const std::string & tenant, const std::string & id, const std::string & text,
                                     qml_ss_record_t * out);

//------------------------------------------------------------
//Func : qml_ss_log
//  in: rs; who; id; limit (0 = 100); out (out) — newest first (MEMBERS permission)
// out: QML_OK, QML_ERR_NOT_FOUND, QML_ERR_DENIED, QML_ERR_IO
//------------------------------------------------------------
QML_API qml_status_t qml_ss_log(qml_ss_store_t * rs, const qml_principal_t * who, const std::string & id, uint32_t limit,
                          std::vector<qml_ss_log_t> * out);

#endif // QML_SHARED_SESSION_H
