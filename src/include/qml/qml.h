// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// qml.h — umbrella header of the public API.
//
// include order (each header includes the ones it needs):
//   qml_platform.h  pack(1), static assert, linkage
//   qml_types.h     status, dtype, format, tensor role, tensor descriptor
//   qml_identity.h  tenant::user::agent::session, principal
//   qml_model.h     qml_model_base_t (base of GGUF and safetensors models)
//   qml_qtf.h       QTF  — token tensor format, token record
//   qml_qkvf.h      QKVF — logical KV tensor format, KV config
//   qml_iskv.h      I-SKV — identity-indexed KV segments, tiers
//   qml_tokenlog.h  token log API, op record
//   qml_tenant.h    tenant policy, session key, audit record
//   qml_session.h   session metadata
//   qml_qsf.h       QSF  — session state format (export / snapshot)
//   qml_store.h     store interface
//   qml_control.h   control-plane command
//   qml_engine.h    engine API

#ifndef QML_QML_H
#define QML_QML_H

#include "qml_engine.h"

#endif // QML_QML_H
