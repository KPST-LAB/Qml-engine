// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// model/vision/qml_media_spec.h — what a model takes besides text, and how: the media spec files (src/model/media)
//
// A model declares its inputs (image, video, audio) in a spec file picked by its vision file's projector kind. The
// server reads the declaration to accept or refuse a request part and to prepare it (a video's frames); the engine reads
// it to lay the rows out in the prompt (marks, a text per frame). A model without a spec takes images only.

#ifndef QML_MEDIA_SPEC_H
#define QML_MEDIA_SPEC_H

#include "qml/qml_platform.h"

#include <cstdint>
#include <string>

//------------------------------------------------------------
//Type : qml_media_video_t — a video as the model takes it
//------------------------------------------------------------
struct qml_media_video
{
    bool        on = false;       // the spec has "video"
    std::string encoder;          // the encoder kind its frames go to
    uint32_t    frames_max = 0;   // frames of one video, 0 = the server's own settings
    uint32_t    rows_max = 0;     // rows of one frame, 0 = the encoder's image limit
    bool        wrap = false;     // the whole video between the image marks once more
    std::string frame_text;       // text before a frame's block: {mm} {ss} {s1}
    std::string join;             // text between two frames
    std::string pad;              // the place token of a frame's rows
};
typedef struct qml_media_video qml_media_video_t;

//------------------------------------------------------------
//Type : qml_media_spec_t — one media spec file
//------------------------------------------------------------
struct qml_media_spec
{
    std::string       name;       // "media"; "" = no spec matched (images only)
    bool              image = true;
    bool              audio = false;
    qml_media_video_t video;
};
typedef struct qml_media_spec qml_media_spec_t;

//------------------------------------------------------------
//Func : qml_media_spec_find
//  in: projector — clip.projector_type of the vision file (NULL / "" = no vision file); out (out)
// out: true when a spec file names the projector (out filled); false: out is the default (images only when there is a
//      vision file, nothing without one)
//------------------------------------------------------------
QML_API bool qml_media_spec_find(const char * projector, qml_media_spec_t * out);

//------------------------------------------------------------
//Func : qml_media_frame_text
//  in: fmt — qml_media_video_t.frame_text; seconds — the frame's time
// out: the text: {mm} and {ss} the minutes and seconds in two digits (seconds cut, not rounded, as the model's processor),
//      {s1} the seconds with one decimal
//------------------------------------------------------------
QML_API std::string qml_media_frame_text(const std::string & fmt, double seconds);

#endif // QML_MEDIA_SPEC_H
