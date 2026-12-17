# Media spec files

One file states the kinds of input a model takes (image, video, audio) and their rules. The code that reads them is `model/vision/qml_media_spec.{h,cpp}`. The files in this folder go into the binary at build time.

A spec is chosen by the vision file's `clip.projector_type` (`match.projector`). A vision file without a matching spec takes images only. Input that is not declared (for example `video_url` for a model without a video spec) is refused with 400.

| Member | Meaning |
|---|---|
| `media`, `note` | Name, description |
| `match.projector` | The `clip.projector_type` of the vision files that use this spec |
| `image.encoder` | The image encoder's kind value (the kind of `qml_vision`) |
| `video.encoder` | The kind value of the encoder that takes the video frames |
| `video.frames_max` | Upper limit on the frames taken from one video. 0 = follow `qml_serve --video-fps` / `--video-max-frames` |
| `video.rows_max` | Upper limit on the rows of one frame. 0 = the encoder's image limit |
| `video.layout.wrap` | Wrap the whole video once more in the image start / end marks |
| `video.layout.frame_text` | The text placed before each frame (group). `{mm}` `{ss}` = minutes, seconds (two digits), `{s1}` = seconds (one decimal) |
| `video.layout.join` | The text between frames |
| `video.layout.pad` | The placeholder token of a frame |
| `audio` | Absent = no audio input (the audio encoder is not implemented yet) |

A new model adds one file. Code grows only when a new encoder kind value is needed.
