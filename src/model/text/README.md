# Engine texts the model sees

The texts the engine puts in front of the model and the word lists used for search. One JSON file per language (`ko.json`, `en.json`), built into the binary (`common/qml_text.{h,cpp}`). To change a wording, an operator puts a file of the same format in `QML_TEXT_DIR`; only the keys in it change (shown by `GET /v1/qml/env`). When the question has no Hangul the English text is used, and a key missing in one language is taken from the other.

| Key | Kind | Used for |
|---|---|---|
| `records.header` | text | The first line of a RIG records block (`qml_rig_block_header`). Forgetting and memory search recognize the block by this header |
| `records.latest_mark` | text | The mark on the most recent line with a value in a records block |
| `records.ack` | text | The short answer the engine gives in the model's place after a records block or a shared session block |
| `knowledge.header` | text | The first line of a reference data block (Korean only; used for English questions too) |
| `shared.header` | text | The header of the other participants' records in a shared session. `{id}` = the shared session id |
| `memory.stop_words` | list | Question words left out of the memory word search (both languages together) |
| `memory.stop_bigrams` | list | Two-syllable Hangul pieces for the same purpose |
| `relevance.probes` | list | Unrelated questions that measure the relevance threshold (both languages together): the threshold of reference data and RIG |

After changing a wording, run the memory test and the forgetting test again: the headers and the mark directly affect the model's answers.
