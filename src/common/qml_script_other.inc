// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Korea Platform Service Technology Co., Inc.
//
// common/qml_script_other.inc — the code points of qml_sampling_params_t.block_char_other: the blocks of letter scripts other
// than Hangul, Latin, Greek and the Han / kana of block_char_china (included by engine/runtime/qml_engine.cpp and
// server/qml_server.cpp, as common/qml_han_simplified.inc). Kept: Hangul and its Jamo (U+1100-11FF, U+3130-318F, U+A960-A97F,
// U+D7B0-D7FF), Latin with its extensions and Vietnamese (U+1E00-1EFF), Greek, IPA, combining marks, digits, punctuation,
// symbols, emoji.

// [first, last] code point ranges, ascending
static const uint32_t k_script_other[][2] =
{
    {0x0400, 0x10FF},     // Cyrillic, Armenian, Hebrew, Arabic, Syriac, Thaana, NKo, Samaritan, Mandaic, the Indic scripts
                          //   (Devanagari .. Malayalam, Sinhala), Thai, Lao, Tibetan, Myanmar, Georgian
    {0x1200, 0x1AAF},     // Ethiopic, Cherokee, Canadian syllabics, Ogham, Runic, the Philippine scripts, Khmer, Mongolian,
                          //   Limbu, Tai Le, New Tai Lue, Buginese, Tai Tham
    {0x1B00, 0x1CFF},     // Balinese, Sundanese, Batak, Lepcha, Ol Chiki, Cyrillic extended C, Georgian extended, Vedic
    {0x2C00, 0x2C5F},     // Glagolitic
    {0x2C80, 0x2DFF},     // Coptic, Georgian supplement, Tifinagh, Ethiopic extended, Cyrillic extended A
    {0xA000, 0xA6FF},     // Yi, Lisu, Vai, Cyrillic extended B, Bamum
    {0xA800, 0xA95F},     // Syloti Nagri .. Rejang (the Indic scripts' extensions)
    {0xA980, 0xAB2F},     // Javanese, Myanmar extended, Cham, Tai Viet, Meetei Mayek extensions, Ethiopic extended A
    {0xAB70, 0xABFF},     // Cherokee supplement, Meetei Mayek
    {0xFB13, 0xFB17},     // Armenian ligatures
    {0xFB1D, 0xFDFF},     // Hebrew and Arabic presentation forms
    {0xFE70, 0xFEFE},     // Arabic presentation forms B (U+FEFF, the byte order mark, kept)
    {0x10000, 0x1AFEF},   // the scripts of the supplementary plane (Linear B .. Tangut, Khitan)
    {0x1B170, 0x1BCAF},   // Nushu, Duployan
    {0x1E000, 0x1EFFF},   // Glagolitic supplement, Cyrillic extended D, Adlam, Mende Kikakui, Arabic mathematical letters
};

//------------------------------------------------------------
//Func : is_other_script
//  in: c — a code point
// out: true for a code point of k_script_other (a letter script kept out by block_char_other)
//------------------------------------------------------------
static inline bool is_other_script(uint32_t c)
{
    for (const auto & r : k_script_other)
        if (c >= r[0] && c <= r[1])
            return true;
    return false;
}
