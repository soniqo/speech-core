// Integration tests for the speech_core_models target.
//
// Each test loads real ONNX models from $SPEECH_MODEL_DIR and exercises one
// model wrapper. Includes a TTS→STT roundtrip that catches token/vocab bugs
// the per-model smoke tests miss (e.g. the BOS/EOS regression documented in
// kokoro_phonemizer.h:23-28).
//
// Skipped (with exit code 0) when SPEECH_MODEL_DIR is unset or the expected
// files are missing — keeps CI green when models aren't fetched.
//
// To run locally:
//     scripts/download_models.sh
//     cmake -B build -DSPEECH_CORE_WITH_ONNX=ON -DORT_DIR=/path/to/ort
//     cmake --build build
//     SPEECH_MODEL_DIR=scripts/models ctest --test-dir build --output-on-failure

#include "speech_core/audio/resampler.h"
#include "speech_core/audio/wav_io.h"
#include "speech_core/interfaces.h"
#include "speech_core/models/deepfilter.h"
#include "speech_core/models/kokoro_tts.h"
#include "speech_core/models/onnx_engine.h"
#include "speech_core/models/onnx_cosyvoice3_tts.h"
#include "speech_core/models/onnx_whisper_stt.h"
#include "speech_core/models/onnx_canary_stt.h"
#include "speech_core/models/onnx_nemotron_streaming_stt.h"
#include "speech_core/models/onnx_sidon_restorer.h"
#include "speech_core/models/onnx_voxcpm2_tts.h"
#include "speech_core/models/onnx_personaplex.h"
#include "speech_core/models/parakeet_stt.h"
#include "speech_core/models/nemotron_multilingual_stt.h"
#include "speech_core/models/silero_vad.h"
#include "speech_core/vad/streaming_vad.h"

#include "voxcpm2_tokenizer_test_util.h"
#include "wav_test_fixture.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

// MSVC's <cmath> doesn't define M_PI without _USE_MATH_DEFINES.
constexpr float kPi = 3.14159265358979323846f;

int failures = 0;

#define REQUIRE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "  FAIL: %s (line %d)\n", #cond, __LINE__); \
        ++failures; \
        return; \
    } \
} while (0)

bool file_exists(const std::string& path) {
    std::ifstream f(path);
    return f.good();
}

struct OnnxVoxCPM2Bundle {
    std::string dir;
    std::string prefill;
    std::string token_step;
    std::string decoder;
    std::string audio_encoder;
    std::string audio_decoder;
    std::string tokenizer;

    bool has_split() const {
        return file_exists(prefill) && file_exists(token_step);
    }

    bool has_unified() const {
        return file_exists(decoder);
    }

    bool complete() const {
        return (has_split() || has_unified())
            && file_exists(audio_encoder)
            && file_exists(audio_decoder)
            && file_exists(tokenizer);
    }
};

OnnxVoxCPM2Bundle onnx_voxcpm2_bundle() {
    // The VoxCPM2 ONNX bundle is independent of $SPEECH_MODEL_DIR — it lives
    // in a local export workspace. Tries a sensible default
    // and falls back to the env var $SPEECH_VOXCPM2_ONNX_DIR for CI flexibility.
    const char* override_dir = std::getenv("SPEECH_VOXCPM2_ONNX_DIR");
    std::string vox_dir = override_dir ? override_dir : "/tmp/voxcpm2-onnx";
    return {
        vox_dir,
        vox_dir + "/voxcpm2-text-prefill.onnx",
        vox_dir + "/voxcpm2-token-step.onnx",
        vox_dir + "/voxcpm2-decoder.onnx",
        vox_dir + "/voxcpm2-audio-encoder.onnx",
        vox_dir + "/voxcpm2-audio-decoder.onnx",
        vox_dir + "/tokenizer.json",
    };
}

std::unique_ptr<speech_core::OnnxVoxCPM2Tts>
make_onnx_voxcpm2_tts(const OnnxVoxCPM2Bundle& bundle, bool hw_accel) {
    if (bundle.has_split()) {
        return std::make_unique<speech_core::OnnxVoxCPM2Tts>(
            bundle.prefill, bundle.token_step,
            bundle.audio_encoder, bundle.audio_decoder,
            bundle.tokenizer, hw_accel);
    }
    return std::make_unique<speech_core::OnnxVoxCPM2Tts>(
        bundle.decoder,
        bundle.audio_encoder, bundle.audio_decoder,
        bundle.tokenizer, hw_accel);
}

std::string env_model_dir() {
    const char* env = std::getenv("SPEECH_MODEL_DIR");
    return env ? env : "";
}

std::string test_data_dir() {
#ifdef SPEECH_CORE_TEST_DATA_DIR
    return SPEECH_CORE_TEST_DATA_DIR;
#else
    return "tests/data";
#endif
}

/// Path to the test audio fixture, sourced from speech-swift
/// (Tests/Qwen3ASRTests/Resources/test_audio.wav, 24 kHz mono PCM16).
std::string test_audio_path() {
    return test_data_dir() + "/test_audio.wav";
}

// Generate a 16 kHz tone (sine) and 16 kHz silence chunk.
std::vector<float> generate_tone(int sample_rate, float freq, float seconds, float amp = 0.3f) {
    size_t n = static_cast<size_t>(seconds * sample_rate);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = amp * std::sin(2.0f * kPi * freq * static_cast<float>(i) / static_cast<float>(sample_rate));
    }
    return out;
}

// ---------------------------------------------------------------------------

void test_silero_vad(const std::string& dir) {
    std::string model = dir + "/silero-vad.onnx";
    if (!file_exists(model)) {
        std::printf("  [skip] silero-vad.onnx not in %s\n", dir.c_str());
        return;
    }
    std::printf("  test_silero_vad ... ");

    speech_core::SileroVad vad(model);
    REQUIRE(vad.input_sample_rate() == 16000);
    REQUIRE(vad.chunk_size() == 512);

    // Silence chunk → low probability
    std::vector<float> silence(512, 0.0f);
    float p_silence = vad.process_chunk(silence.data(), silence.size());
    REQUIRE(p_silence >= 0.0f && p_silence <= 1.0f);

    // Speech-band tone → higher probability than silence
    vad.reset();
    auto tone = generate_tone(16000, 220.0f, 0.5f, 0.4f);  // ~220 Hz, voiced range
    float p_tone_max = 0.0f;
    for (size_t i = 0; i + 512 <= tone.size(); i += 512) {
        float p = vad.process_chunk(tone.data() + i, 512);
        if (p > p_tone_max) p_tone_max = p;
    }
    REQUIRE(p_tone_max > p_silence);

    // reset() clears state
    vad.reset();
    float p_after_reset = vad.process_chunk(silence.data(), silence.size());
    REQUIRE(std::abs(p_after_reset - p_silence) < 0.2f);

    std::printf("ok (silence=%.3f tone_peak=%.3f)\n", p_silence, p_tone_max);
}

// ---------------------------------------------------------------------------
// VAD on real speech — uses the test_audio.wav fixture from speech-swift.
// The fixture contains roughly 5.2s–8.4s of speech in an otherwise quiet
// recording. The Swift test asserts speech_start ∈ (3, 7) and speech_end
// ∈ (7, 10) seconds. We mirror that here through StreamingVAD.
// ---------------------------------------------------------------------------

void test_silero_vad_real_speech(const std::string& dir) {
    std::string model = dir + "/silero-vad.onnx";
    speech_core::WavData wav;
    wav.load_mono(test_audio_path());
    if (!file_exists(model)) {
        std::printf("  [skip] silero-vad.onnx not in %s\n", dir.c_str());
        return;
    }
    if (wav.samples.empty()) {
        std::printf("  [skip] could not load %s\n", test_audio_path().c_str());
        return;
    }
    std::printf("  test_silero_vad_real_speech ... ");

    speech_core::SileroVad vad(model);

    auto audio_16k = wav.sample_rate == 16000
        ? wav.samples
        : speech_core::Resampler::resample(wav.samples.data(), wav.samples.size(),
                                           wav.sample_rate, 16000);
    REQUIRE(!audio_16k.empty());

    // Feed 512-sample chunks through StreamingVAD's event-driven wrapper.
    constexpr size_t kChunk = 512;
    const float chunk_dur = static_cast<float>(kChunk) / 16000.0f;
    speech_core::StreamingVAD events(speech_core::VADConfig::silero_default(), chunk_dur);

    float speech_start = -1.0f, speech_end = -1.0f;
    for (size_t i = 0; i + kChunk <= audio_16k.size(); i += kChunk) {
        float p = vad.process_chunk(audio_16k.data() + i, kChunk);
        for (const auto& ev : events.process(p)) {
            if (ev.type == speech_core::VADEvent::SpeechStarted && speech_start < 0)
                speech_start = ev.start_time;
            if (ev.type == speech_core::VADEvent::SpeechEnded)
                speech_end = ev.end_time;
        }
    }
    for (const auto& ev : events.flush()) {
        if (ev.type == speech_core::VADEvent::SpeechEnded)
            speech_end = ev.end_time;
    }

    std::printf("start=%.2fs end=%.2fs ", speech_start, speech_end);

    REQUIRE(speech_start >= 3.0f && speech_start <= 7.0f);
    REQUIRE(speech_end   >= 7.0f && speech_end   <= 10.0f);

    std::printf("ok\n");
}

// ---------------------------------------------------------------------------

void test_parakeet_stt(const std::string& dir) {
    std::string enc = dir + "/parakeet-encoder-int8.onnx";
    std::string dec = dir + "/parakeet-decoder-joint-int8.onnx";
    std::string vocab = dir + "/vocab.json";
    if (!file_exists(enc) || !file_exists(dec) || !file_exists(vocab)) {
        std::printf("  [skip] parakeet files not in %s\n", dir.c_str());
        return;
    }
    std::printf("  test_parakeet_stt ... ");

    speech_core::ParakeetStt stt(enc, dec, vocab, /*hw_accel=*/false);
    REQUIRE(stt.input_sample_rate() == 16000);
    REQUIRE(stt.supports_streaming());

    // Pure silence → empty or near-empty transcription, no crash
    std::vector<float> silence(16000 * 1, 0.0f);
    auto result = stt.transcribe(silence.data(), silence.size(), 16000);
    REQUIRE(result.confidence >= 0.0f && result.confidence <= 1.0f);

    std::printf("ok (silence text=\"%s\" conf=%.3f)\n",
                result.text.c_str(), result.confidence);
}

void test_parakeet_eou_streaming(const std::string&) {
    using Stt = speech_core::OnnxNemotronStreamingStt;
    const std::string dir = test_data_dir() + "/parakeet_eou";
    constexpr int sample_rate = 16000;
    constexpr size_t window = 4 * 160;
    constexpr size_t shift = 2 * 160;
    const std::vector<float> silence(window, 0.0f);

    REQUIRE(!Stt::Config{}.continue_after_eou);
    for (int beam_size : {0, 4}) {
        for (bool continue_after_eou : {false, true}) {
            std::printf("  test_parakeet_eou_streaming (beam=%d continue_after_eou=%d) ... ",
                        beam_size, continue_after_eou);
            Stt::Config cfg;
            cfg.beam_size = beam_size;
            cfg.continue_after_eou = continue_after_eou;
            Stt stt(dir + "/encoder.onnx", dir + "/decoder.onnx", dir + "/joint.onnx",
                    dir + "/vocab.json", cfg, /*hw_accel=*/false);
            const char* expected = continue_after_eou ? "stop never mind" : "stop";

            // The first window emits "stop" and EOU. Finalization flushes
            // the overlapping audio, which can emit "never mind".
            stt.begin_stream(sample_rate);
            REQUIRE(!stt.end_of_utterance());
            stt.push_chunk(silence.data(), window);
            REQUIRE(stt.end_of_utterance());
            REQUIRE(stt.end_stream().text == expected);

            stt.begin_stream(sample_rate);
            REQUIRE(!stt.end_of_utterance());
            stt.push_chunk(silence.data(), window);
            REQUIRE(stt.end_of_utterance());
            stt.push_chunk(silence.data(), shift);
            REQUIRE(stt.end_of_utterance());
            REQUIRE(stt.end_stream().text == expected);

            stt.begin_stream(sample_rate);
            stt.push_chunk(silence.data(), window);
            REQUIRE(stt.end_of_utterance());
            stt.cancel_stream();
            REQUIRE(!stt.end_of_utterance());
            REQUIRE(stt.end_stream().text.empty());
            std::printf("ok\n");
        }
    }
}

// ---------------------------------------------------------------------------

void test_onnx_whisper_stt(const std::string& dir) {
    const char* override_dir = std::getenv("SPEECH_WHISPER_ONNX_DIR");
    std::string root = override_dir ? override_dir : dir;

    struct Candidate { const char* prefix; const char* suffix; };
    const Candidate candidates[] = {
        {"turbo", ".int8"},
        {"large-v3", ".int8"},
        {"medium", ".int8"},
        {"small", ".int8"},
        {"turbo", ".fp16"},
        {"large-v3", ".fp16"},
        {"medium", ".fp16"},
        {"small", ".fp16"},
        {"turbo", ""},
        {"large-v3", ""},
        {"medium", ""},
        {"small", ""},
    };

    std::string enc;
    std::string dec;
    std::string tok;
    for (const auto& c : candidates) {
        std::string e = root + "/" + c.prefix + "-encoder" + c.suffix + ".onnx";
        std::string d = root + "/" + c.prefix + "-decoder" + c.suffix + ".onnx";
        std::string t = root + "/" + c.prefix + "-tokens.txt";
        if (file_exists(e) && file_exists(d) && file_exists(t)) {
            enc = std::move(e);
            dec = std::move(d);
            tok = std::move(t);
            break;
        }
    }
    if (enc.empty()) {
        std::printf("  [skip] whisper ONNX bundle not in %s\n", root.c_str());
        return;
    }

    std::printf("  test_onnx_whisper_stt ... ");
    speech_core::OnnxWhisperStt::Config cfg;
    cfg.language = "en";
    cfg.max_decode_tokens = 4;
    cfg.tail_padding_frames = 50;
    speech_core::OnnxWhisperStt stt(enc, dec, tok, cfg, /*hw_accel=*/false);
    REQUIRE(stt.input_sample_rate() == 16000);

    std::vector<float> silence(16000, 0.0f);
    auto result = stt.transcribe(silence.data(), silence.size(), 16000);
    auto profile = stt.last_profile();
    REQUIRE(result.confidence >= 0.0f && result.confidence <= 1.0f);
    REQUIRE(result.language.empty() || result.language == "en");
    REQUIRE(profile.chunks == 1);
    REQUIRE(profile.total_ms >= 0.0);
    REQUIRE(profile.feature_frames > 0);

    std::printf("ok (silence text=\"%.40s\" lang=%s)\n",
                result.text.c_str(), result.language.c_str());
}

// ---------------------------------------------------------------------------

void test_onnx_canary_stt(const std::string& dir) {
    const char* override_dir = std::getenv("SPEECH_CANARY_ONNX_DIR");
    std::string root = override_dir ? override_dir : dir + "/canary-180m-flash";

    struct Candidate { const char* suffix; };
    const Candidate candidates[] = {{"-int8"}, {""}};

    std::string enc;
    std::string dec;
    const std::string vocab = root + "/vocab.json";
    for (const auto& c : candidates) {
        std::string e = root + "/canary-encoder" + c.suffix + ".onnx";
        std::string d = root + "/canary-decoder" + c.suffix + ".onnx";
        if (file_exists(e) && file_exists(d) && file_exists(vocab)) {
            enc = std::move(e);
            dec = std::move(d);
            break;
        }
    }
    if (enc.empty()) {
        std::printf("  [skip] canary ONNX bundle not in %s\n", root.c_str());
        return;
    }

    std::printf("  test_onnx_canary_stt ... ");
    speech_core::OnnxCanaryStt::Config cfg;
    cfg.max_decode_tokens = 8;
    speech_core::OnnxCanaryStt stt(enc, dec, vocab, cfg, /*hw_accel=*/false);
    REQUIRE(stt.input_sample_rate() == 16000);

    // The decode contract comes from graph metadata, so a bundle that lost it
    // would have thrown in the constructor above. These check the parts the
    // wrapper drives itself.
    REQUIRE(stt.set_language("de"));
    REQUIRE(stt.set_target_language("en"));
    REQUIRE(!stt.set_language("zz"));
    REQUIRE(stt.set_language("en"));

    std::vector<float> silence(16000, 0.0f);
    auto result = stt.transcribe(silence.data(), silence.size(), 16000);
    REQUIRE(result.confidence >= 0.0f && result.confidence <= 1.0f);

    // A non-16 kHz caller must be resampled rather than dropped.
    std::vector<float> resampled(48000, 0.0f);
    auto converted = stt.transcribe(resampled.data(), resampled.size(), 48000);
    REQUIRE(converted.confidence >= 0.0f && converted.confidence <= 1.0f);

    std::printf("ok (silence text=\"%.40s\" conf=%.3f)\n",
                result.text.c_str(), result.confidence);
}

// ---------------------------------------------------------------------------

void test_nemotron_multilingual_stt(const std::string& dir) {
    std::string enc = dir + "/nemotron-multilingual-encoder.onnx";
    std::string dec = dir + "/nemotron-multilingual-decoder.onnx";
    std::string jnt = dir + "/nemotron-multilingual-joint.onnx";
    std::string voc = dir + "/nemotron-multilingual-vocab.json";
    std::string lng = dir + "/nemotron-multilingual-languages.json";
    if (!file_exists(enc) || !file_exists(dec) || !file_exists(jnt)
        || !file_exists(voc) || !file_exists(lng)) {
        std::printf("  [skip] nemotron-multilingual files not in %s\n", dir.c_str());
        return;
    }
    std::printf("  test_nemotron_multilingual_stt ... ");

    speech_core::NemotronMultilingualStt stt(enc, dec, jnt, voc, lng, /*hw_accel=*/false);
    REQUIRE(stt.input_sample_rate() == 16000);
    REQUIRE(stt.supports_streaming());
    REQUIRE(stt.set_language("en-US"));  // English prompt slot must resolve

    // Pure silence → no crash, valid (possibly empty) transcription.
    std::vector<float> silence(16000 * 1, 0.0f);
    auto result = stt.transcribe(silence.data(), silence.size(), 16000);
    REQUIRE(result.confidence >= 0.0f && result.confidence <= 1.0f);

    std::printf("ok (silence text=\"%.40s\")\n", result.text.c_str());
}

// ---------------------------------------------------------------------------

void test_kokoro_tts(const std::string& dir) {
    std::string model = dir + "/kokoro-e2e.onnx";
    std::string voices = dir + "/voices";
    if (!file_exists(model) || !file_exists(dir + "/vocab_index.json")) {
        std::printf("  [skip] kokoro files not in %s\n", dir.c_str());
        return;
    }
    std::printf("  test_kokoro_tts ... ");

    speech_core::KokoroTts tts(model, voices, dir, /*hw_accel=*/false);
    REQUIRE(tts.output_sample_rate() == 24000);

    size_t total_samples = 0;
    bool got_final = false;
    tts.synthesize("Hello world.", "en",
        [&](const float* samples, size_t len, bool is_final) {
            (void)samples;
            total_samples += len;
            if (is_final) got_final = true;
        });

    REQUIRE(got_final);
    REQUIRE(total_samples > 0);

    std::printf("ok (samples=%zu)\n", total_samples);
}

// set_voice(): unknown ids throw before touching state, an explicit voice
// changes the audio and pins it across language changes, and "" restores the
// default plus the language auto-switch.
void test_kokoro_voice_selection(const std::string& dir) {
    std::string model = dir + "/kokoro-e2e.onnx";
    std::string voices = dir + "/voices";
    if (!file_exists(model) || !file_exists(dir + "/vocab_index.json") ||
        !file_exists(voices + "/af_heart.bin") || !file_exists(voices + "/ff_siwis.bin")) {
        std::printf("  [skip] kokoro files (incl. voices/{af_heart,ff_siwis}.bin) not in %s\n",
                    dir.c_str());
        return;
    }
    std::printf("  test_kokoro_voice_selection ... ");

    speech_core::KokoroTts tts(model, voices, dir, /*hw_accel=*/false);
    // Kokoro draws its `random_phases` graph input from rand(); reseed before
    // every render so two renders with the same voice are comparable.
    auto render = [&](const char* text, const char* lang) {
        std::srand(1234u);
        std::vector<float> pcm;
        tts.synthesize(text, lang, [&](const float* s, size_t n, bool) {
            pcm.insert(pcm.end(), s, s + n);
        });
        return pcm;
    };
    auto mean_abs_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
        if (a.size() != b.size()) return 1.0;
        double acc = 0.0;
        for (size_t i = 0; i < a.size(); ++i) acc += std::fabs(a[i] - b[i]);
        return a.empty() ? 0.0 : acc / static_cast<double>(a.size());
    };

    bool threw = false;
    try {
        tts.set_voice("no_such_voice");
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    REQUIRE(threw);

    // Explicit voice vs. default, then "" restores the default output.
    const auto base = render("Hello world.", "en");
    REQUIRE(!base.empty());
    tts.set_voice("ff_siwis");
    const auto voiced = render("Hello world.", "en");
    REQUIRE(mean_abs_diff(voiced, base) > 1e-3);
    tts.set_voice("");
    const auto restored = render("Hello world.", "en");
    REQUIRE(mean_abs_diff(restored, base) < 1e-3);

    // An explicit voice survives a language change; "" re-arms the
    // language-driven switch (fr -> ff_siwis).
    tts.set_voice("af_heart");
    const auto pinned_fr = render("Bonjour le monde.", "fr");
    tts.set_voice("");
    const auto auto_fr = render("Bonjour le monde.", "fr");
    tts.set_voice("ff_siwis");
    const auto explicit_fr = render("Bonjour le monde.", "fr");
    REQUIRE(mean_abs_diff(pinned_fr, auto_fr) > 1e-3);
    REQUIRE(mean_abs_diff(auto_fr, explicit_fr) < 1e-3);

    std::printf("ok (base=%zu voiced=%zu)\n", base.size(), voiced.size());
}

void test_kokoro_short_turn_profile(const std::string& dir) {
    const char* model_env = std::getenv("SPEECH_KOKORO_REALTIME_ONNX_PATH");
    if (!model_env || !file_exists(model_env) ||
        !file_exists(dir + "/vocab_index.json")) {
        std::printf("  [skip] set SPEECH_KOKORO_REALTIME_ONNX_PATH for short-turn Kokoro test\n");
        return;
    }
    std::printf("  test_kokoro_short_turn_profile ... ");

    auto fast_config = speech_core::KokoroTts::Config::short_turn_3s(
        /*hw_accel=*/false);
    REQUIRE(fast_config.chunk_token_budget == 28);
    REQUIRE(fast_config.chunk_token_hard_cap == 33);
    REQUIRE(fast_config.max_safe_output_samples == 67200);

    auto inferred_short =
        speech_core::KokoroTts::Config::default_for_model_path(
            "/models/kokoro-e2e-realtime.onnx", /*hw_accel=*/false);
    REQUIRE(inferred_short.chunk_token_budget == 28);
    REQUIRE(inferred_short.chunk_token_hard_cap == 33);
    REQUIRE(inferred_short.max_safe_output_samples == 67200);

    auto inferred_full =
        speech_core::KokoroTts::Config::default_for_model_path(
            "/models/kokoro-e2e.onnx", /*hw_accel=*/false);
    REQUIRE(inferred_full.chunk_token_budget == 56);
    REQUIRE(inferred_full.chunk_token_hard_cap == 64);
    REQUIRE(inferred_full.max_safe_output_samples == 0);

    // The bool constructor is the public default path. With the official
    // realtime filename it must pick the 3.0 s guard without requiring an
    // Android-specific configuration call. This text fits the 3.5 s graph
    // but exceeds the 3.0 s guarded limit, so a split proves the default.
    speech_core::KokoroTts auto_profile_tts(
        model_env, dir + "/voices", dir, /*hw_accel=*/false);
    size_t auto_chunks = 0;
    size_t auto_finals = 0;
    auto_profile_tts.synthesize(
        "The package arrives tomorrow morning at nine.", "en",
        [&](const float*, size_t, bool is_final) {
            ++auto_chunks;
            if (is_final) ++auto_finals;
        });
    REQUIRE(auto_chunks >= 2);
    REQUIRE(auto_finals == 1);

    auto config = speech_core::KokoroTts::Config::short_turn_3p5s(
        /*hw_accel=*/false);
    REQUIRE(config.chunk_token_budget == 33);
    REQUIRE(config.chunk_token_hard_cap == 38);
    REQUIRE(config.max_safe_output_samples == 79200);

    speech_core::KokoroTts tts(
        model_env, dir + "/voices", dir, config);
    size_t chunks = 0;
    size_t finals = 0;
    size_t total_samples = 0;
    bool finite = true;
    // This phrase produces 82,200 raw samples: above the profile's 79,200
    // validated limit while still fitting its input-token hard cap. It must
    // therefore exercise the runtime output-length split/retry path.
    tts.synthesize("The package arrives tomorrow morning safely today.", "en",
        [&](const float* samples, size_t len, bool is_final) {
            ++chunks;
            if (is_final) ++finals;
            total_samples += len;
            for (size_t i = 0; i < len; ++i) {
                if (!std::isfinite(samples[i])) finite = false;
            }
        });

    REQUIRE(chunks >= 2);
    REQUIRE(finals == 1);
    REQUIRE(total_samples > 0);
    REQUIRE(finite);
    std::printf("ok (chunks=%zu samples=%zu)\n", chunks, total_samples);
}

// ---------------------------------------------------------------------------

void test_deepfilter(const std::string& dir) {
    std::string model = dir + "/deepfilter.onnx";
    std::string auxiliary = dir + "/deepfilter-auxiliary.bin";
    if (!file_exists(model)) {
        std::printf("  [skip] deepfilter.onnx not in %s\n", dir.c_str());
        return;
    }
    std::printf("  test_deepfilter ... ");

    speech_core::DeepFilterEnhancer enh(model,
                                        file_exists(auxiliary) ? auxiliary : std::string{},
                                        /*hw_accel=*/false);
    REQUIRE(enh.input_sample_rate() == 48000);

    // 1 second of low-amplitude noise at 48 kHz
    std::vector<float> noisy(48000);
    for (size_t i = 0; i < noisy.size(); ++i) {
        noisy[i] = 0.05f * std::sin(2.0f * kPi * 440.0f * static_cast<float>(i) / 48000.0f);
    }
    std::vector<float> clean(noisy.size(), 0.0f);
    enh.enhance(noisy.data(), noisy.size(), 48000, clean.data());

    // Output should not be all zeros and not contain NaN/Inf
    bool has_signal = false;
    bool has_nan = false;
    float peak = 0.0f;
    for (float v : clean) {
        if (std::isnan(v) || std::isinf(v)) { has_nan = true; break; }
        if (std::abs(v) > 1e-6f) has_signal = true;
        peak = std::max(peak, std::abs(v));
    }
    REQUIRE(!has_nan);
    REQUIRE(has_signal);
    // The previous broken STFT/ERB path produced peaks above 150 for this
    // 0.05-amplitude input while still satisfying the finite/nonzero smoke
    // checks. A speech enhancer must remain in a sane PCM range.
    REQUIRE(peak < 2.0f);

    std::printf("ok (peak=%.4f)\n", peak);
}

void test_deepfilter_streaming(const std::string& dir) {
    const std::string model = dir + "/deepfilter.onnx";
    if (!file_exists(model)) {
        std::printf("  [skip] deepfilter.onnx not in %s\n", dir.c_str());
        return;
    }
    speech_core::DeepFilterEnhancer enh(model, {}, false);
    REQUIRE(enh.stream_latency_samples() == 1920);
    REQUIRE(enh.flush_stream().empty());
    enh.enhance_stream(nullptr, 0, 48000, nullptr);
    float sample = 0.1f;
    bool bad_rate = false, bad_pointer = false;
    try { enh.enhance_stream(&sample, 1, 16000, &sample); }
    catch (const std::invalid_argument&) { bad_rate = true; }
    try { enh.enhance_stream(nullptr, 1, 48000, &sample); }
    catch (const std::invalid_argument&) { bad_pointer = true; }
    REQUIRE(bad_rate && bad_pointer);

    auto render = [&](const std::vector<float>& input, const std::vector<size_t>& chunks, bool in_place) {
        enh.reset();
        auto output = in_place ? input : std::vector<float>(input.size());
        size_t offset = 0, packet = 0;
        while (offset < input.size()) {
            const size_t count = (std::min)(chunks[packet++ % chunks.size()], input.size() - offset);
            enh.enhance_stream(in_place ? output.data() + offset : input.data() + offset,
                               count, 48000, output.data() + offset);
            offset += count;
        }
        auto tail = enh.flush_stream();
        output.insert(output.end(), tail.begin(), tail.end());
        return output;
    };
    auto max_error = [](const std::vector<float>& reference, const std::vector<float>& actual, size_t delay) {
        if (actual.size() != reference.size() + delay) return 100.0f;
        float error = 0;
        for (size_t i = 0; i < reference.size(); ++i) error = (std::max)(error, std::fabs(reference[i] - actual[i + delay]));
        return error;
    };
    const size_t delay = enh.stream_latency_samples();
    float worst_error = 0;
    for (size_t length : {size_t(1), size_t(479), size_t(480), size_t(481), size_t(960), size_t(1001), size_t(1217)}) {
        std::vector<float> input(length);
        for (size_t i = 0; i < length; ++i) input[i] = 0.2f * std::sin(2.0f * kPi * 437.0f * i / 48000.0f);
        std::vector<float> offline(length);
        enh.enhance(input.data(), length, 48000, offline.data());
        const auto whole = render(input, {length}, false);
        const auto packets = render(input, {1, 97, 512, 11}, true);
        REQUIRE(whole == packets);
        const float error = max_error(offline, packets, delay);
        REQUIRE(error < 2e-5f);
        worst_error = (std::max)(worst_error, error);
        REQUIRE(std::all_of(packets.begin(), packets.begin() + delay, [](float v) { return v == 0.0f; }));
        REQUIRE(enh.flush_stream().empty());
        bool closed = false;
        try { enh.enhance_stream(&sample, 1, 48000, &sample); }
        catch (const std::logic_error&) { closed = true; }
        REQUIRE(closed);
    }

    speech_core::WavData wav;
    REQUIRE(wav.load_mono(test_audio_path()));
    REQUIRE(wav.sample_rate > 0 && wav.samples.size() >= static_cast<size_t>(9 * wav.sample_rate));
    auto noisy = speech_core::Resampler::resample(wav.samples.data() + 5 * wav.sample_rate,
        static_cast<size_t>(4 * wav.sample_rate), wav.sample_rate, 48000);
    // Deterministic background noise avoids a tone-only quality regression test.
    uint32_t random = 147;
    for (auto& value : noisy) {
        random = random * UINT32_C(1664525) + UINT32_C(1013904223);
        value += 0.04f * (static_cast<float>(random >> 8) / 16777216.0f - 0.5f);
    }
    std::vector<float> offline(noisy.size());
    enh.enhance(noisy.data(), noisy.size(), 48000, offline.data());
    const auto whole = render(noisy, {noisy.size()}, false);
    for (const auto& chunks : std::vector<std::vector<size_t>>{{480}, {512}, {1536}, {4800}, {1, 511, 7, 1001}}) {
        const auto packets = render(noisy, chunks, false);
        REQUIRE(whole == packets);
        const float error = max_error(offline, packets, delay);
        REQUIRE(error < 2e-5f);
        worst_error = (std::max)(worst_error, error);
    }
    // Offline calls must be independent and must not disturb an active stream.
    enh.reset();
    std::vector<float> interleaved(noisy.size()), independent(noisy.size());
    const size_t first = 1001;
    enh.enhance_stream(noisy.data(), first, 48000, interleaved.data());
    bad_rate = false;
    bad_pointer = false;
    try { enh.enhance_stream(&sample, 1, 16000, &sample); }
    catch (const std::invalid_argument&) { bad_rate = true; }
    try { enh.enhance_stream(nullptr, 1, 48000, &sample); }
    catch (const std::invalid_argument&) { bad_pointer = true; }
    REQUIRE(bad_rate && bad_pointer);  // rejected calls must preserve history
    enh.enhance(noisy.data(), noisy.size(), 48000, independent.data());
    REQUIRE(independent == offline);
    enh.enhance_stream(noisy.data() + first, noisy.size() - first, 48000, interleaved.data() + first);
    const auto tail = enh.flush_stream();
    interleaved.insert(interleaved.end(), tail.begin(), tail.end());
    REQUIRE(interleaved == whole);

    // Reset discards partially filled hops, delayed PCM, GRUs, and norm state.
    enh.reset();
    std::vector<float> discarded(1001);
    enh.enhance_stream(noisy.data(), discarded.size(), 48000, discarded.data());
    enh.reset();
    std::vector<float> after_reset(noisy.size());
    enh.enhance_stream(noisy.data(), noisy.size(), 48000, after_reset.data());
    const auto reset_tail = enh.flush_stream();
    after_reset.insert(after_reset.end(), reset_tail.begin(), reset_tail.end());
    REQUIRE(after_reset == whole);

    // The offline ORT loader accepts UTF-8 paths; the streaming loader must too.
    wav_test::TemporaryDirectory temporary("deepfilter-stream");
    const auto utf8_path = temporary.path / std::filesystem::u8path(u8"deepfilter-\u97f3\u58f0.onnx");
    std::filesystem::copy_file(std::filesystem::u8path(model), utf8_path);
    std::vector<float> short_offline(first);
    enh.enhance(noisy.data(), first, 48000, short_offline.data());
    {
        speech_core::DeepFilterEnhancer utf8(utf8_path.u8string(), {}, false);
        std::vector<float> output(first);
        utf8.enhance_stream(noisy.data(), first, 48000, output.data());
        const auto utf8_tail = utf8.flush_stream();
        output.insert(output.end(), utf8_tail.begin(), utf8_tail.end());
        REQUIRE(max_error(short_offline, output, delay) < 2e-5f);
    }
    // A harmless ModelProto doc_string changes the file layout. It remains a
    // valid batch model but must not be used with the pinned external offsets.
    {
        std::ofstream annotated(utf8_path, std::ios::binary | std::ios::app);
        annotated.put('\x32');  // ModelProto.doc_string, length-delimited
        annotated.put('\x0b');
        annotated.write("stream-test", 11);
        REQUIRE(annotated.good());
    }
    speech_core::DeepFilterEnhancer variant(utf8_path.u8string(), {}, false);
    std::vector<float> output(first);
    variant.enhance(noisy.data(), first, 48000, output.data());
    REQUIRE(output == short_offline);
    bool unsupported = false;
    try { variant.enhance_stream(noisy.data(), first, 48000, output.data()); }
    catch (const std::runtime_error& error) {
        unsupported = std::string(error.what()).find("published") != std::string::npos;
    }
    REQUIRE(unsupported);
    std::printf("  test_deepfilter_streaming ... ok (offline max error=%.3g, packet invariance exact)\n", worst_error);
}

// ---------------------------------------------------------------------------

void test_deepfilter_rust_streaming(const std::string& dir) {
    const auto model_directory = std::filesystem::u8path(dir) / "deepfilter-rust";
    if (!std::filesystem::exists(model_directory / "enc.onnx")) {
        std::printf("  [skip] official Rust bundle not in %s/deepfilter-rust\n", dir.c_str());
        return;
    }
    const auto fixture_directory = std::filesystem::u8path(test_audio_path()).parent_path() / "deepfilter_rust";
    auto read_pcm = [](const std::filesystem::path& path) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file.is_open()) throw std::runtime_error("Missing Rust PCM fixture: " + path.u8string());
        const std::streamoff bytes = file.tellg();
        if (bytes <= 0 || bytes % 4 != 0) throw std::runtime_error("Invalid Rust PCM fixture size");
        std::vector<unsigned char> data(static_cast<size_t>(bytes));
        file.seekg(0);
        file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
        if (!file.good()) throw std::runtime_error("Truncated Rust PCM fixture");
        std::vector<float> pcm(data.size() / 4);
        for (size_t i = 0; i < pcm.size(); ++i) {
            const uint32_t bits = static_cast<uint32_t>(data[4*i]) | (static_cast<uint32_t>(data[4*i+1]) << 8) |
                                  (static_cast<uint32_t>(data[4*i+2]) << 16) | (static_cast<uint32_t>(data[4*i+3]) << 24);
            std::memcpy(&pcm[i], &bits, 4);
            if (!std::isfinite(pcm[i])) throw std::runtime_error("Non-finite Rust PCM fixture");
        }
        return pcm;
    };
    const auto input = read_pcm(fixture_directory / "input.f32");
    REQUIRE(input.size() == 50477);
    speech_core::DeepFilterEnhancer enh(dir + "/deepfilter.onnx", {}, false);
    auto render_pcm = [&](const std::vector<float>& source, const std::vector<size_t>& packets, bool in_place) {
        enh.reset();
        auto output = in_place ? source : std::vector<float>(source.size());
        size_t offset = 0, packet = 0;
        while (offset < source.size()) {
            const size_t count = (std::min)(packets[packet++ % packets.size()], source.size() - offset);
            enh.enhance_stream(in_place ? output.data() + offset : source.data() + offset,
                               count, 48000, output.data() + offset);
            offset += count;
        }
        const auto tail = enh.flush_stream();
        if (tail.size() != enh.stream_latency_samples()) throw std::runtime_error("Incorrect Rust tail length");
        output.insert(output.end(), tail.begin(), tail.end());
        return output;
    };
    auto render = [&](const std::vector<size_t>& packets, bool in_place) {
        return render_pcm(input, packets, in_place);
    };
    std::vector<float> offline(input.size());
    enh.enhance(input.data(), input.size(), 48000, offline.data());
    const auto compatible = render({512}, false);
    struct Case { const char* name; speech_core::DeepFilterRustStreamingOptions options; };
    const Case cases[] = {
        {"default", {}}, {"cli", {-15,35,35,0,100}}, {"post_filter", {-10,30,20,0.02f,100}},
        {"limited", {-10,30,20,0.02f,12}}, {"passthrough", {-10,30,20,0,0}},
        {"erb_only", {-100,100,-100,0,100}}, {"clean", {-100,-100,-100,0.02f,100}},
        {"zero_mask", {100,100,100,0.02f,100}},
    };
    float worst = 0.0f;
    std::vector<float> limited;
    for (const auto& test : cases) {
        enh.enable_rust_streaming(model_directory.u8string(), test.options);
        REQUIRE(enh.stream_latency_samples() == (std::fabs(test.options.attenuation_limit_db) < 0.01f ? 480 : 1920));
        REQUIRE(enh.flush_stream().empty());
        const auto expected = read_pcm(fixture_directory / (std::string(test.name) + ".f32"));
        const auto whole = render({input.size()}, false);
        if (std::string(test.name) == "limited") limited = whole;
        const auto packets = render({1,161,480,512,7,1001}, true);
        REQUIRE(whole == packets);
        REQUIRE(whole.size() == expected.size());
        float error = 0.0f;
        for (size_t i = 0; i < whole.size(); ++i) {
            REQUIRE(std::isfinite(whole[i]));
            error = (std::max)(error, std::fabs(whole[i] - expected[i]));
        }
        REQUIRE(error < 2e-5f);
        worst = (std::max)(worst, error);
        REQUIRE(enh.flush_stream().empty());
        float sample = 0.1f;
        bool closed = false;
        try { enh.enhance_stream(&sample, 1, 48000, &sample); }
        catch (const std::logic_error&) { closed = true; }
        REQUIRE(closed);
        enh.reset();
        std::vector<float> discarded(1001);
        enh.enhance_stream(input.data(), discarded.size(), 48000, discarded.data());
        REQUIRE(render({97,512}, false) == whole);  // reset partially filled hops and all histories
        std::printf("  Rust parity %s: max error %.3g\n", test.name, error);
    }
    // Both signs of attenuation dB have the same meaning upstream.
    enh.enable_rust_streaming(model_directory.u8string(), {-10,30,20,0.02f,-12});
    REQUIRE(render({512}, false) == limited);
    enh.enable_rust_streaming(model_directory.u8string(), {-15,35,35,0,100});
    const auto short_input = read_pcm(fixture_directory / "short_input.f32");
    REQUIRE(short_input.size() == 481);
    for (size_t length : {size_t(1), size_t(479), size_t(480), size_t(481)}) {
        const std::vector<float> source(short_input.begin(), short_input.begin() + length);
        const auto expected = read_pcm(fixture_directory / ("short_" + std::to_string(length) + ".f32"));
        const auto actual = render_pcm(source, {1,97,512}, true);
        REQUIRE(actual.size() == expected.size());
        for (size_t i = 0; i < actual.size(); ++i) {
            REQUIRE(std::isfinite(actual[i]) && std::fabs(actual[i] - expected[i]) < 2e-5f);
        }
    }

    // Rejected calls and configurations must not discard an active stream.
    enh.enable_rust_streaming(model_directory.u8string());
    const auto reference = render({input.size()}, false);
    enh.reset();
    std::vector<float> interleaved(input.size());
    enh.enhance_stream(input.data(), 1001, 48000, interleaved.data());
    std::vector<float> independent(input.size());
    enh.enhance(input.data(), input.size(), 48000, independent.data());
    REQUIRE(independent == offline);
    bool rejected = false;
    auto invalid = speech_core::DeepFilterRustStreamingOptions{};
    invalid.post_filter_beta = -0.02f;
    try { enh.enable_rust_streaming(model_directory.u8string(), invalid); }
    catch (const std::invalid_argument&) { rejected = true; }
    REQUIRE(rejected);
    rejected = false;
    const float nonfinite[] = {0.1f, std::numeric_limits<float>::quiet_NaN()};
    float temporary_output[2];
    try { enh.enhance_stream(nonfinite, 2, 48000, temporary_output); }
    catch (const std::invalid_argument&) { rejected = true; }
    REQUIRE(rejected);
    wav_test::TemporaryDirectory temporary("deepfilter-rust");
    const auto unicode_directory = temporary.path / std::filesystem::u8path(u8"models-\u97f3\u58f0");
    std::filesystem::create_directory(unicode_directory);
    for (const char* filename : {"enc.onnx", "erb_dec.onnx", "df_dec.onnx"}) {
        std::filesystem::copy_file(model_directory / filename, unicode_directory / filename);
    }
    const auto changed_path = unicode_directory / "df_dec.onnx";
    { std::ofstream changed(changed_path, std::ios::binary | std::ios::app); changed.put('\0'); }
    rejected = false;
    try { enh.enable_rust_streaming(unicode_directory.u8string()); }
    catch (const std::runtime_error&) { rejected = true; }
    REQUIRE(rejected);  // a later graph failure must release earlier sessions and preserve the active stream
    enh.enhance_stream(input.data() + 1001, input.size() - 1001, 48000, interleaved.data() + 1001);
    const auto tail = enh.flush_stream();
    interleaved.insert(interleaved.end(), tail.begin(), tail.end());
    REQUIRE(interleaved == reference);
    std::filesystem::copy_file(model_directory / "df_dec.onnx", changed_path,
                               std::filesystem::copy_options::overwrite_existing);
    enh.enable_rust_streaming(unicode_directory.u8string());
    REQUIRE(render({512}, false) == reference);
    enh.disable_rust_streaming();
    REQUIRE(render({512}, false) == compatible);
    std::printf("  test_deepfilter_rust_streaming ... ok (Rust max error=%.3g, packet invariance exact)\n", worst);
}

void test_sidon_restorer(const std::string& dir) {
    std::string predictor = dir + "/sidon-predictor.onnx";
    std::string vocoder = dir + "/sidon-vocoder.onnx";
    if (!file_exists(predictor) || !file_exists(vocoder)) {
        std::printf("  [skip] sidon files not in %s\n", dir.c_str());
        return;
    }
    std::printf("  test_sidon_restorer ... ");

    speech_core::OnnxSidonRestorer rest(predictor, vocoder, /*hw_accel=*/false);
    REQUIRE(rest.input_sample_rate() == 16000);
    REQUIRE(rest.output_sample_rate() == 48000);

    // ~1 second of a tone mix at 16 kHz (the model's input rate).
    std::vector<float> in(16000);
    for (size_t i = 0; i < in.size(); ++i) {
        const float t = static_cast<float>(i) / 16000.0f;
        in[i] = 0.4f * std::sin(2.0f * kPi * 220.0f * t)
              + 0.2f * std::sin(2.0f * kPi * 880.0f * t);
    }

    std::vector<float> out = rest.restore(in.data(), in.size(), 16000);

    // Restoration upsamples 16 kHz -> 48 kHz, so expect ~3x the samples.
    REQUIRE(!out.empty());
    REQUIRE(out.size() > in.size() * 2);

    bool has_signal = false, has_nan = false;
    for (float v : out) {
        if (std::isnan(v) || std::isinf(v)) { has_nan = true; break; }
        if (std::abs(v) > 1e-6f) has_signal = true;
    }
    REQUIRE(!has_nan);
    REQUIRE(has_signal);

    // --- 48 kHz output-length contract ---------------------------------------
    // The DAC vocoder upsamples by a fixed ×960 over the (×2-stacked) frame
    // count, and the SeamlessM4T front-end emits T = floor(num_frames/2) with
    // num_frames = 1 + (samples-400)/160. So output samples ≈ T * 960. For
    // 16000 input samples: num_frames = 98, T = 49, expected ≈ 47040. Allow a
    // small slack for the vocoder's edge handling.
    {
        const int num_frames = 1 + static_cast<int>((in.size() - 400) / 160);
        const int Texp = num_frames / 2;
        const size_t expected = static_cast<size_t>(Texp) * 960;
        const double ratio = static_cast<double>(out.size()) / expected;
        REQUIRE(ratio > 0.95 && ratio < 1.05);
    }

    // --- resample-to-16k path -------------------------------------------------
    // Feed the SAME audio resampled to 48 kHz. The restorer must resample down
    // to its 16 kHz front-end internally and produce a comparable 48 kHz length
    // (same underlying ~1 s of content -> same frame count within slack).
    {
        auto in_48k = speech_core::Resampler::resample(
            in.data(), in.size(), 16000, 48000);
        REQUIRE(!in_48k.empty());
        auto out_48in = rest.restore(in_48k.data(), in_48k.size(), 48000);
        REQUIRE(!out_48in.empty());
        const double ratio = static_cast<double>(out_48in.size()) / out.size();
        REQUIRE(ratio > 0.95 && ratio < 1.05);
        for (float v : out_48in) REQUIRE(std::isfinite(v));
    }

    // --- error / degenerate-input handling -----------------------------------
    // Null pointer and zero length must return empty, never crash.
    REQUIRE(rest.restore(nullptr, 0, 16000).empty());
    REQUIRE(rest.restore(in.data(), 0, 16000).empty());
    // A clip shorter than one analysis frame yields no features -> empty.
    {
        std::vector<float> tiny(200, 0.1f);
        REQUIRE(rest.restore(tiny.data(), tiny.size(), 16000).empty());
    }

    // --- EnhancerInterface adapter: equal-rate, equal-length, in-place --------
    // as_enhancer() resamples the 48 kHz restoration back down to the caller's
    // rate and writes EXACTLY `length` samples (truncate / zero-pad). Contract:
    // input_sample_rate() == 16000, output buffer fully written, finite values.
    {
        auto enh = rest.as_enhancer();
        REQUIRE(enh != nullptr);
        REQUIRE(enh->input_sample_rate() == 16000);

        std::vector<float> adapted(in.size(), -42.0f);  // sentinel
        enh->enhance(in.data(), in.size(), 16000, adapted.data());
        // Every sample must have been written (no sentinel survivors) and finite.
        bool any_sentinel = false, adapter_signal = false;
        for (float v : adapted) {
            REQUIRE(std::isfinite(v));
            if (v == -42.0f) any_sentinel = true;
            if (std::abs(v) > 1e-6f) adapter_signal = true;
        }
        REQUIRE(!any_sentinel);
        REQUIRE(adapter_signal);
    }

    std::printf("ok (%zu in -> %zu out @ 48k)\n", in.size(), out.size());
}

// ---------------------------------------------------------------------------
// Roundtrip: Kokoro TTS → resample 24→16 kHz → Parakeet STT
//
// Catches end-to-end issues that the per-model smoke tests miss:
//   - Phonemizer BOS/EOS misalignment (kokoro_phonemizer.h:23-28 documents a
//     past bug where "Hello world" came back as "I wrote")
//   - Vocab ID off-by-ones in either model
//   - Sample-rate / Hz mismatch between TTS output and STT input
//   - Voice file loading failures producing silent or distorted audio
// ---------------------------------------------------------------------------

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
        [](unsigned char c) { return std::tolower(c); });
    return s;
}

void test_kokoro_parakeet_roundtrip(const std::string& dir) {
    std::string kokoro_model = dir + "/kokoro-e2e.onnx";
    std::string parakeet_enc = dir + "/parakeet-encoder-int8.onnx";
    std::string parakeet_dec = dir + "/parakeet-decoder-joint-int8.onnx";
    std::string parakeet_vocab = dir + "/vocab.json";
    if (!file_exists(kokoro_model) || !file_exists(parakeet_enc)
        || !file_exists(parakeet_dec) || !file_exists(parakeet_vocab)
        || !file_exists(dir + "/vocab_index.json"))
    {
        std::printf("  [skip] roundtrip needs both kokoro and parakeet files in %s\n", dir.c_str());
        return;
    }
    std::printf("  test_kokoro_parakeet_roundtrip ... ");

    speech_core::KokoroTts tts(kokoro_model, dir + "/voices", dir, /*hw_accel=*/false);
    speech_core::ParakeetStt stt(parakeet_enc, parakeet_dec, parakeet_vocab, /*hw_accel=*/false);

    // Full sentences rather than a two-word greeting: "Hello world." is too
    // short to transcribe reliably and flips between the right words and
    // unrelated ones on small audio differences. Three keywords carry the /eI/
    // diphthong (today, name, play), which the phonemizer writes as "A" and
    // which a wrong token table garbles first.
    struct Sentence { const char* text; const char* keyword_a; const char* keyword_b; };
    const Sentence sentences[] = {
        {"The weather is nice today, so we will take a walk in the park.", "today", "park"},
        {"Please set a timer for ten minutes.", "timer", "minutes"},
        {"My name is Kate and I live in a small apartment.", "name", "apartment"},
        {"Can you play some music?", "play", "music"},
    };
    int matched = 0;
    for (const auto& s : sentences) {
        std::vector<float> audio_24k;
        tts.synthesize(s.text, "en",
            [&](const float* samples, size_t len, bool /*is_final*/) {
                audio_24k.insert(audio_24k.end(), samples, samples + len);
            });
        REQUIRE(!audio_24k.empty());

        // Kokoro outputs 24 kHz, Parakeet expects 16 kHz.
        auto audio_16k = speech_core::Resampler::resample(
            audio_24k.data(), audio_24k.size(), 24000, 16000);
        REQUIRE(!audio_16k.empty());

        auto result = stt.transcribe(audio_16k.data(), audio_16k.size(), 16000);
        std::string transcript = to_lower(result.text);
        matched += (transcript.find(s.keyword_a) != std::string::npos ? 1 : 0)
                 + (transcript.find(s.keyword_b) != std::string::npos ? 1 : 0);
        std::printf("\n    \"%s\" -> \"%s\"", s.text, result.text.c_str());
    }
    std::printf("\n    matched=%d/8 ", matched);
    // Content-word check; strict equality is too brittle (TTS adds pauses,
    // STT writes numbers as digits). Six of eight tolerates two misses; a
    // broken model, voice or token table loses most of the keywords.
    REQUIRE(matched >= 6);
    std::printf("ok\n");
}

// German Kokoro voice (soniqo/Kokoro-82M-German-*-ONNX) -> Canary 180M Flash
// (German) round-trip. The German bundle ships its own vocab_index.json,
// dict_de.json and a single voice; SPEECH_KOKORO_GERMAN_DIR overrides the
// default <dir>/kokoro-german location.
void test_kokoro_german_roundtrip(const std::string& dir) {
    const char* override_dir = std::getenv("SPEECH_KOKORO_GERMAN_DIR");
    const std::string de_dir = override_dir ? override_dir : dir + "/kokoro-german";
    const std::string kokoro_model = de_dir + "/kokoro-e2e-realtime.onnx";
    const std::string canary_root = dir + "/canary-180m-flash";
    const std::string canary_enc = canary_root + "/canary-encoder-int8.onnx";
    const std::string canary_dec = canary_root + "/canary-decoder-int8.onnx";
    const std::string canary_vocab = canary_root + "/vocab.json";
    if (!file_exists(kokoro_model) || !file_exists(de_dir + "/vocab_index.json")
        || !file_exists(de_dir + "/dict_de.json")) {
        std::printf("  [skip] German Kokoro bundle not in %s\n", de_dir.c_str());
        return;
    }
    std::printf("  test_kokoro_german_roundtrip ... ");

    // A German-only bundle has no af_heart: the constructor must settle on
    // the bundle's single voice, and "de" must keep it.
    speech_core::KokoroTts tts(kokoro_model, de_dir + "/voices", de_dir, /*hw_accel=*/false);
    REQUIRE(tts.output_sample_rate() == 24000);

    struct Sentence { const char* text; const char* keyword_a; const char* keyword_b; };
    const Sentence sentences[] = {
        {"Guten Tag, wie geht es Ihnen?", "guten", "tag"},
        {"Die Bücher liegen auf dem großen Tisch.", "bücher", "tisch"},
        {"Am 3. Oktober fahren wir um 18:30 Uhr nach Berlin.", "oktober", "berlin"},
    };
    std::vector<std::vector<float>> clips;
    for (const auto& s : sentences) {
        std::vector<float> audio_24k;
        bool got_final = false;
        tts.synthesize(s.text, "de", [&](const float* samples, size_t len, bool is_final) {
            audio_24k.insert(audio_24k.end(), samples, samples + len);
            if (is_final) got_final = true;
        });
        REQUIRE(got_final);
        // Each sentence is a short reply: at least half a second of speech,
        // finite and within the fixed-point range.
        REQUIRE(audio_24k.size() > 12000);
        for (float v : audio_24k) REQUIRE(std::isfinite(v) && std::abs(v) <= 1.0f);
        clips.push_back(std::move(audio_24k));
    }

    if (!file_exists(canary_enc) || !file_exists(canary_dec) || !file_exists(canary_vocab)) {
        std::printf("ok (synthesis only; canary ONNX bundle not in %s)\n", canary_root.c_str());
        return;
    }

    speech_core::OnnxCanaryStt::Config cfg;
    cfg.language = "de";
    cfg.target_language = "de";
    speech_core::OnnxCanaryStt stt(canary_enc, canary_dec, canary_vocab, cfg, /*hw_accel=*/false);
    int matched = 0;
    for (size_t i = 0; i < clips.size(); ++i) {
        auto audio_16k = speech_core::Resampler::resample(
            clips[i].data(), clips[i].size(), 24000, 16000);
        auto result = stt.transcribe(audio_16k.data(), audio_16k.size(), 16000);
        std::string transcript = to_lower(result.text);
        const bool a = transcript.find(sentences[i].keyword_a) != std::string::npos;
        const bool b = transcript.find(sentences[i].keyword_b) != std::string::npos;
        matched += (a ? 1 : 0) + (b ? 1 : 0);
        std::printf("\n    \"%s\" -> \"%s\"", sentences[i].text, result.text.c_str());
    }
    std::printf("\n    matched=%d/6 ", matched);
    // Content-word check, as in the English round-trip: each sentence should
    // surface at least one of its two keywords on average.
    REQUIRE(matched >= 3);
    std::printf("ok\n");
}

void test_onnx_engine_provider_resolution(const std::string& /*dir*/) {
    std::printf("  test_onnx_engine_provider_resolution ... ");
    auto& engine = OnnxEngine::get();
    REQUIRE(engine.api() != nullptr);
    REQUIRE(engine.has_gpu_provider() == false);
    std::printf("ok\n");
}

// ---------------------------------------------------------------------------
// VoxCPM2 tokenizer parity — independent of the ONNX graphs, but lives in the
// ONNX test binary because speech_core_models owns the shared tokenizer in
// ONNX-only builds.
// ---------------------------------------------------------------------------

void test_voxcpm2_tokenizer(const std::string& /*dir*/) {
    OnnxVoxCPM2Bundle bundle = onnx_voxcpm2_bundle();
    if (!file_exists(bundle.tokenizer)) {
        std::printf("  [skip] tokenizer.json not in %s "
                    "(set SPEECH_VOXCPM2_ONNX_DIR to override)\n",
                    bundle.dir.c_str());
        return;
    }
    REQUIRE(speech_core_test::run_voxcpm2_tokenizer_reference_cases(bundle.tokenizer));
}

// ---------------------------------------------------------------------------
// ONNX VoxCPM2 load smoke — constructs the wrapper from the random-init
// exported graphs at /tmp/voxcpm2-onnx/ (the tiny-init export, used
// until the real-weights text_prefill export lands).
// Skips cleanly when the bundle isn't present so CI stays green.
// ---------------------------------------------------------------------------

void test_onnx_voxcpm2_load(const std::string& /*dir*/) {
    OnnxVoxCPM2Bundle bundle = onnx_voxcpm2_bundle();
    if (!bundle.complete()) {
        std::printf("  [skip] ONNX VoxCPM2 bundle not in %s "
                    "(set SPEECH_VOXCPM2_ONNX_DIR to override)\n",
                    bundle.dir.c_str());
        return;
    }
    std::printf("  test_onnx_voxcpm2_load [%s] ... ",
                bundle.has_split() ? "split" : "unified");

    // Phase 1 (always): construct + introspect. Confirms all four ORT
    // sessions load, the tokenizer parses, and the I/O introspection paths
    // don't throw.
    auto tts = make_onnx_voxcpm2_tts(bundle, /*hw_accel=*/false);
    REQUIRE(tts->output_sample_rate() == 48000);
    REQUIRE(tts->max_text_tokens() > 0);
    REQUIRE(!tts->has_reference());

    // Phase 2 (production-config only): exercise the runtime audio paths
    // end-to-end with set_reference + a few AR steps + at least one
    // audio_decoder Run. We gate on max_text_tokens() >= 256 because the
    // tiny shape-validation bundle is exported with
    // max_text=32 (kFeatDim=16, kHidden=128) — those tensor dims would
    // mismatch the C++ wrapper's production constants (kFeatDim=64,
    // kPatchSize=4, kHidden=2048; see litert_voxcpm2_tts.h:139-160).
    // A real-weights export from openbmb/VoxCPM2 keeps max_text=512.
    if (tts->max_text_tokens() < 256) {
        std::printf("ok (max_text=%d, tiny config — skip runtime audio test)\n",
                    tts->max_text_tokens());
        return;
    }
    // Encoder Run: short 220 Hz ramp as reference clip.
    std::vector<float> ref(16000 * 2, 0.0f);
    for (size_t i = 0; i < ref.size(); ++i) {
        ref[i] = 0.05f * std::sin(2.0f * kPi * 220.0f * static_cast<float>(i) / 16000.0f);
    }
    tts->set_reference(ref.data(), ref.size(), 16000);
    tts->set_reference_transcript("This is the exact reference sentence.");
    REQUIRE(tts->has_reference());

    // Decoder Run: cap the AR loop tight so the test stays bounded.
    tts->set_seed(4242);
    tts->set_max_steps(16);
    tts->set_min_steps_before_stop(0);
    size_t samples = 0;
    bool got_final = false;
    bool any_nonfinite = false;
    tts->synthesize("hi", "en",
        [&](const float* s, size_t n, bool is_final) {
            samples += n;
            if (is_final) got_final = true;
            for (size_t i = 0; i < n; ++i) {
                if (!std::isfinite(s[i])) any_nonfinite = true;
            }
        });
    REQUIRE(got_final);
    REQUIRE(samples > 0);
    REQUIRE(!any_nonfinite);

    std::printf("ok (max_text=%d production tokens=%d samples=%zu)\n",
                tts->max_text_tokens(), tts->tokens_generated(), samples);
}

void test_onnx_cosyvoice3_load(const std::string& /*dir*/) {
    const char* override_dir = std::getenv("SPEECH_COSYVOICE3_ONNX_DIR");
    std::string cosy_dir = override_dir ? override_dir : "/tmp/cosyvoice3-onnx-bundle";
    const std::string prefill = cosy_dir + "/llm_prefill.onnx";
    const std::string step = cosy_dir + "/llm_step.onnx";
    const std::string flow = cosy_dir + "/flow_frontend.onnx";
    const std::string estimator = cosy_dir + "/flow.decoder.estimator.fp32.onnx";
    const std::string hift = cosy_dir + "/hift.onnx";
    const std::string vocab = cosy_dir + "/CosyVoice-BlankEN/vocab.json";
    const std::string merges = cosy_dir + "/CosyVoice-BlankEN/merges.txt";
    if (!file_exists(prefill) || !file_exists(step) || !file_exists(flow)
        || !file_exists(estimator) || !file_exists(hift)
        || !file_exists(vocab) || !file_exists(merges)) {
        std::printf("  [skip] ONNX CosyVoice3 bundle not in %s "
                    "(set SPEECH_COSYVOICE3_ONNX_DIR to override)\n",
                    cosy_dir.c_str());
        return;
    }
    std::printf("  test_onnx_cosyvoice3_load ... ");
    speech_core::OnnxCosyVoice3Tts tts(cosy_dir, /*hw_accel=*/false);
    REQUIRE(tts.output_sample_rate() == 24000);
    REQUIRE(!tts.has_conditioning());
    tts.set_flow_steps(6);
    REQUIRE(tts.flow_steps() == 6);
    tts.set_flow_steps(0);
    REQUIRE(tts.flow_steps() == 1);
    tts.set_cfg_rate(0.0f);
    REQUIRE(tts.cfg_rate() == 0.0f);
    tts.set_cfg_rate(0.7f);
    REQUIRE(tts.cfg_rate() > 0.69f && tts.cfg_rate() < 0.71f);

    speech_core::OnnxCosyVoice3Tts::Conditioning c;
    c.prompt_text_ids = {1446, 525, 264, 10950, 17847, 13, 151646};
    c.llm_prompt_speech_tokens = {1, 2, 3, 4};
    c.flow_prompt_speech_tokens = {1, 2, 3, 4};
    c.prompt_speech_feat_frames = 4;
    c.prompt_speech_feat.assign(4 * 80, 0.0f);
    c.embedding.assign(192, 0.0f);
    auto blob = speech_core::OnnxCosyVoice3Tts::encode_conditioning_blob(c);
    auto decoded = speech_core::OnnxCosyVoice3Tts::decode_conditioning_blob(
        blob.data(), blob.size());
    REQUIRE(decoded.prompt_text_ids == c.prompt_text_ids);
    REQUIRE(decoded.llm_prompt_speech_tokens == c.llm_prompt_speech_tokens);
    REQUIRE(decoded.flow_prompt_speech_tokens == c.flow_prompt_speech_tokens);
    REQUIRE(decoded.prompt_speech_feat.size() == c.prompt_speech_feat.size());
    REQUIRE(decoded.embedding.size() == c.embedding.size());
    tts.set_conditioning(std::move(decoded));
    REQUIRE(tts.has_conditioning());
    if (std::getenv("SPEECH_COSYVOICE3_E2E")) {
        tts.set_seed(1986);
        tts.set_max_steps(8);
        size_t samples = 0;
        bool got_final = false;
        bool any_nonfinite = false;
        tts.synthesize("hi", "",
            [&](const float* s, size_t n, bool is_final) {
                samples += n;
                if (is_final) got_final = true;
                for (size_t i = 0; i < n; ++i) {
                    if (!std::isfinite(s[i])) any_nonfinite = true;
                }
            });
        REQUIRE(got_final);
        REQUIRE(samples > 0);
        REQUIRE(!any_nonfinite);
        REQUIRE(tts.prefill_ms() >= 0);
        REQUIRE(tts.ar_ms() >= 0);
        REQUIRE(tts.audio_decode_ms() >= 0);
        REQUIRE(tts.flow_frontend_ms() >= 0);
        REQUIRE(tts.flow_estimator_ms() >= 0);
        REQUIRE(tts.hift_ms() >= 0);
        std::printf("ok (e2e samples=%zu tokens=%d)\n",
                    samples, tts.tokens_generated());
    } else {
        std::printf("ok\n");
    }
}

// ---------------------------------------------------------------------------
// VoxCPM2 ONNX → Parakeet ORT round-trip — mirrors test_kokoro_parakeet_roundtrip.
// Synthesizes the pangram via the ONNX VoxCPM2 wrapper, resamples to 16 kHz,
// and asserts ≥ 4 of the 6 content words land in the Parakeet ORT transcript.
// Same gating as test_onnx_voxcpm2_load (production config required).
// ---------------------------------------------------------------------------

void test_onnx_voxcpm2_parakeet_roundtrip(const std::string& dir) {
    OnnxVoxCPM2Bundle bundle = onnx_voxcpm2_bundle();
    std::string parakeet_enc  = dir + "/parakeet-encoder-int8.onnx";
    std::string parakeet_dec  = dir + "/parakeet-decoder-joint-int8.onnx";
    std::string parakeet_voc  = dir + "/vocab.json";

    if (!bundle.complete()
        || !file_exists(parakeet_enc) || !file_exists(parakeet_dec)
        || !file_exists(parakeet_voc))
    {
        std::printf("  [skip] roundtrip needs VoxCPM2 ONNX bundle + parakeet\n");
        return;
    }

    auto tts = make_onnx_voxcpm2_tts(bundle, /*hw_accel=*/true);
    if (tts->max_text_tokens() < 256) {
        std::printf("  [skip] roundtrip needs production-config VoxCPM2 bundle "
                    "(max_text=%d)\n", tts->max_text_tokens());
        return;
    }
    std::printf("  test_onnx_voxcpm2_parakeet_roundtrip [%s] ... ",
                bundle.has_split() ? "split" : "unified");

    tts->set_seed(4242);
    tts->set_max_steps(128);
    tts->set_min_steps_before_stop(32);

    const std::string phrase = "The quick brown fox jumps over the lazy dog";
    std::vector<float> audio_48k;
    bool got_final = false;
    tts->synthesize(phrase, "en",
        [&](const float* s, size_t n, bool is_final) {
            if (s && n) audio_48k.insert(audio_48k.end(), s, s + n);
            if (is_final) got_final = true;
        });
    REQUIRE(got_final);
    REQUIRE(!audio_48k.empty());

    auto audio_16k = speech_core::Resampler::resample(
        audio_48k.data(), audio_48k.size(), 48000, 16000);
    REQUIRE(!audio_16k.empty());

    speech_core::ParakeetStt stt(parakeet_enc, parakeet_dec, parakeet_voc,
                                  /*hw_accel=*/true);
    auto result = stt.transcribe(audio_16k.data(), audio_16k.size(), 16000);

    std::string lower = to_lower(result.text);
    const char* words[] = {"quick", "brown", "fox", "jumps", "lazy", "dog"};
    int matched = 0;
    for (const char* w : words) {
        if (lower.find(w) != std::string::npos) ++matched;
    }
    std::printf("tokens=%d text=\"%s\" matched=%d/6 ",
                tts->tokens_generated(), result.text.c_str(), matched);
    REQUIRE(matched >= 4);
    std::printf("ok\n");
}

// ---------------------------------------------------------------------------
// VoxCPM2 ONNX → Parakeet WER corpus — runs the same TTS-ASR roundtrip over
// 15 short clean-English phrases and reports per-phrase + aggregate WER.
// Lets us quantify how much INT8 quantization on the LM graphs degrades the
// synthesis vs an FP32 reference. ALSO dumps the synthesized WAVs to
// $SPEECH_VOXCPM2_WAV_DUMP (when set) so an independent ASR (e.g. sherpa
// Whisper-tiny) can verify Parakeet isn't being uniquely tolerant of any
// quantization artefacts.
//
// Gated on production-config bundle (same gate as the single-phrase
// roundtrip). Always passes if mean WER < 0.25; the wrapper-quality smoke
// test is `matched >= 4 of 6` on the pangram, which this corpus tightens.
// ---------------------------------------------------------------------------

static int levenshtein_word_distance(const std::vector<std::string>& a,
                                     const std::vector<std::string>& b) {
    const int n = (int)a.size(), m = (int)b.size();
    std::vector<std::vector<int>> dp(n + 1, std::vector<int>(m + 1, 0));
    for (int i = 0; i <= n; ++i) dp[i][0] = i;
    for (int j = 0; j <= m; ++j) dp[0][j] = j;
    for (int i = 1; i <= n; ++i) {
        for (int j = 1; j <= m; ++j) {
            int cost = (a[i-1] == b[j-1]) ? 0 : 1;
            int del_ = dp[i-1][j] + 1;
            int ins_ = dp[i][j-1] + 1;
            int sub_ = dp[i-1][j-1] + cost;
            int best = del_ < ins_ ? del_ : ins_;
            dp[i][j] = best < sub_ ? best : sub_;
        }
    }
    return dp[n][m];
}

static std::vector<std::string> tokenize_lower(const std::string& s) {
    std::string lower = to_lower(s);
    std::vector<std::string> toks;
    std::string cur;
    for (char c : lower) {
        if (std::isalnum((unsigned char)c) || c == '\'') {
            cur.push_back(c);
        } else if (!cur.empty()) {
            toks.push_back(std::move(cur));
            cur.clear();
        }
    }
    if (!cur.empty()) toks.push_back(std::move(cur));
    return toks;
}

void test_onnx_voxcpm2_wer_corpus(const std::string& dir) {
    OnnxVoxCPM2Bundle bundle = onnx_voxcpm2_bundle();
    std::string parakeet_enc  = dir + "/parakeet-encoder-int8.onnx";
    std::string parakeet_dec  = dir + "/parakeet-decoder-joint-int8.onnx";
    std::string parakeet_voc  = dir + "/vocab.json";

    if (!bundle.complete()
        || !file_exists(parakeet_enc) || !file_exists(parakeet_dec)
        || !file_exists(parakeet_voc))
    {
        std::printf("  [skip] wer_corpus needs VoxCPM2 ONNX bundle + parakeet\n");
        return;
    }

    auto tts = make_onnx_voxcpm2_tts(bundle, /*hw_accel=*/true);
    if (tts->max_text_tokens() < 256) {
        std::printf("  [skip] wer_corpus needs production-config bundle "
                    "(max_text=%d)\n", tts->max_text_tokens());
        return;
    }
    // Surface which inference path will execute. The IoBinding refactor in this
    // wrapper is gated on a non-CPU EP being resolved (see synthesize()'s
    // use_gpu_bind check). On CPU-only builds, on GPU builds whose ORT didn't
    // link CUDA, and on machines without an NVIDIA device, the test silently
    // falls back to the pre-existing host path -- making this print the only
    // way a reviewer or CI can tell whether the GPU+IoBinding code was actually
    // exercised, or whether a green run only validates the legacy path.
    const bool _gpu_on = OnnxEngine::get().has_gpu_provider();
    const char* _gpu_name = _gpu_on ? "GPU (via hook)" : "CPU (host path)";
    const char* _bind = _gpu_on ? "ON" : "OFF";
    std::printf("  test_onnx_voxcpm2_wer_corpus [%s provider=%s iobinding=%s] ... ",
                bundle.has_split() ? "split" : "unified", _gpu_name, _bind);
    std::fflush(stdout);

    // 15 short clean-English phrases (paraphrases of LibriSpeech-style
    // sentences). Kept under 12 words each so a 16-step AR loop completes
    // bounded; production VoxCPM2 generates 25-50 steps for these.
    const std::vector<std::string> phrases = {
        "The quick brown fox jumps over the lazy dog",
        "She sells seashells by the seashore",
        "Mister Quilter is the apostle of the middle classes",
        "He tells us that this season is the best of the year",
        "Linnell's pictures are a sort of upguards and atom paintings",
        "It was the best of times it was the worst of times",
        "Call me Ishmael",
        "All happy families are alike",
        "The pen is mightier than the sword",
        "An apple a day keeps the doctor away",
        "Practice makes perfect every single day",
        "Time flies when you are having fun",
        "Better late than never my old friend",
        "Knowledge is power and ignorance is bliss",
        "The early bird catches the worm at dawn",
    };

    // Match the LiteRT corpus test settings — VoxCPM2 was trained on
    // "({instruction}){text}" prompts; an empty instruction makes the model
    // emit filler tokens. set_reference would clone a target voice; for a
    // generic WER-vs-text test we skip the reference and rely on the
    // instruction alone to anchor the style.
    tts->set_instruction("clear, natural delivery");
    tts->set_max_steps(128);
    tts->set_min_steps_before_stop(32);

    speech_core::ParakeetStt stt(parakeet_enc, parakeet_dec, parakeet_voc,
                                  /*hw_accel=*/true);

    const char* wav_dump = std::getenv("SPEECH_VOXCPM2_WAV_DUMP");

    std::vector<double> wers;
    int total_ref_words = 0, total_errors = 0;
    std::printf("\n");
    for (size_t i = 0; i < phrases.size(); ++i) {
        const std::string& ref = phrases[i];
        tts->set_seed(static_cast<unsigned>(4242 + i));  // distinct per phrase

        std::vector<float> audio_48k;
        tts->synthesize(ref, "en",
            [&](const float* s, size_t n, bool) {
                if (s && n) audio_48k.insert(audio_48k.end(), s, s + n);
            });
        if (audio_48k.empty()) {
            std::printf("    [%zu] EMPTY audio — skip\n", i);
            continue;
        }
        auto audio_16k = speech_core::Resampler::resample(
            audio_48k.data(), audio_48k.size(), 48000, 16000);
        auto r = stt.transcribe(audio_16k.data(), audio_16k.size(), 16000);

        auto ref_toks = tokenize_lower(ref);
        auto hyp_toks = tokenize_lower(r.text);
        int dist = levenshtein_word_distance(ref_toks, hyp_toks);
        double wer = ref_toks.empty() ? 0.0 : (double)dist / ref_toks.size();
        wers.push_back(wer);
        total_errors += dist;
        total_ref_words += (int)ref_toks.size();
        std::printf("    [%2zu] WER=%5.1f%% (%d/%zu err)  ref=\"%.50s\"  hyp=\"%.50s\"\n",
                    i, wer * 100.0, dist, ref_toks.size(),
                    ref.c_str(), r.text.c_str());

        if (wav_dump) {
            char path[512];
            std::snprintf(path, sizeof(path), "%s/voxcpm2_phrase_%02zu.wav", wav_dump, i);
            std::ofstream w(path, std::ios::binary);
            if (w) {
                const uint32_t sr = 48000;
                const uint32_t n_samples = (uint32_t)audio_48k.size();
                const uint32_t data_bytes = n_samples * 2;
                const uint32_t riff = 36 + data_bytes;
                w.write("RIFF", 4); w.write((const char*)&riff, 4); w.write("WAVE", 4);
                w.write("fmt ", 4);
                uint32_t fmt_sz = 16; uint16_t fmt = 1, ch = 1, bits = 16;
                uint32_t byterate = sr * 2; uint16_t block = 2;
                w.write((const char*)&fmt_sz, 4); w.write((const char*)&fmt, 2);
                w.write((const char*)&ch, 2);    w.write((const char*)&sr, 4);
                w.write((const char*)&byterate, 4); w.write((const char*)&block, 2);
                w.write((const char*)&bits, 2);
                w.write("data", 4); w.write((const char*)&data_bytes, 4);
                for (float s : audio_48k) {
                    int v = (int)std::lround(std::clamp(s, -1.0f, 1.0f) * 32767.0f);
                    int16_t v16 = (int16_t)v;
                    w.write((const char*)&v16, 2);
                }
            }
        }
    }

    if (wers.empty()) {
        std::printf("    no phrases ran — corpus FAIL\n");
        REQUIRE(false);
        return;
    }
    double sum = 0.0;
    for (double w : wers) sum += w;
    double mean_wer = sum / wers.size();
    std::vector<double> sorted_wers = wers;
    std::sort(sorted_wers.begin(), sorted_wers.end());
    double p50 = sorted_wers[sorted_wers.size() / 2];
    double p95 = sorted_wers[(std::min)(sorted_wers.size() - 1,
                                         static_cast<size_t>(sorted_wers.size() * 0.95))];
    double overall_wer = (total_ref_words > 0)
        ? (double)total_errors / total_ref_words : 0.0;
    std::printf("    SUMMARY: n=%zu mean_wer=%.2f%% p50=%.2f%% p95=%.2f%% "
                "overall=%.2f%% (%d/%d errs)\n",
                wers.size(), mean_wer * 100, p50 * 100, p95 * 100,
                overall_wer * 100, total_errors, total_ref_words);
    REQUIRE(mean_wer < 0.25);  // generous bar — INT8 degradation is the concern
    std::printf("  ok\n");
}

// ---------------------------------------------------------------------------
// PersonaPlex 7B — load + structural smoke. Bundle (~16 GB FP16) is large so
// this test only loads sessions and confirms the IO names match the contract.
// End-to-end audio generation comes online when the bundle is uploaded to HF
// and the wrapper's deferred refinements (SentencePiece, voice prompt, delay
// pattern) are landed. See docs/models.md §"OnnxPersonaPlex".
// ---------------------------------------------------------------------------

void test_onnx_personaplex_load(const std::string& dir) {
    // Bundle layout matches download_personaplex_onnx.sh / upload_to_hf.sh.
    // The bundle root contains the raw ONNX graphs (no 'personaplex-' prefix)
    // alongside system_prompts.bin and a voices/ subdir.
    std::string enc = dir + "/mimi_encoder.onnx";
    std::string dec = dir + "/mimi_decoder.onnx";
    std::string tmp = dir + "/temporal_step.onnx";
    std::string dep = dir + "/depformer_step.onnx";
    std::string spm = dir + "/tokenizer_spm_32k_3.model";
    std::string voices = dir + "/voices";
    if (!file_exists(enc) || !file_exists(dec) || !file_exists(tmp)
        || !file_exists(dep) || !file_exists(spm)) {
        std::printf("  [skip] PersonaPlex bundle not in %s\n", dir.c_str());
        return;
    }
    std::printf("  test_onnx_personaplex_load ... ");

    speech_core::OnnxPersonaPlex pp(enc, dec, tmp, dep, spm, voices, /*hw_accel=*/false);
    REQUIRE(pp.output_sample_rate() == 24000);
    pp.set_voice("VARF2");
    pp.set_system_prompt("helpful");  // matches a key in system_prompts.bin
    pp.set_max_frames(4);  // tiny budget — just exercises the loop once
    pp.reset_session();

    // Feed 4 frames of silence at 24 kHz. With max_frames=4 and chunk_frames
    // default 25, we should get exactly one final chunk back.
    const size_t total_samples = static_cast<size_t>(1920) * 4;
    std::vector<float> silence(total_samples, 0.0f);
    int chunks = 0;
    bool got_final = false;
    size_t total_emitted = 0;
    pp.respond_stream(silence.data(), silence.size(), 24000,
        [&](const speech_core::FullDuplexChunk& c) {
            ++chunks;
            total_emitted += c.length;
            if (c.is_final) got_final = true;
        });
    REQUIRE(chunks > 0);
    REQUIRE(got_final);
    REQUIRE(total_emitted > 0);
    std::printf("ok (chunks=%d frames_generated=%d emitted=%zu)\n",
                chunks, pp.frames_generated(), total_emitted);
}

// ---------------------------------------------------------------------------

}  // namespace

int main() {
    const std::string dir = env_model_dir();
    auto run = [&](const char* name, void (*fn)(const std::string&)) {
        try {
            fn(dir);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  FAIL: %s threw: %s\n", name, e.what());
            ++failures;
        } catch (...) {
            std::fprintf(stderr, "  FAIL: %s threw (unknown)\n", name);
            ++failures;
        }
        std::fflush(stdout);
        std::fflush(stderr);
    };

    #define RUN(t) run(#t, t)
    RUN(test_parakeet_eou_streaming);
    if (dir.empty()) {
        std::printf("SPEECH_MODEL_DIR not set, skipping tests that need downloaded models\n");
        std::printf("(run scripts/download_models.sh and re-run with SPEECH_MODEL_DIR=scripts/models)\n");
        return failures == 0 ? 0 : 1;
    }

    std::printf("Running model tests against %s\n", dir.c_str());
    RUN(test_onnx_engine_provider_resolution);
    RUN(test_silero_vad);
    RUN(test_silero_vad_real_speech);
    RUN(test_parakeet_stt);
    RUN(test_onnx_whisper_stt);
    RUN(test_onnx_canary_stt);
    RUN(test_nemotron_multilingual_stt);
    RUN(test_kokoro_tts);
    RUN(test_kokoro_voice_selection);
    RUN(test_kokoro_short_turn_profile);
    RUN(test_deepfilter);
    RUN(test_deepfilter_streaming);
    RUN(test_deepfilter_rust_streaming);
    RUN(test_sidon_restorer);
    RUN(test_kokoro_parakeet_roundtrip);
    RUN(test_kokoro_german_roundtrip);
    RUN(test_voxcpm2_tokenizer);
    RUN(test_onnx_voxcpm2_load);
    RUN(test_onnx_cosyvoice3_load);
    RUN(test_onnx_voxcpm2_parakeet_roundtrip);
    RUN(test_onnx_voxcpm2_wer_corpus);
    RUN(test_onnx_personaplex_load);
    #undef RUN

    if (failures > 0) {
        std::fprintf(stderr, "\n%d test(s) failed\n", failures);
        return 1;
    }
    std::printf("\nAll model tests passed\n");
    return 0;
}
