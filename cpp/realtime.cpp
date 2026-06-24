#include "audio_capture.h"
#include "ring_buffer.h"
#include "preprocess.h"
#include "classifier.h"
#include "../version.h"

#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <chrono>
#include <thread>
#include <mutex>
#include <atomic>
#include <csignal>
#include <ctime>
#include <deque>
#include <algorithm>
#include <cmath>

static std::atomic<bool> g_running{true};
void signal_handler(int) { g_running = false; }

// ---------- Voting ----------
struct VoteSlot {
    std::string command;
    float confidence;
};

class VotingWindow {
public:
    VotingWindow(int window_size = 10, int min_votes = 6)
        : m_window_size(window_size), m_min_votes(min_votes) {}

    void add(const std::string& cmd, float conf) {
        m_history.push_back({cmd, conf});
        if (static_cast<int>(m_history.size()) > m_window_size)
            m_history.pop_front();
    }

    bool detect(std::string* out_cmd, float* out_conf) {
        if (static_cast<int>(m_history.size()) < m_window_size / 2)
            return false;

        std::vector<std::pair<std::string, int>> votes;
        for (const auto& s : m_history) {
            if (s.command == "_silence_" || s.command == "_unknown_")
                continue;
            auto it = std::find_if(votes.begin(), votes.end(),
                [&](const auto& p) { return p.first == s.command; });
            if (it != votes.end()) it->second++;
            else votes.push_back({s.command, 1});
        }
        if (votes.empty()) return false;

        auto best = std::max_element(votes.begin(), votes.end(),
            [](const auto& a, const auto& b) { return a.second < b.second; });
        if (best->second >= m_min_votes) {
            float sum = 0; int cnt = 0;
            for (const auto& s : m_history)
                if (s.command == best->first) { sum += s.confidence; cnt++; }
            if (out_cmd) *out_cmd = best->first;
            if (out_conf) *out_conf = sum / cnt;
            m_history.clear();
            return true;
        }
        return false;
    }

private:
    int m_window_size, m_min_votes;
    std::deque<VoteSlot> m_history;
};

// ---------- Main ----------
int main(int argc, char* argv[])
{
    if (argc == 2 && std::string(argv[1]) == "--version") {
        std::cout << APP_NAME << " v" << APP_VERSION_STR << std::endl;
        return 0;
    }

    std::string model_path = "../../models/saved_model";
    float confidence_threshold = 0.5f;
    int vote_window = 10, min_votes = 6;
    int window_ms = 1000;
    float overlap = 0.9f;
    bool test_mode = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc)         model_path = argv[++i];
        else if (arg == "--threshold" && i + 1 < argc) confidence_threshold = std::atof(argv[++i]);
        else if (arg == "--vote-window" && i + 1 < argc) vote_window = std::atoi(argv[++i]);
        else if (arg == "--min-votes" && i + 1 < argc)   min_votes = std::atoi(argv[++i]);
        else if (arg == "--window-ms" && i + 1 < argc)   window_ms = std::atoi(argv[++i]);
        else if (arg == "--overlap" && i + 1 < argc)     overlap = std::atof(argv[++i]);
        else if (arg == "--test")                        test_mode = true;
        else if (arg == "--help") {
            std::cout << "Kullanim: " << argv[0] << " [options]\n"
                      << "  --model <path>       Model yolu\n"
                      << "  --threshold <float>  Guven esigi (0.5)\n"
                      << "  --vote-window <int>  Pencere boyutu (10)\n"
                      << "  --min-votes <int>    Min oy (6)\n"
                      << "  --window-ms <int>    Analiz penceresi ms (1000)\n"
                      << "  --overlap <float>    Overlap orani (0.9)\n"
                      << "  --test               Loopback test (TF calismaz)\n"
                      << "  --help               Bu mesaj\n"
                      << "  --version            Versiyon\n";
            return 0;
        }
    }

    std::signal(SIGINT, signal_handler);

    // --- Model ---
    VoiceClassifier classifier;
    if (!test_mode) {
        if (!classifier.load(model_path)) return 1;
    }

    // --- Audio ---
    const int sample_rate = 16000;
    const int chunk_size = sample_rate;  // 1s chunks for ALSA
    AudioCapture capture(sample_rate, 1, chunk_size);
    if (!capture.open()) return 1;
    if (!capture.open_playback()) return 1;

    // --- Ring Buffer (3 saniye) ---
    const int buffer_capacity = sample_rate * 3;
    RingBuffer ring(buffer_capacity);

    // --- MFCC ---
    MFCC mfcc_extractor(sample_rate, 13, 512, 160, 40);

    // Window hesaplama
    int window_samples = sample_rate * window_ms / 1000;
    int stride = static_cast<int>(window_samples * (1.0f - overlap));
    if (stride < 1) stride = 1;
    int process_interval_ms = stride * 1000 / sample_rate;

    VotingWindow voter(vote_window, min_votes);

    // ---------- Capture Thread ----------
    std::thread capture_thread([&]() {
        std::vector<float> buf(chunk_size);
        while (g_running) {
            if (capture.read(buf))
                ring.write(buf.data(), chunk_size);
            else
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    });

    // Buffer'ın dolmasını bekle
    std::this_thread::sleep_for(std::chrono::milliseconds(window_ms + 200));

    // ---------- Ana Döngü ----------
    std::cout << "\n=== " << (test_mode ? "LOOPBACK TEST" : "CANLI KOMUT TANIMA")
              << " ===" << std::endl;
    std::cout << "Window: " << window_ms << "ms, Stride: " << stride
              << " (" << process_interval_ms << "ms), Overlap: %"
              << std::fixed << std::setprecision(0) << overlap * 100.0f << std::endl;
    if (!test_mode) {
        std::cout << "Komutlar: down, left, no, right, stop, up" << std::endl;
        std::cout << "Oylama: " << min_votes << "/" << vote_window << std::endl;
    }
    std::cout << "Cikis: Ctrl+C\n" << std::endl;

    auto last_display = std::chrono::steady_clock::now();

    while (g_running) {
        auto loop_start = std::chrono::steady_clock::now();

        std::vector<float> window(window_samples);
        int got = ring.read_last(window.data(), window_samples);
        if (got < window_samples / 2) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }

        if (test_mode) {
            // Loopback: sadece oynat
            capture.write(window);
        } else {
            // Normal: MFCC + Inference + Playback
            auto features = mfcc_extractor.compute(window);
            float confidence = 0.0f;
            int label = classifier.predict(features, &confidence);

            capture.write(window);

            if (label >= 0 && confidence >= confidence_threshold) {
                std::string cmd = classifier.class_name(label);
                if (cmd != "_silence_") {
                    voter.add(cmd, confidence);

                    auto now = std::chrono::steady_clock::now();
                    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                        now - last_display).count();

                    std::string detected;
                    float detected_conf;
                    if (voter.detect(&detected, &detected_conf) && elapsed > 300) {
                        auto now_t = std::time(nullptr);
                        auto tm = *std::localtime(&now_t);
                        std::cout << "\r[" << std::put_time(&tm, "%H:%M:%S") << "] "
                                  << ">>> TESPIT: " << detected
                                  << " (" << std::fixed << std::setprecision(2)
                                  << detected_conf * 100.0f << "%)    "
                                  << std::endl;
                        last_display = now;
                    }
                }
            }
        }

        // 100ms cadence
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - loop_start).count();
        int sleep = process_interval_ms - static_cast<int>(elapsed);
        if (sleep > 0)
            std::this_thread::sleep_for(std::chrono::milliseconds(sleep));
    }

    std::cout << "\n=== Kapatiliyor ===" << std::endl;
    capture_thread.join();
    capture.close_playback();
    capture.close();
    return 0;
}
