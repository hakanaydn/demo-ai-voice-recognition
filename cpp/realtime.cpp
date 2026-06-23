#include "audio_capture.h"
#include "preprocess.h"
#include "classifier.h"
#include "../version.h"

#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <chrono>
#include <thread>
#include <csignal>
#include <ctime>

static volatile bool g_running = true;

void signal_handler(int)
{
    g_running = false;
}

struct CommandHistory {
    std::string command;
    float confidence;
    int count;

    CommandHistory(const std::string& cmd, float conf)
        : command(cmd), confidence(conf), count(1) {}
};

int main(int argc, char* argv[])
{
    if (argc == 2 && std::string(argv[1]) == "--version") {
        std::cout << APP_NAME << " v" << APP_VERSION_STR << std::endl;
        return 0;
    }

    std::string model_path = "../models/saved_model";
    int threshold_count = 3;
    float confidence_threshold = 0.6f;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--threshold" && i + 1 < argc) {
            confidence_threshold = std::atof(argv[++i]);
        } else if (arg == "--count" && i + 1 < argc) {
            threshold_count = std::atoi(argv[++i]);
        } else if (arg == "--help") {
            std::cout << "Kullanim: " << argv[0] << " [options]\n"
                      << "  --model <path>       Model yolu (default: ../models/saved_model)\n"
                      << "  --threshold <float>  Guven esigi (default: 0.6)\n"
                      << "  --count <int>        Ardil tespit sayisi (default: 3)\n"
                      << "  --help               Bu mesaj\n"
                      << "  --version            Versiyon\n";
            return 0;
        }
    }

    std::signal(SIGINT, signal_handler);

    VoiceClassifier classifier;
    if (!classifier.load(model_path)) {
        return 1;
    }

    AudioCapture capture(16000, 1, 16000);
    if (!capture.open()) {
        std::cerr << "Mikrofon acilamadi!" << std::endl;
        return 1;
    }

    MFCC mfcc_extractor(16000, 13, 512, 160, 40);

    std::cout << "\n=== Canli Komut Tanima Basladi ===" << std::endl;
    std::cout << "Komutlar: down, left, no, right, stop, up" << std::endl;
    std::cout << "Cikis: Ctrl+C" << std::endl;
    std::cout << "====================================\n" << std::endl;

    CommandHistory history("", 0.0f);

    auto last_display = std::chrono::steady_clock::now();

    while (g_running) {
        std::vector<float> audio_buffer;
        if (!capture.read(audio_buffer)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }

        auto features = mfcc_extractor.compute(audio_buffer);
        float confidence = 0.0f;
        int label = classifier.predict(features, &confidence);

        auto now = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            now - last_display).count();

        if (label >= 0 && confidence >= confidence_threshold) {
            std::string cmd = classifier.class_name(label);

            if (cmd == history.command) {
                history.count++;
            } else {
                history = CommandHistory(cmd, confidence);
            }

            if (history.count >= threshold_count && elapsed > 500) {
                auto now_t = std::time(nullptr);
                auto tm = *std::localtime(&now_t);
                std::cout << "\r[" << std::put_time(&tm, "%H:%M:%S") << "] "
                          << ">>> TESPIT: " << cmd
                          << " (" << std::fixed << std::setprecision(2)
                          << confidence * 100.0f << "%)    "
                          << std::endl;
                last_display = now;
                history.count = 0;
            }
        }
    }

    std::cout << "\n=== Kapatiliyor ===" << std::endl;
    return 0;
}
