#include "classifier.h"
#include <iostream>

static const char* CLASS_NAMES[] = {
    "down", "left", "no", "right", "stop", "up", "_silence_", "_unknown_"
};
static const int NUM_CLASSES = 8;

VoiceClassifier::VoiceClassifier()
    : m_n_timesteps(97)
    , m_n_coeffs(13)
    , m_loaded(false)
{
}

VoiceClassifier::~VoiceClassifier()
{
}

bool VoiceClassifier::load(const std::string& model_path)
{
    tensorflow::SessionOptions session_options;
    tensorflow::RunOptions run_options;

    tensorflow::Status status = tensorflow::LoadSavedModel(
        session_options, run_options, model_path, {"serve"}, &m_bundle);

    if (!status.ok()) {
        std::cerr << "Model yukleme hatasi: " << status.ToString() << std::endl;
        return false;
    }

    auto sig_it = m_bundle.GetSignatures().find("serving_default");
    if (sig_it == m_bundle.GetSignatures().end()) {
        std::cerr << "serving_default imzasi bulunamadi" << std::endl;
        return false;
    }

    const auto& sig = sig_it->second;
    if (sig.inputs().empty() || sig.outputs().empty()) {
        std::cerr << "Model imzalarinda input/output bulunamadi" << std::endl;
        return false;
    }

    m_input_name = sig.inputs().begin()->second.name();
    m_output_name = sig.outputs().begin()->second.name();

    m_loaded = true;
    std::cout << "Model yuklendi: " << model_path << std::endl;
    std::cout << "  Input: " << m_input_name
              << " [" << m_n_timesteps << "x" << m_n_coeffs << "]" << std::endl;
    std::cout << "  Output: " << m_output_name << std::endl;
    return true;
}

int VoiceClassifier::predict(const std::vector<std::vector<float>>& mfcc_features,
                             float* confidence_out)
{
    if (!m_loaded) {
        std::cerr << "Model yuklu degil" << std::endl;
        return -1;
    }

    int timesteps = static_cast<int>(mfcc_features.size());
    int coeffs = timesteps > 0 ? static_cast<int>(mfcc_features[0].size()) : 0;

    tensorflow::Tensor input_tensor(tensorflow::DT_FLOAT,
        tensorflow::TensorShape({1, timesteps, coeffs, 1}));

    auto input_map = input_tensor.tensor<float, 4>();
    for (int t = 0; t < timesteps; ++t) {
        for (int c = 0; c < coeffs; ++c) {
            input_map(0, t, c, 0) = mfcc_features[t][c];
        }
    }

    std::vector<tensorflow::Tensor> outputs;
    tensorflow::Status status = m_bundle.session->Run(
        {{m_input_name, input_tensor}}, {m_output_name}, {}, &outputs);

    if (!status.ok()) {
        std::cerr << "Inference hatasi: " << status.ToString() << std::endl;
        return -1;
    }

    auto output_map = outputs[0].flat<float>();
    int best_idx = 0;
    float best_val = output_map(0);

    for (int i = 1; i < output_map.size(); ++i) {
        if (output_map(i) > best_val) {
            best_val = output_map(i);
            best_idx = i;
        }
    }

    if (confidence_out) {
        *confidence_out = best_val;
    }

    return best_idx;
}

std::string VoiceClassifier::class_name(int label) const
{
    if (label >= 0 && label < NUM_CLASSES) {
        return CLASS_NAMES[label];
    }
    return "unknown";
}
