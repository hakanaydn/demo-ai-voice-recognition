#ifndef CLASSIFIER_H
#define CLASSIFIER_H

#include <tensorflow/cc/saved_model/loader.h>
#include <tensorflow/core/framework/tensor.h>
#include <tensorflow/core/public/session.h>

#include <string>
#include <vector>

class VoiceClassifier {
public:
    VoiceClassifier();
    ~VoiceClassifier();

    bool load(const std::string& model_path);
    int predict(const std::vector<std::vector<float>>& mfcc_features,
                float* confidence_out = nullptr);
    std::string class_name(int label) const;

private:
    tensorflow::SavedModelBundle m_bundle;
    std::string m_input_name;
    std::string m_output_name;
    int m_n_timesteps;
    int m_n_coeffs;
    bool m_loaded;
};

#endif
