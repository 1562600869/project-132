#include "onnx_model_parser.h"
#include "tensor_proto_parser.h"
#include <iostream>
#include <string>
#include <vector>

using namespace onnx_parser;

void print_usage(const char* program) {
    std::cerr << "Usage: " << program << " <onnx_model_file> [max_values_per_tensor]\n";
    std::cerr << "\n";
    std::cerr << "A lightweight ONNX TensorProto parser.\n";
    std::cerr << "Reads an ONNX model and prints tensor shapes and values.\n";
    std::cerr << "\n";
    std::cerr << "Arguments:\n";
    std::cerr << "  onnx_model_file        Path to the .onnx model file\n";
    std::cerr << "  max_values_per_tensor  Max values to print per tensor (default: 20)\n";
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::string filepath = argv[1];
    size_t max_values = 20;

    if (argc >= 3) {
        try {
            max_values = std::stoul(argv[2]);
        } catch (...) {
            std::cerr << "Warning: Invalid max_values, using default: " << max_values << "\n";
        }
    }

    try {
        std::cout << "Parsing ONNX model: " << filepath << "\n";
        std::cout << std::string(60, '=') << "\n";

        OnnxModel model = OnnxModelParser::parse_file(filepath);

        // Print model info
        std::cout << "Model Info:\n";
        std::cout << "  IR Version: " << model.ir_version << "\n";
        if (!model.producer_name.empty()) {
            std::cout << "  Producer: " << model.producer_name;
            if (!model.producer_version.empty()) {
                std::cout << " " << model.producer_version;
            }
            std::cout << "\n";
        }
        if (!model.domain.empty()) {
            std::cout << "  Domain: " << model.domain << "\n";
        }
        if (!model.graph_name.empty()) {
            std::cout << "  Graph: " << model.graph_name << "\n";
        }
        std::cout << "  Total Initializers: " << model.initializers.size() << "\n";
        std::cout << std::string(60, '=') << "\n\n";

        // Print each tensor
        size_t total_params = 0;
        for (size_t i = 0; i < model.initializers.size(); ++i) {
            const auto& tensor = model.initializers[i];
            std::cout << "[" << (i + 1) << "/" << model.initializers.size() << "] ";
            std::cout << TensorProtoParser::to_string(tensor, max_values);
            total_params += tensor.num_elements();
            std::cout << "\n";
        }

        std::cout << std::string(60, '=') << "\n";
        std::cout << "Total parameters: " << total_params << "\n";

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
