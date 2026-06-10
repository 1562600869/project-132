#pragma once

#include "protobuf_parser.h"
#include "tensor_proto_parser.h"
#include <string>
#include <vector>

namespace onnx_parser {

// Represents a minimal ONNX model that can extract tensors
struct OnnxModel {
    int64_t ir_version = 0;
    std::string producer_name;
    std::string producer_version;
    std::string domain;
    int64_t model_version = 0;
    std::string graph_name;

    std::vector<TensorProto> initializers;  // Weight tensors
};

class OnnxModelParser {
public:
    // Parse an ONNX model file and extract all initializers (weight tensors)
    static OnnxModel parse_file(const std::string& filepath);

    // Parse from memory buffer
    static OnnxModel parse_buffer(const uint8_t* data, size_t size);

    // Parse GraphProto and extract initializers
    static void parse_graph(const std::vector<uint8_t>& data, OnnxModel& model);
};

} // namespace onnx_parser
