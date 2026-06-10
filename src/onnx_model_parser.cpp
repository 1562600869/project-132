#include "onnx_model_parser.h"
#include <fstream>
#include <stdexcept>

namespace onnx_parser {

OnnxModel OnnxModelParser::parse_file(const std::string& filepath) {
    std::ifstream file(filepath, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open file: " + filepath);
    }

    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);

    std::vector<uint8_t> buffer(static_cast<size_t>(size));
    if (!file.read(reinterpret_cast<char*>(buffer.data()), size)) {
        throw std::runtime_error("Failed to read file: " + filepath);
    }

    return parse_buffer(buffer.data(), buffer.size());
}

OnnxModel OnnxModelParser::parse_buffer(const uint8_t* data, size_t size) {
    OnnxModel model;
    ProtobufParser parser(data, size);

    while (parser.has_more()) {
        Field field = parser.read_field();

        switch (field.field_number) {
            case 1: // ir_version (int64)
                if (field.wire_type == WireType::VARINT) {
                    model.ir_version = static_cast<int64_t>(field.varint_value);
                }
                break;

            case 7: // graph (GraphProto message, length-delimited)
                if (field.wire_type == WireType::LENGTH_DELIMITED) {
                    parse_graph(field.length_delimited_value, model);
                }
                break;

            case 8: // model_version (int64)
                if (field.wire_type == WireType::VARINT) {
                    model.model_version = static_cast<int64_t>(field.varint_value);
                }
                break;

            case 9: // producer_name (string)
                if (field.wire_type == WireType::LENGTH_DELIMITED) {
                    model.producer_name = std::string(
                        field.length_delimited_value.begin(),
                        field.length_delimited_value.end());
                }
                break;

            case 10: // producer_version (string)
                if (field.wire_type == WireType::LENGTH_DELIMITED) {
                    model.producer_version = std::string(
                        field.length_delimited_value.begin(),
                        field.length_delimited_value.end());
                }
                break;

            case 11: // domain (string)
                if (field.wire_type == WireType::LENGTH_DELIMITED) {
                    model.domain = std::string(
                        field.length_delimited_value.begin(),
                        field.length_delimited_value.end());
                }
                break;

            default:
                // Skip other fields
                break;
        }
    }

    return model;
}

void OnnxModelParser::parse_graph(const std::vector<uint8_t>& data, OnnxModel& model) {
    ProtobufParser parser(data);

    while (parser.has_more()) {
        Field field = parser.read_field();

        switch (field.field_number) {
            case 2: // name (string)
                if (field.wire_type == WireType::LENGTH_DELIMITED) {
                    model.graph_name = std::string(
                        field.length_delimited_value.begin(),
                        field.length_delimited_value.end());
                }
                break;

            case 5: // initializer (repeated TensorProto, length-delimited)
                if (field.wire_type == WireType::LENGTH_DELIMITED) {
                    TensorProto tensor = TensorProtoParser::parse(
                        field.length_delimited_value);
                    model.initializers.push_back(std::move(tensor));
                }
                break;

            default:
                // Skip other fields (nodes, inputs, outputs, etc.)
                break;
        }
    }
}

} // namespace onnx_parser
