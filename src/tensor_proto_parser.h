#pragma once

#include "protobuf_parser.h"
#include <string>
#include <vector>
#include <stdint.h>

namespace onnx_parser {

struct TensorProto {
    std::string name;
    std::vector<int64_t> dims;
    DataType data_type = DataType::UNDEFINED;
    std::string doc_string;

    // Data storage - only one should be populated
    std::vector<float> float_data;
    std::vector<int32_t> int32_data;
    std::vector<int64_t> int64_data;
    std::vector<double> double_data;
    std::vector<uint64_t> uint64_data;
    std::vector<std::string> string_data;
    std::vector<uint8_t> raw_data;

    // Get total number of elements
    size_t num_elements() const {
        if (dims.empty()) {
            // Scalar tensor
            return 1;
        }
        size_t total = 1;
        for (auto d : dims) {
            total *= static_cast<size_t>(d);
        }
        return total;
    }

    // Check if data is stored in raw_data
    bool has_raw_data() const {
        return !raw_data.empty();
    }

    // Get string representation of data type
    std::string data_type_name() const {
        switch (data_type) {
            case DataType::FLOAT: return "FLOAT";
            case DataType::UINT8: return "UINT8";
            case DataType::INT8: return "INT8";
            case DataType::UINT16: return "UINT16";
            case DataType::INT16: return "INT16";
            case DataType::INT32: return "INT32";
            case DataType::INT64: return "INT64";
            case DataType::STRING: return "STRING";
            case DataType::BOOL: return "BOOL";
            case DataType::FLOAT16: return "FLOAT16";
            case DataType::DOUBLE: return "DOUBLE";
            case DataType::UINT32: return "UINT32";
            case DataType::UINT64: return "UINT64";
            case DataType::COMPLEX64: return "COMPLEX64";
            case DataType::COMPLEX128: return "COMPLEX128";
            case DataType::BFLOAT16: return "BFLOAT16";
            default: return "UNDEFINED";
        }
    }
};

class TensorProtoParser {
public:
    // Parse TensorProto from binary protobuf data
    static TensorProto parse(const uint8_t* data, size_t size);
    static TensorProto parse(const std::vector<uint8_t>& data);

    // Format tensor to readable string with shape and values
    static std::string to_string(const TensorProto& tensor, size_t max_values = 100);

private:
    // Extract data from raw_data based on data_type
    static std::vector<double> extract_values(const TensorProto& tensor);

    // Get size in bytes for each data type
    static size_t data_type_size(DataType type);
};

} // namespace onnx_parser
