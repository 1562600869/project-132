#include "tensor_proto_parser.h"
#include <sstream>
#include <iomanip>
#include <string.h>
#include <algorithm>
#include <math.h>
#include <limits>

namespace onnx_parser {

TensorProto TensorProtoParser::parse(const uint8_t* data, size_t size) {
    TensorProto tensor;
    ProtobufParser parser(data, size);

    while (parser.has_more()) {
        Field field = parser.read_field();

        switch (field.field_number) {
            case 1: // dims (repeated int64, packed or unpacked)
                if (field.wire_type == WireType::LENGTH_DELIMITED) {
                    // Packed repeated field
                    tensor.dims = ProtobufParser::parse_packed_varint<int64_t>(
                        field.length_delimited_value);
                } else if (field.wire_type == WireType::VARINT) {
                    // Single value
                    tensor.dims.push_back(static_cast<int64_t>(field.varint_value));
                }
                break;

            case 2: // data_type (int32)
                tensor.data_type = static_cast<DataType>(field.varint_value);
                break;

            case 4: // float_data (repeated float, packed)
                if (field.wire_type == WireType::LENGTH_DELIMITED) {
                    tensor.float_data = ProtobufParser::parse_packed_fixed<float>(
                        field.length_delimited_value);
                }
                break;

            case 5: // int32_data (repeated int32, packed)
                if (field.wire_type == WireType::LENGTH_DELIMITED) {
                    tensor.int32_data = ProtobufParser::parse_packed_varint<int32_t>(
                        field.length_delimited_value);
                } else if (field.wire_type == WireType::VARINT) {
                    tensor.int32_data.push_back(static_cast<int32_t>(field.varint_value));
                }
                break;

            case 6: // string_data (repeated bytes)
                if (field.wire_type == WireType::LENGTH_DELIMITED) {
                    tensor.string_data.push_back(
                        std::string(field.length_delimited_value.begin(),
                                   field.length_delimited_value.end()));
                }
                break;

            case 7: // int64_data (repeated int64, packed)
                if (field.wire_type == WireType::LENGTH_DELIMITED) {
                    tensor.int64_data = ProtobufParser::parse_packed_varint<int64_t>(
                        field.length_delimited_value);
                } else if (field.wire_type == WireType::VARINT) {
                    tensor.int64_data.push_back(static_cast<int64_t>(field.varint_value));
                }
                break;

            case 8: // name (string)
                if (field.wire_type == WireType::LENGTH_DELIMITED) {
                    tensor.name = std::string(field.length_delimited_value.begin(),
                                             field.length_delimited_value.end());
                }
                break;

            case 9: // raw_data (bytes)
                if (field.wire_type == WireType::LENGTH_DELIMITED) {
                    tensor.raw_data = field.length_delimited_value;
                }
                break;

            case 10: // double_data (repeated double, packed)
                if (field.wire_type == WireType::LENGTH_DELIMITED) {
                    tensor.double_data = ProtobufParser::parse_packed_fixed<double>(
                        field.length_delimited_value);
                }
                break;

            case 11: // uint64_data (repeated uint64, packed)
                if (field.wire_type == WireType::LENGTH_DELIMITED) {
                    tensor.uint64_data = ProtobufParser::parse_packed_varint<uint64_t>(
                        field.length_delimited_value);
                }
                break;

            case 12: // doc_string (string)
                if (field.wire_type == WireType::LENGTH_DELIMITED) {
                    tensor.doc_string = std::string(field.length_delimited_value.begin(),
                                                   field.length_delimited_value.end());
                }
                break;

            default:
                // Skip unknown fields
                break;
        }
    }

    return tensor;
}

TensorProto TensorProtoParser::parse(const std::vector<uint8_t>& data) {
    return parse(data.data(), data.size());
}

size_t TensorProtoParser::data_type_size(DataType type) {
    switch (type) {
        case DataType::FLOAT: return 4;
        case DataType::UINT8: return 1;
        case DataType::INT8: return 1;
        case DataType::UINT16: return 2;
        case DataType::INT16: return 2;
        case DataType::INT32: return 4;
        case DataType::INT64: return 8;
        case DataType::BOOL: return 1;
        case DataType::FLOAT16: return 2;
        case DataType::DOUBLE: return 8;
        case DataType::UINT32: return 4;
        case DataType::UINT64: return 8;
        case DataType::COMPLEX64: return 8;
        case DataType::COMPLEX128: return 16;
        case DataType::BFLOAT16: return 2;
        default: return 0;
    }
}

std::vector<double> TensorProtoParser::extract_values(const TensorProto& tensor) {
    std::vector<double> values;

    // First check typed data arrays
    if (!tensor.float_data.empty()) {
        values.assign(tensor.float_data.begin(), tensor.float_data.end());
        return values;
    }
    if (!tensor.int32_data.empty()) {
        values.assign(tensor.int32_data.begin(), tensor.int32_data.end());
        return values;
    }
    if (!tensor.int64_data.empty()) {
        values.assign(tensor.int64_data.begin(), tensor.int64_data.end());
        return values;
    }
    if (!tensor.double_data.empty()) {
        values = tensor.double_data;
        return values;
    }
    if (!tensor.uint64_data.empty()) {
        values.assign(tensor.uint64_data.begin(), tensor.uint64_data.end());
        return values;
    }

    // Fall back to raw_data
    if (!tensor.has_raw_data()) {
        return values;
    }

    const uint8_t* raw = tensor.raw_data.data();
    size_t raw_size = tensor.raw_data.size();
    size_t num_elems = tensor.num_elements();

    switch (tensor.data_type) {
        case DataType::FLOAT: {
            values.resize(num_elems);
            for (size_t i = 0; i < num_elems && (i + 1) * 4 <= raw_size; ++i) {
                float val;
                std::memcpy(&val, raw + i * 4, 4);
                values[i] = static_cast<double>(val);
            }
            break;
        }
        case DataType::DOUBLE: {
            values.resize(num_elems);
            for (size_t i = 0; i < num_elems && (i + 1) * 8 <= raw_size; ++i) {
                double val;
                std::memcpy(&val, raw + i * 8, 8);
                values[i] = val;
            }
            break;
        }
        case DataType::INT32: {
            values.resize(num_elems);
            for (size_t i = 0; i < num_elems && (i + 1) * 4 <= raw_size; ++i) {
                int32_t val;
                std::memcpy(&val, raw + i * 4, 4);
                values[i] = static_cast<double>(val);
            }
            break;
        }
        case DataType::INT64: {
            values.resize(num_elems);
            for (size_t i = 0; i < num_elems && (i + 1) * 8 <= raw_size; ++i) {
                int64_t val;
                std::memcpy(&val, raw + i * 8, 8);
                values[i] = static_cast<double>(val);
            }
            break;
        }
        case DataType::UINT32: {
            values.resize(num_elems);
            for (size_t i = 0; i < num_elems && (i + 1) * 4 <= raw_size; ++i) {
                uint32_t val;
                std::memcpy(&val, raw + i * 4, 4);
                values[i] = static_cast<double>(val);
            }
            break;
        }
        case DataType::UINT64: {
            values.resize(num_elems);
            for (size_t i = 0; i < num_elems && (i + 1) * 8 <= raw_size; ++i) {
                uint64_t val;
                std::memcpy(&val, raw + i * 8, 8);
                values[i] = static_cast<double>(val);
            }
            break;
        }
        case DataType::INT8: {
            values.resize(num_elems);
            for (size_t i = 0; i < num_elems && i < raw_size; ++i) {
                values[i] = static_cast<double>(static_cast<int8_t>(raw[i]));
            }
            break;
        }
        case DataType::UINT8: {
            values.resize(num_elems);
            for (size_t i = 0; i < num_elems && i < raw_size; ++i) {
                values[i] = static_cast<double>(raw[i]);
            }
            break;
        }
        case DataType::INT16: {
            values.resize(num_elems);
            for (size_t i = 0; i < num_elems && (i + 1) * 2 <= raw_size; ++i) {
                int16_t val;
                std::memcpy(&val, raw + i * 2, 2);
                values[i] = static_cast<double>(val);
            }
            break;
        }
        case DataType::UINT16: {
            values.resize(num_elems);
            for (size_t i = 0; i < num_elems && (i + 1) * 2 <= raw_size; ++i) {
                uint16_t val;
                std::memcpy(&val, raw + i * 2, 2);
                values[i] = static_cast<double>(val);
            }
            break;
        }
        case DataType::BOOL: {
            values.resize(num_elems);
            for (size_t i = 0; i < num_elems && i < raw_size; ++i) {
                values[i] = raw[i] ? 1.0 : 0.0;
            }
            break;
        }
        case DataType::FLOAT16: {
            values.resize(num_elems);
            for (size_t i = 0; i < num_elems && (i + 1) * 2 <= raw_size; ++i) {
                uint16_t half;
                std::memcpy(&half, raw + i * 2, 2);
                // Simple float16 to float32 conversion
                uint32_t sign = (half >> 15) & 0x1;
                uint32_t exp = (half >> 10) & 0x1F;
                uint32_t mant = half & 0x3FF;
                float val;
                if (exp == 0) {
                    if (mant == 0) {
                        val = sign ? -0.0f : 0.0f;
                    } else {
                        // Denormalized number
                        val = std::ldexp(static_cast<float>(mant), -24);
                        if (sign) val = -val;
                    }
                } else if (exp == 31) {
                    val = mant ? std::numeric_limits<float>::quiet_NaN()
                              : (sign ? -std::numeric_limits<float>::infinity()
                                     : std::numeric_limits<float>::infinity());
                } else {
                    val = std::ldexp(static_cast<float>(mant | 0x400), static_cast<int>(exp) - 25);
                    if (sign) val = -val;
                }
                values[i] = static_cast<double>(val);
            }
            break;
        }
        case DataType::BFLOAT16: {
            values.resize(num_elems);
            for (size_t i = 0; i < num_elems && (i + 1) * 2 <= raw_size; ++i) {
                uint16_t bfloat;
                std::memcpy(&bfloat, raw + i * 2, 2);
                uint32_t float_bits = static_cast<uint32_t>(bfloat) << 16;
                float val;
                std::memcpy(&val, &float_bits, 4);
                values[i] = static_cast<double>(val);
            }
            break;
        }
        default:
            // Unsupported type, return empty
            break;
    }

    return values;
}

std::string TensorProtoParser::to_string(const TensorProto& tensor, size_t max_values) {
    std::ostringstream oss;

    // Print tensor name
    if (!tensor.name.empty()) {
        oss << "Tensor: " << tensor.name << "\n";
    }

    // Print shape
    oss << "Shape: [";
    for (size_t i = 0; i < tensor.dims.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << tensor.dims[i];
    }
    oss << "]\n";

    // Print data type
    oss << "Data Type: " << tensor.data_type_name() << "\n";

    // Print number of elements
    oss << "Num Elements: " << tensor.num_elements() << "\n";

    // Print values
    if (tensor.data_type == DataType::STRING) {
        oss << "Values: [";
        size_t count = std::min(tensor.string_data.size(), max_values);
        for (size_t i = 0; i < count; ++i) {
            if (i > 0) oss << ", ";
            oss << "\"" << tensor.string_data[i] << "\"";
        }
        if (tensor.string_data.size() > max_values) {
            oss << ", ... (" << (tensor.string_data.size() - max_values) << " more)";
        }
        oss << "]\n";
    } else {
        std::vector<double> values = extract_values(tensor);
        if (!values.empty()) {
            oss << "Values: [";
            size_t count = std::min(values.size(), max_values);
            oss << std::setprecision(6) << std::fixed;
            for (size_t i = 0; i < count; ++i) {
                if (i > 0) oss << ", ";
                oss << values[i];
            }
            if (values.size() > max_values) {
                oss << ", ... (" << (values.size() - max_values) << " more)";
            }
            oss << "]\n";
        } else {
            oss << "Values: (empty or unsupported type)\n";
        }
    }

    return oss.str();
}

} // namespace onnx_parser
