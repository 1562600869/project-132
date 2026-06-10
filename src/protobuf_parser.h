#pragma once

#include <stdint.h>
#include <string.h>
#include <string>
#include <vector>
#include <stdexcept>

namespace onnx_parser {

// Protobuf wire types
enum class WireType : uint8_t {
    VARINT = 0,
    FIXED64 = 1,
    LENGTH_DELIMITED = 2,
    START_GROUP = 3,  // deprecated
    END_GROUP = 4,    // deprecated
    FIXED32 = 5
};

// Protobuf data types
enum class DataType : int32_t {
    UNDEFINED = 0,
    FLOAT = 1,
    UINT8 = 2,
    INT8 = 3,
    UINT16 = 4,
    INT16 = 5,
    INT32 = 6,
    INT64 = 7,
    STRING = 8,
    BOOL = 9,
    FLOAT16 = 10,
    DOUBLE = 11,
    UINT32 = 12,
    UINT64 = 13,
    COMPLEX64 = 14,
    COMPLEX128 = 15,
    BFLOAT16 = 16
};

struct Field {
    uint32_t field_number;
    WireType wire_type;

    // Value storage
    uint64_t varint_value = 0;
    uint64_t fixed64_value = 0;
    uint32_t fixed32_value = 0;
    std::vector<uint8_t> length_delimited_value;
};

class ProtobufParser {
public:
    explicit ProtobufParser(const uint8_t* data, size_t size)
        : data_(data), size_(size), pos_(0) {}

    explicit ProtobufParser(const std::vector<uint8_t>& data)
        : data_(data.data()), size_(data.size()), pos_(0) {}

    bool has_more() const { return pos_ < size_; }

    size_t position() const { return pos_; }

    Field read_field() {
        if (!has_more()) {
            throw std::runtime_error("No more data to read");
        }

        Field field;
        uint64_t tag = read_varint();
        field.field_number = static_cast<uint32_t>(tag >> 3);
        field.wire_type = static_cast<WireType>(tag & 0x07);

        switch (field.wire_type) {
            case WireType::VARINT:
                field.varint_value = read_varint();
                break;
            case WireType::FIXED64:
                field.fixed64_value = read_fixed64();
                break;
            case WireType::LENGTH_DELIMITED: {
                uint64_t length = read_varint();
                if (pos_ + length > size_) {
                    throw std::runtime_error("Length delimited field exceeds buffer");
                }
                field.length_delimited_value.assign(
                    data_ + pos_, data_ + pos_ + length);
                pos_ += length;
                break;
            }
            case WireType::FIXED32:
                field.fixed32_value = read_fixed32();
                break;
            case WireType::START_GROUP:
            case WireType::END_GROUP:
                throw std::runtime_error("Groups are deprecated and not supported");
            default:
                throw std::runtime_error("Unknown wire type");
        }

        return field;
    }

    std::vector<Field> parse_all_fields() {
        std::vector<Field> fields;
        while (has_more()) {
            fields.push_back(read_field());
        }
        return fields;
    }

    // Helper to parse packed repeated fields
    template<typename T>
    static std::vector<T> parse_packed_varint(const std::vector<uint8_t>& data) {
        std::vector<T> result;
        size_t pos = 0;
        while (pos < data.size()) {
            T value = 0;
            size_t shift = 0;
            while (pos < data.size()) {
                uint8_t byte = data[pos++];
                value |= static_cast<T>(byte & 0x7F) << shift;
                if ((byte & 0x80) == 0) break;
                shift += 7;
            }
            result.push_back(value);
        }
        return result;
    }

    template<typename T>
    static std::vector<T> parse_packed_fixed(const std::vector<uint8_t>& data) {
        std::vector<T> result;
        size_t elem_size = sizeof(T);
        if (data.size() % elem_size != 0) {
            throw std::runtime_error("Invalid packed fixed data size");
        }
        result.resize(data.size() / elem_size);
        std::memcpy(result.data(), data.data(), data.size());
        return result;
    }

private:
    uint64_t read_varint() {
        uint64_t result = 0;
        int shift = 0;
        while (pos_ < size_) {
            uint8_t byte = data_[pos_++];
            result |= static_cast<uint64_t>(byte & 0x7F) << shift;
            if ((byte & 0x80) == 0) {
                return result;
            }
            shift += 7;
            if (shift >= 64) {
                throw std::runtime_error("Varint too long");
            }
        }
        throw std::runtime_error("Unexpected end of data while reading varint");
    }

    uint64_t read_fixed64() {
        if (pos_ + 8 > size_) {
            throw std::runtime_error("Not enough data for fixed64");
        }
        uint64_t value;
        std::memcpy(&value, data_ + pos_, 8);
        pos_ += 8;
        return value;
    }

    uint32_t read_fixed32() {
        if (pos_ + 4 > size_) {
            throw std::runtime_error("Not enough data for fixed32");
        }
        uint32_t value;
        std::memcpy(&value, data_ + pos_, 4);
        pos_ += 4;
        return value;
    }

    const uint8_t* data_;
    size_t size_;
    size_t pos_;
};

} // namespace onnx_parser
