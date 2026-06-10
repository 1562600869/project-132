#include "protobuf_parser.h"
#include "tensor_proto_parser.h"
#include "onnx_model_parser.h"
#include <iostream>
#include <vector>
#include <cstring>
#include <cmath>
#include <cassert>

using namespace onnx_parser;

// Helper to write varint
std::vector<uint8_t> encode_varint(uint64_t value) {
    std::vector<uint8_t> result;
    while (value > 0x7F) {
        result.push_back(static_cast<uint8_t>(value | 0x80));
        value >>= 7;
    }
    result.push_back(static_cast<uint8_t>(value));
    return result;
}

// Helper to write a protobuf field
std::vector<uint8_t> encode_field(uint32_t field_number, WireType wire_type,
                                   const std::vector<uint8_t>& value) {
    std::vector<uint8_t> result;
    uint64_t tag = (static_cast<uint64_t>(field_number) << 3) | static_cast<uint8_t>(wire_type);
    auto tag_bytes = encode_varint(tag);
    result.insert(result.end(), tag_bytes.begin(), tag_bytes.end());

    if (wire_type == WireType::LENGTH_DELIMITED) {
        auto len_bytes = encode_varint(value.size());
        result.insert(result.end(), len_bytes.begin(), len_bytes.end());
    }
    result.insert(result.end(), value.begin(), value.end());
    return result;
}

std::vector<uint8_t> encode_varint_field(uint32_t field_number, uint64_t value) {
    std::vector<uint8_t> result;
    uint64_t tag = (static_cast<uint64_t>(field_number) << 3) | static_cast<uint8_t>(WireType::VARINT);
    auto tag_bytes = encode_varint(tag);
    result.insert(result.end(), tag_bytes.begin(), tag_bytes.end());
    auto val_bytes = encode_varint(value);
    result.insert(result.end(), val_bytes.begin(), val_bytes.end());
    return result;
}

// Test 1: Parse a simple float tensor with raw_data
void test_float_tensor_raw() {
    std::cout << "Test 1: Float tensor with raw_data..." << std::endl;

    // Build a TensorProto with:
    // dims = [2, 3]
    // data_type = FLOAT (1)
    // name = "test_float"
    // raw_data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

    std::vector<uint8_t> proto;

    // dims packed: field 1, length-delimited
    {
        std::vector<uint8_t> dims_data;
        auto d1 = encode_varint(2);
        auto d2 = encode_varint(3);
        dims_data.insert(dims_data.end(), d1.begin(), d1.end());
        dims_data.insert(dims_data.end(), d2.begin(), d2.end());
        auto field = encode_field(1, WireType::LENGTH_DELIMITED, dims_data);
        proto.insert(proto.end(), field.begin(), field.end());
    }

    // data_type: field 2, varint
    {
        auto field = encode_varint_field(2, 1); // FLOAT
        proto.insert(proto.end(), field.begin(), field.end());
    }

    // name: field 8, string
    {
        std::string name = "test_float";
        std::vector<uint8_t> name_bytes(name.begin(), name.end());
        auto field = encode_field(8, WireType::LENGTH_DELIMITED, name_bytes);
        proto.insert(proto.end(), field.begin(), field.end());
    }

    // raw_data: field 9
    {
        float values[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
        std::vector<uint8_t> raw(sizeof(values));
        std::memcpy(raw.data(), values, sizeof(values));
        auto field = encode_field(9, WireType::LENGTH_DELIMITED, raw);
        proto.insert(proto.end(), field.begin(), field.end());
    }

    TensorProto tensor = TensorProtoParser::parse(proto);

    assert(tensor.name == "test_float");
    assert(tensor.dims.size() == 2);
    assert(tensor.dims[0] == 2 && tensor.dims[1] == 3);
    assert(tensor.data_type == DataType::FLOAT);
    assert(tensor.num_elements() == 6);
    assert(tensor.has_raw_data());

    std::string output = TensorProtoParser::to_string(tensor, 10);
    std::cout << output << std::endl;

    std::cout << "  PASSED" << std::endl;
}

// Test 2: Parse int64 tensor with packed int64_data
void test_int64_tensor_packed() {
    std::cout << "Test 2: Int64 tensor with packed int64_data..." << std::endl;

    std::vector<uint8_t> proto;

    // dims = [4]
    {
        std::vector<uint8_t> dims_data;
        auto d1 = encode_varint(4);
        dims_data.insert(dims_data.end(), d1.begin(), d1.end());
        auto field = encode_field(1, WireType::LENGTH_DELIMITED, dims_data);
        proto.insert(proto.end(), field.begin(), field.end());
    }

    // data_type = INT64 (7)
    {
        auto field = encode_varint_field(2, 7);
        proto.insert(proto.end(), field.begin(), field.end());
    }

    // name = "test_int64"
    {
        std::string name = "test_int64";
        std::vector<uint8_t> name_bytes(name.begin(), name.end());
        auto field = encode_field(8, WireType::LENGTH_DELIMITED, name_bytes);
        proto.insert(proto.end(), field.begin(), field.end());
    }

    // int64_data packed: field 7
    {
        std::vector<uint8_t> packed;
        for (int64_t v : {10LL, 20LL, 30LL, 40LL}) {
            auto bytes = encode_varint(static_cast<uint64_t>(v));
            packed.insert(packed.end(), bytes.begin(), bytes.end());
        }
        auto field = encode_field(7, WireType::LENGTH_DELIMITED, packed);
        proto.insert(proto.end(), field.begin(), field.end());
    }

    TensorProto tensor = TensorProtoParser::parse(proto);

    assert(tensor.name == "test_int64");
    assert(tensor.dims.size() == 1);
    assert(tensor.dims[0] == 4);
    assert(tensor.data_type == DataType::INT64);
    assert(tensor.int64_data.size() == 4);
    assert(tensor.int64_data[0] == 10);
    assert(tensor.int64_data[3] == 40);

    std::string output = TensorProtoParser::to_string(tensor, 10);
    std::cout << output << std::endl;

    std::cout << "  PASSED" << std::endl;
}

// Test 3: Parse scalar tensor (no dims)
void test_scalar_tensor() {
    std::cout << "Test 3: Scalar tensor (no dims)..." << std::endl;

    std::vector<uint8_t> proto;

    // data_type = DOUBLE (11)
    {
        auto field = encode_varint_field(2, 11);
        proto.insert(proto.end(), field.begin(), field.end());
    }

    // name = "scalar_val"
    {
        std::string name = "scalar_val";
        std::vector<uint8_t> name_bytes(name.begin(), name.end());
        auto field = encode_field(8, WireType::LENGTH_DELIMITED, name_bytes);
        proto.insert(proto.end(), field.begin(), field.end());
    }

    // double_data packed: field 10
    {
        double val = 3.14159265;
        std::vector<uint8_t> packed(sizeof(double));
        std::memcpy(packed.data(), &val, sizeof(double));
        auto field = encode_field(10, WireType::LENGTH_DELIMITED, packed);
        proto.insert(proto.end(), field.begin(), field.end());
    }

    TensorProto tensor = TensorProtoParser::parse(proto);

    assert(tensor.name == "scalar_val");
    assert(tensor.dims.empty());
    assert(tensor.num_elements() == 1);
    assert(tensor.data_type == DataType::DOUBLE);
    assert(tensor.double_data.size() == 1);
    assert(std::abs(tensor.double_data[0] - 3.14159265) < 1e-9);

    std::string output = TensorProtoParser::to_string(tensor, 10);
    std::cout << output << std::endl;

    std::cout << "  PASSED" << std::endl;
}

// Test 4: Protobuf varint encoding/decoding
void test_protobuf_parser() {
    std::cout << "Test 4: Protobuf varint parsing..." << std::endl;

    // Encode: field 1, varint 300
    std::vector<uint8_t> data;
    // tag = (1 << 3) | 0 = 8
    data.push_back(0x08);
    // value 300 = 0b100101100 -> 0xAC 0x02
    data.push_back(0xAC);
    data.push_back(0x02);

    ProtobufParser parser(data);
    Field field = parser.read_field();

    assert(field.field_number == 1);
    assert(field.wire_type == WireType::VARINT);
    assert(field.varint_value == 300);

    std::cout << "  field_number=" << field.field_number
              << " wire_type=" << static_cast<int>(field.wire_type)
              << " value=" << field.varint_value << std::endl;
    std::cout << "  PASSED" << std::endl;
}

// Test 5: Boolean tensor with raw_data
void test_bool_tensor() {
    std::cout << "Test 5: Bool tensor with raw_data..." << std::endl;

    std::vector<uint8_t> proto;

    // dims = [3]
    {
        std::vector<uint8_t> dims_data;
        auto d1 = encode_varint(3);
        dims_data.insert(dims_data.end(), d1.begin(), d1.end());
        auto field = encode_field(1, WireType::LENGTH_DELIMITED, dims_data);
        proto.insert(proto.end(), field.begin(), field.end());
    }

    // data_type = BOOL (9)
    {
        auto field = encode_varint_field(2, 9);
        proto.insert(proto.end(), field.begin(), field.end());
    }

    // raw_data: [1, 0, 1]
    {
        std::vector<uint8_t> raw = {1, 0, 1};
        auto field = encode_field(9, WireType::LENGTH_DELIMITED, raw);
        proto.insert(proto.end(), field.begin(), field.end());
    }

    TensorProto tensor = TensorProtoParser::parse(proto);

    assert(tensor.data_type == DataType::BOOL);
    assert(tensor.num_elements() == 3);

    std::string output = TensorProtoParser::to_string(tensor, 10);
    std::cout << output << std::endl;

    std::cout << "  PASSED" << std::endl;
}

// Test 6: 3D tensor
void test_3d_tensor() {
    std::cout << "Test 6: 3D float tensor [2, 2, 3]..." << std::endl;

    std::vector<uint8_t> proto;

    // dims = [2, 2, 3]
    {
        std::vector<uint8_t> dims_data;
        for (int64_t d : {2LL, 2LL, 3LL}) {
            auto bytes = encode_varint(static_cast<uint64_t>(d));
            dims_data.insert(dims_data.end(), bytes.begin(), bytes.end());
        }
        auto field = encode_field(1, WireType::LENGTH_DELIMITED, dims_data);
        proto.insert(proto.end(), field.begin(), field.end());
    }

    // data_type = FLOAT
    {
        auto field = encode_varint_field(2, 1);
        proto.insert(proto.end(), field.begin(), field.end());
    }

    // raw_data: 12 floats
    {
        std::vector<float> values(12);
        for (int i = 0; i < 12; ++i) values[i] = static_cast<float>(i) * 0.1f;
        std::vector<uint8_t> raw(values.size() * sizeof(float));
        std::memcpy(raw.data(), values.data(), raw.size());
        auto field = encode_field(9, WireType::LENGTH_DELIMITED, raw);
        proto.insert(proto.end(), field.begin(), field.end());
    }

    TensorProto tensor = TensorProtoParser::parse(proto);

    assert(tensor.dims.size() == 3);
    assert(tensor.dims[0] == 2 && tensor.dims[1] == 2 && tensor.dims[2] == 3);
    assert(tensor.num_elements() == 12);

    std::string output = TensorProtoParser::to_string(tensor, 20);
    std::cout << output << std::endl;

    std::cout << "  PASSED" << std::endl;
}

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "  ONNX TensorProto Parser - Unit Tests  " << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << std::endl;

    int passed = 0;
    int total = 0;

    try {
        test_protobuf_parser(); passed++; total++;
    } catch (const std::exception& e) {
        std::cerr << "  FAILED: " << e.what() << std::endl;
        total++;
    }

    try {
        test_float_tensor_raw(); passed++; total++;
    } catch (const std::exception& e) {
        std::cerr << "  FAILED: " << e.what() << std::endl;
        total++;
    }

    try {
        test_int64_tensor_packed(); passed++; total++;
    } catch (const std::exception& e) {
        std::cerr << "  FAILED: " << e.what() << std::endl;
        total++;
    }

    try {
        test_scalar_tensor(); passed++; total++;
    } catch (const std::exception& e) {
        std::cerr << "  FAILED: " << e.what() << std::endl;
        total++;
    }

    try {
        test_bool_tensor(); passed++; total++;
    } catch (const std::exception& e) {
        std::cerr << "  FAILED: " << e.what() << std::endl;
        total++;
    }

    try {
        test_3d_tensor(); passed++; total++;
    } catch (const std::exception& e) {
        std::cerr << "  FAILED: " << e.what() << std::endl;
        total++;
    }

    std::cout << "========================================" << std::endl;
    std::cout << "  Results: " << passed << "/" << total << " tests passed" << std::endl;
    std::cout << "========================================" << std::endl;

    return (passed == total) ? 0 : 1;
}
