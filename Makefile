CXX = clang++
SDK_PATH = /Library/Developer/CommandLineTools/SDKs/MacOSX15.5.sdk
CXXFLAGS = -std=c++17 -isysroot $(SDK_PATH) -isystem $(SDK_PATH)/usr/include/c++/v1 -Wall -Wextra -Wpedantic -O2

SRCDIR = src
BUILDDIR = build

SOURCES = $(SRCDIR)/main.cpp $(SRCDIR)/tensor_proto_parser.cpp $(SRCDIR)/onnx_model_parser.cpp
TEST_SOURCES = $(SRCDIR)/test_parser.cpp $(SRCDIR)/tensor_proto_parser.cpp $(SRCDIR)/onnx_model_parser.cpp

TARGET = $(BUILDDIR)/onnx_parser
TEST_TARGET = $(BUILDDIR)/test_parser

.PHONY: all clean test

all: $(TARGET)

$(BUILDDIR):
	mkdir -p $(BUILDDIR)

$(TARGET): $(SOURCES) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -I$(SRCDIR) -o $@ $(SOURCES)

$(TEST_TARGET): $(TEST_SOURCES) | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -I$(SRCDIR) -o $@ $(TEST_SOURCES)

test: $(TEST_TARGET)
	./$(TEST_TARGET)

clean:
	rm -rf $(BUILDDIR)
