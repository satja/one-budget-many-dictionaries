// Use separate training and parsing calls to keep validation out of training.
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <onpair/encoding/training/trainer.h>
#include <onpair/encoding/parsing/parser.h>
#include <onpair/decoding/decoder.h>

struct Input {
    std::vector<uint8_t> data;
    std::vector<uint32_t> offsets{0};
    size_t max_length = 0;
    explicit Input(const char* path) {
        std::ifstream in(path, std::ios::binary);
        std::string line;
        while (std::getline(in, line)) {
            data.insert(data.end(), line.begin(), line.end());
            if (data.size() > UINT32_MAX) throw std::runtime_error("offset overflow");
            offsets.push_back(data.size());
            max_length = std::max(max_length, line.size());
        }
        if (!in.eof() || offsets.size() < 2) throw std::runtime_error("bad input");
    }
    size_t size() const { return offsets.size() - 1; }
};

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    Input train(argv[1]);
    onpair::encoding::TrainingConfig cfg;
    cfg.bits = 12;
    cfg.seed = 1;
    cfg.threshold = onpair::encoding::DynamicThreshold{1.0};
    auto model = onpair::encoding::train(train.data.data(), train.offsets.data(), train.size(), cfg);
    // ONPAIR01 header, bit width, two counted vectors, no decoder padding.
    size_t bytes = 8 + 1 + 4 + model.dict.offsets.back() + 4 + 4*model.dict.offsets.size();
    Input validation(argv[2]);
    onpair::Store store;
    onpair::encoding::parse(validation.data.data(), validation.offsets.data(), validation.size(),
                            model.lpm, cfg.bits, store);
    std::vector<uint8_t> buffer(validation.max_length + onpair::MAX_TOKEN_SIZE);
    for (size_t i = 0; i < validation.size(); i++) {
        size_t n = onpair::decoding::decompress(store, model.dict, i, buffer.data());
        if (n != validation.offsets[i+1]-validation.offsets[i] ||
                memcmp(buffer.data(), validation.data.data() + validation.offsets[i], n)) return 7;
    }
    // Like all record codecs we exclude the outer row boundary index.
    size_t payload = 4 + (store.packed.size()-1)*8;
    size_t index = 4 + store.boundaries.size()*4;
    std::cout << "RESULT " << bytes << " " << payload << " " << validation.data.size()
              << " " << validation.size() << " " << index << "\n";
}
