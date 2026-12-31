// Build separately for FSST and PBC, which bundle incompatible FSST implementations.
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef USE_PBC
#include "compress-c.h"
#include "compact_reader.h"
#else
#include "fsst.h"
#endif

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    std::ifstream train(argv[2], std::ios::binary), input(argv[3], std::ios::binary);
    if (!train || !input) return 3;
    std::string line;
#ifdef USE_PBC
    CompressMethod mode = std::string(argv[1]) == "pbc" ? PBC_ONLY : PBC_FSST;
    std::string samples((std::istreambuf_iterator<char>(train)), {});
    void *builder = PBC_createTrainCtx(mode, 1);
    PBC_loadPbcTrainData(builder, samples.data(), samples.size(), TYPE_RECORD);
    char *patterns = nullptr;
    size_t model = PBC_trainPattern(builder, 50, &patterns);
    if (PBC_isError(model) || !model) return 4;
    void *codec = PBC_createCompressCtx(mode);
    // PBC_setPattern forwards ReadData's boolean success flag.
    if (!codec || !PBC_setPattern(codec, patterns, model) || PBC_getCtxPatternNum(codec) <= 0) return 5;
    CompactReader reader;
    if (mode == PBC_FSST) export_decoder(reader, patterns, model);
    size_t verbatim = 0;
    std::vector<char> packed(1<<22), decoded(1<<22);
#else
    std::vector<std::string> samples;
    while (std::getline(train,line)) samples.push_back(line);
    std::vector<size_t> lengths;
    std::vector<const unsigned char*> inputs;
    for (const auto& record : samples) {
        lengths.push_back(record.size());
        inputs.push_back(reinterpret_cast<const unsigned char*>(record.data()));
    }
    auto *encoder = fsst_create(inputs.size(), lengths.data(), inputs.data(), 0);
    unsigned char header[FSST_MAXHEADER];
    size_t model = fsst_export(encoder, header);
    fsst_decoder_t decoder;
    if (fsst_import(&decoder, header) != model) return 4;
    std::vector<unsigned char> packed, decoded;
#endif
    size_t count = 0, bytes = 0, raw = 0;
    while (std::getline(input, line)) {
        size_t n = line.size();
#ifdef USE_PBC
        if (n > (1<<19)) throw std::runtime_error("record exceeds safe PBC buffer limit");
        size_t size = PBC_compressUsingPattern(codec, line.data(), n, packed.data());
        if (PBC_isError(size)) return 6;
        // COMPRESS_NOT_COMPRESS in the pinned PBC compress/compress.h.
        if (size && packed[0] == 0x1b) ++verbatim;
        size_t restored = mode == PBC_FSST
            ? reader.DecompressUsingPattern(packed.data(), size, decoded.data())
            : PBC_decompressUsingPattern(codec, packed.data(), size, decoded.data());
#else
        packed.resize(2*n+32);
        decoded.resize(n+32);
        auto data = reinterpret_cast<const unsigned char*>(line.data());
        size_t size;
        unsigned char *start;
        if (fsst_compress(encoder, 1, &n, &data, packed.size(), packed.data(), &size, &start) != 1) return 6;
        size_t restored = fsst_decompress(&decoder, size, start, decoded.size(), decoded.data());
#endif
        if (restored != n || std::memcmp(line.data(), decoded.data(), n)) {
            std::cerr << "round trip failed at record " << count << "\n";
            return 7;
        }
        bytes += size;
        raw += n;
        count++;
    }
    if (!input.eof() || !count) return 8;
    std::cout << "\nRESULT " << model << " " << bytes << " " << raw << " " << count << "\n";
#ifdef USE_PBC
    std::cout << "PATTERNS " << PBC_getCtxPatternNum(codec) << " " << verbatim << "\n";
    PBC_freePBCDict(codec);
    PBC_freeTrainCtx(builder);
    delete[] patterns;
#else
    fsst_destroy(encoder);
#endif
}
