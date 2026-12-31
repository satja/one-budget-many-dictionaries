// Decode PBC-FSST from the pattern prefix and the public FSST symbol export.
// No serialized trainer state or encoder hash tables reach the reader.
#include "compress/pbc_only_compress.h"
#include "compress/pbc_fsst_compress.h"

class CompactReader : public PBC::PBC_ONLY_Compress {
    pbc_fsst_decoder_t decoder{};
    size_t ApplySecondaryDecoding(const char* data, int length, char* out, int capacity) override {
        return pbc_fsst_decompress(&decoder, length, reinterpret_cast<unsigned char*>(const_cast<char*>(data)),
                                   capacity, reinterpret_cast<unsigned char*>(out));
    }
public:
    void load(const std::vector<char>& prefix, unsigned char* symbols, unsigned int n) {
        if (!ReadData(prefix.data(), prefix.size()) || !n || pbc_fsst_import(&decoder, symbols) != n)
            throw std::runtime_error("invalid compact model");
    }
};

static void export_decoder(CompactReader& reader, const char* data, size_t size) {
    size_t pos = 0;
    auto read_length = [&]() {
        int32_t n;
        if (pos + sizeof(n) > size) throw std::runtime_error("short PBC model");
        std::memcpy(&n, data + pos, sizeof(n));
        pos += sizeof(n);
        if (n < 0 || static_cast<size_t>(n) > size - pos) throw std::runtime_error("invalid length");
        return n;
    };
    int count = read_length();
    for (int i = 0; i < count; ++i) {
        int length = read_length();
        pos += length;
    }
    if (pos >= size) throw std::runtime_error("missing FSST encoder");
    PBC::PBC_FSST_Compress loader;
    auto* encoder = loader.deserializeEncoder(data + pos, size - pos);
    unsigned char symbols[FSST_MAXHEADER];
    unsigned int n = pbc_fsst_export(encoder, symbols);
    pbc_fsst_destroy(encoder);
    if (n > sizeof(symbols)) throw std::runtime_error("invalid export");
    reader.load(std::vector<char>(data, data + pos), symbols, n);
    std::cout << "\nDECODER " << pos << " " << n << "\n";
}
