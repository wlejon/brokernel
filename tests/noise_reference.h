// The std::noise reference: FastNoise2's outputs (Auburn's MIT library,
// which std::noise ports) recorded at a fixed set of positions, so
// std::noise is held to them without the library. tests/noise_reference.bin
// carries the positions as well as the values: noise hashes its input's bits,
// so positions computed again on another platform could differ by an ulp and
// land in another cell.
//
// The file, little-endian: "BKNR", u32 points, u32 entries; px, py, pz, pw
// (points floats each); then per entry u32 name length, the name, and points
// floats. The entries are the f32 nodes by test name ("Simplex 3D", ...),
// "Simplex 3D f64 planet" (positions + 6,371,000 in f64), "Planet fields"
// (the planet's summed fields at 100 * position about (0.36, 0.48, 0.8) * R,
// FastNoise2's offsets applied in float) and "Planet point" (the same fields
// at each position in f64, one at a time).

#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

struct NoiseReference {
    std::vector<float> px, py, pz, pw;
    std::map<std::string, std::vector<float>> values;
    const std::vector<float>* find(const std::string& name) const {
        auto it = values.find(name);
        return it == values.end() ? nullptr : &it->second;
    }
};

inline bool load_noise_reference(const std::string& path, NoiseReference& out, std::string* error) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (error) *error = "cannot open " + path;
        return false;
    }
    std::vector<char> bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    size_t at = 0;
    auto take = [&](void* dst, size_t n) {
        if (at + n > bytes.size()) return false;
        std::memcpy(dst, bytes.data() + at, n);
        at += n;
        return true;
    };
    char magic[4];
    uint32_t points = 0, entries = 0;
    if (!take(magic, 4) || std::memcmp(magic, "BKNR", 4) != 0 || !take(&points, 4) || !take(&entries, 4)) {
        if (error) *error = path + " is not a noise reference file";
        return false;
    }
    auto floats = [&](std::vector<float>& v) {
        v.resize(points);
        return take(v.data(), points * sizeof(float));
    };
    if (!floats(out.px) || !floats(out.py) || !floats(out.pz) || !floats(out.pw)) {
        if (error) *error = path + " is truncated";
        return false;
    }
    for (uint32_t e = 0; e < entries; ++e) {
        uint32_t len = 0;
        std::string name;
        if (!take(&len, 4) || len > 256) {
            if (error) *error = path + " is truncated";
            return false;
        }
        name.resize(len);
        if (!take(name.data(), len) || !floats(out.values[name])) {
            if (error) *error = path + " is truncated";
            return false;
        }
    }
    return true;
}
