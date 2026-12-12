#pragma once
// GridShape and KernelArg for brokernel CPU/GPU kernel dispatch.

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace brokernel {

/// 1D, 2D or 3D grid extent for kernel dispatch and point queries.
struct GridShape {
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t depth = 1;

    constexpr GridShape() noexcept = default;
    constexpr explicit GridShape(uint32_t w, uint32_t h = 1, uint32_t d = 1) noexcept
        : width(w), height(h), depth(d) {}

    constexpr size_t total_points() const noexcept {
        return static_cast<size_t>(width) * static_cast<size_t>(height) * static_cast<size_t>(depth);
    }
};

/// Argument passed to a kernel at evaluation or dispatch time (CPU or GPU).
/// Supports scalars, vectors/structs (as flattened scalars or byte spans), and
/// host memory buffers (for `store` and `stencil` parameters).
class KernelArg {
public:
    enum class Kind : uint8_t {
        I32 = 0,
        U32,
        I64,
        U64,
        F32,
        F64,
        Buffer,      // Host pointer + byte size (for store / stencil)
        Device,      // Device address + byte size + capacity (a store on a GPU, gpu_launch)
        ScalarsF32,  // Multi-component f32 vector/struct
        ScalarsF64,  // Multi-component f64 vector/struct
        ScalarsI32,  // Multi-component i32 vector/struct
    };

    KernelArg() = default;
    KernelArg(int32_t v) noexcept : kind_(Kind::I32), i64_(v) {}          // NOLINT
    KernelArg(uint32_t v) noexcept : kind_(Kind::U32), u64_(v) {}         // NOLINT
    KernelArg(int64_t v) noexcept : kind_(Kind::I64), i64_(v) {}          // NOLINT
    KernelArg(uint64_t v) noexcept : kind_(Kind::U64), u64_(v) {}         // NOLINT
    KernelArg(float v) noexcept : kind_(Kind::F32), f64_(v) {}            // NOLINT
    KernelArg(double v) noexcept : kind_(Kind::F64), f64_(v) {}           // NOLINT
    KernelArg(bool v) noexcept : kind_(Kind::I32), i64_(v ? 1 : 0) {}     // NOLINT

    static KernelArg buffer(void* data, size_t byte_size) noexcept {
        KernelArg a;
        a.kind_ = Kind::Buffer;
        a.ptr_ = data;
        a.byte_size_ = byte_size;
        return a;
    }

    static KernelArg buffer(const void* data, size_t byte_size) noexcept {
        KernelArg a;
        a.kind_ = Kind::Buffer;
        a.ptr_ = const_cast<void*>(data);
        a.byte_size_ = byte_size;
        a.read_only_ = true;
        return a;
    }

    // A store in GPU memory, for gpu_launch: its device address, its bytes
    // (its elements are bytes / the element size) and the bytes behind the
    // address, at least one element even for an empty store (a bounded access
    // outside the store still reads element 0 and discards it).
    static KernelArg device(uint64_t address, size_t byte_size, size_t capacity) noexcept {
        KernelArg a;
        a.kind_ = Kind::Device;
        a.u64_ = address;
        a.byte_size_ = byte_size;
        a.capacity_ = capacity;
        return a;
    }

    template <typename T>
    static KernelArg store(std::vector<T>& vec) noexcept {
        return buffer(vec.data(), vec.size() * sizeof(T));
    }

    template <typename T>
    static KernelArg store(const std::vector<T>& vec) noexcept {
        return buffer(vec.data(), vec.size() * sizeof(T));
    }

    template <typename T>
    static KernelArg store(std::span<T> sp) noexcept {
        return buffer(sp.data(), sp.size_bytes());
    }

    template <typename T>
    static KernelArg store(std::span<const T> sp) noexcept {
        return buffer(sp.data(), sp.size_bytes());
    }

    static KernelArg vec2f(float x, float y) {
        KernelArg a;
        a.kind_ = Kind::ScalarsF32;
        a.f32_vals_ = {x, y};
        return a;
    }
    static KernelArg vec3f(float x, float y, float z) {
        KernelArg a;
        a.kind_ = Kind::ScalarsF32;
        a.f32_vals_ = {x, y, z};
        return a;
    }
    static KernelArg vec4f(float x, float y, float z, float w) {
        KernelArg a;
        a.kind_ = Kind::ScalarsF32;
        a.f32_vals_ = {x, y, z, w};
        return a;
    }
    static KernelArg vec2d(double x, double y) {
        KernelArg a;
        a.kind_ = Kind::ScalarsF64;
        a.f64_vals_ = {x, y};
        return a;
    }
    static KernelArg vec3d(double x, double y, double z) {
        KernelArg a;
        a.kind_ = Kind::ScalarsF64;
        a.f64_vals_ = {x, y, z};
        return a;
    }
    static KernelArg vec4d(double x, double y, double z, double w) {
        KernelArg a;
        a.kind_ = Kind::ScalarsF64;
        a.f64_vals_ = {x, y, z, w};
        return a;
    }
    static KernelArg vec2i(int32_t x, int32_t y) {
        KernelArg a;
        a.kind_ = Kind::ScalarsI32;
        a.i32_vals_ = {x, y};
        return a;
    }
    static KernelArg vec3i(int32_t x, int32_t y, int32_t z) {
        KernelArg a;
        a.kind_ = Kind::ScalarsI32;
        a.i32_vals_ = {x, y, z};
        return a;
    }
    static KernelArg vec4i(int32_t x, int32_t y, int32_t z, int32_t w) {
        KernelArg a;
        a.kind_ = Kind::ScalarsI32;
        a.i32_vals_ = {x, y, z, w};
        return a;
    }

    Kind kind() const noexcept { return kind_; }
    int32_t as_i32() const noexcept;
    uint32_t as_u32() const noexcept;
    int64_t as_i64() const noexcept;
    uint64_t as_u64() const noexcept;
    float as_f32() const noexcept;
    double as_f64() const noexcept;

    void* buffer_ptr() const noexcept { return ptr_; }
    size_t buffer_bytes() const noexcept { return byte_size_; }
    bool is_read_only() const noexcept { return read_only_; }
    uint64_t device_address() const noexcept { return kind_ == Kind::Device ? u64_ : 0; }
    size_t device_capacity() const noexcept { return capacity_; }

    const std::vector<float>& f32_values() const noexcept { return f32_vals_; }
    const std::vector<double>& f64_values() const noexcept { return f64_vals_; }
    const std::vector<int32_t>& i32_values() const noexcept { return i32_vals_; }

private:
    Kind kind_ = Kind::I32;
    int64_t i64_ = 0;
    uint64_t u64_ = 0;
    double f64_ = 0.0;
    void* ptr_ = nullptr;
    size_t byte_size_ = 0;
    size_t capacity_ = 0;
    bool read_only_ = false;
    std::vector<float> f32_vals_;
    std::vector<double> f64_vals_;
    std::vector<int32_t> i32_vals_;
};

} // namespace brokernel
