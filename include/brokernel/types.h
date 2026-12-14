#pragma once
// Type system for brokernel: scalars (including first-class f64), vectors,
// fixed arrays, structs, grids, stencils, stores, images, and samplers.

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace brokernel {

enum class ScalarKind : uint8_t {
    Void = 0,
    Bool = 1,
    I32 = 2,
    U32 = 3,
    I64 = 4,
    U64 = 5,
    F32 = 6,
    F64 = 7,
    DF32 = 8,
};

enum class AccessMode : uint8_t {
    Read = 0,
    Write = 1,
    ReadWrite = 2,
};

enum class TypeKind : uint8_t {
    Void = 0,
    Scalar = 1,
    Vector = 2,
    Array = 3,
    Struct = 4,
    Grid = 5,
    Stencil = 6,
    Store = 7,
    Image = 8,
    Sampler = 9,
    Uniform = 10,   // a uniform buffer at a descriptor holding one T (std140)
    Buffer = 11,    // a storage buffer at a descriptor, an array of T (std430)
    AccelStruct = 12, // a Vulkan acceleration structure (TLAS) at a descriptor
    RayQuery = 13,    // an opaque function-local SPV_KHR_ray_query handle
};

/// Value type descriptor.
struct Type {
    TypeKind kind = TypeKind::Void;
    ScalarKind scalar = ScalarKind::Void;
    uint32_t dimension = 0;       // Vector lanes (2..4), Grid/Store/Stencil/Image dim (1..3), or Array length
    int32_t stencil_radius = 0;   // Stencil radius (>= 0, or -1 when inferred from accesses)
    AccessMode access = AccessMode::ReadWrite;
    uint32_t struct_id = UINT32_MAX;
    std::string struct_name;
    uint32_t newtype_id = UINT32_MAX;
    std::string newtype_name;
    uint32_t enum_id = UINT32_MAX;
    std::string enum_name;

    // For composite stores/stencils/arrays whose element is a vector, struct, or nested array:
    TypeKind elem_kind = TypeKind::Scalar;
    uint32_t elem_lanes = 1;
    std::shared_ptr<const Type> nested_elem;
    // Images and samplers: an array of layers, a depth texture read by
    // comparison, a cube.
    // kImageSeparate: a texture sampled through a separate `sampler` (a
    // Sampler type with it); kSamplerOnly: that sampler.
    // kImageMultisampled: several samples a texel (a 2D one), only fetched,
    // by sample.
    static constexpr uint8_t kImageArrayed = 1, kImageShadow = 2, kImageCube = 4, kImageSeparate = 8,
                             kSamplerOnly = 16, kMatrix = 32, kImageMultisampled = 64;
    uint8_t image_flags = 0;

    static Type void_type() noexcept { return Type{}; }
    static Type scalar_type(ScalarKind s) noexcept {
        if (s == ScalarKind::Void) return void_type();
        Type t;
        t.kind = TypeKind::Scalar;
        t.scalar = s;
        t.dimension = 1;
        return t;
    }
    static Type bool_type() noexcept { return scalar_type(ScalarKind::Bool); }
    static Type i32() noexcept { return scalar_type(ScalarKind::I32); }
    static Type u32() noexcept { return scalar_type(ScalarKind::U32); }
    static Type i64() noexcept { return scalar_type(ScalarKind::I64); }
    static Type u64() noexcept { return scalar_type(ScalarKind::U64); }
    static Type f32() noexcept { return scalar_type(ScalarKind::F32); }
    static Type f64() noexcept { return scalar_type(ScalarKind::F64); }
    static Type df32() noexcept { return scalar_type(ScalarKind::DF32); }

    static Type vec(ScalarKind s, uint32_t lanes) noexcept {
        if (lanes <= 1) return scalar_type(s);
        Type t;
        t.kind = TypeKind::Vector;
        t.scalar = s;
        t.dimension = lanes;
        return t;
    }

    static Type array_of(const Type& elem, uint32_t length) {
        Type t;
        t.kind = TypeKind::Array;
        t.scalar = elem.scalar;
        t.dimension = length;
        t.elem_kind = elem.kind;
        t.elem_lanes = elem.is_vector() ? elem.dimension : 1;
        t.struct_id = elem.struct_id;
        t.struct_name = elem.struct_name;
        if (elem.is_array() || elem.is_newtype() || elem.is_enum()) t.nested_elem = std::make_shared<Type>(elem);
        return t;
    }

    static Type mat(ScalarKind s, uint32_t cols, uint32_t rows = 0) {
        if (rows == 0) rows = cols;
        Type t = array_of(vec(s, rows), cols);
        t.image_flags |= kMatrix;
        return t;
    }

    static Type make_struct(uint32_t id, std::string name) {
        Type t;
        t.kind = TypeKind::Struct;
        t.struct_id = id;
        t.struct_name = std::move(name);
        return t;
    }

    static Type make_newtype(uint32_t id, std::string name, const Type& underlying) {
        Type t = underlying;
        t.newtype_id = id;
        t.newtype_name = std::move(name);
        return t;
    }

    static Type make_enum(uint32_t id, std::string name, ScalarKind underlying = ScalarKind::I32) {
        Type t = scalar_type(underlying);
        t.enum_id = id;
        t.enum_name = std::move(name);
        return t;
    }

    static Type grid(uint32_t dim) noexcept {
        Type t;
        t.kind = TypeKind::Grid;
        t.dimension = dim;
        return t;
    }

    static Type stencil(const Type& elem, uint32_t dim, int32_t radius = -1) {
        Type t;
        t.kind = TypeKind::Stencil;
        t.scalar = elem.scalar;
        t.dimension = dim;
        t.stencil_radius = radius;
        t.access = AccessMode::Read;
        t.elem_kind = elem.kind;
        t.elem_lanes = elem.is_vector() ? elem.dimension : 1;
        t.struct_id = elem.struct_id;
        t.struct_name = elem.struct_name;
        if (elem.is_array() || elem.is_newtype() || elem.is_enum()) t.nested_elem = std::make_shared<Type>(elem);
        return t;
    }

    static Type store(const Type& elem, uint32_t dim, AccessMode mode = AccessMode::ReadWrite) {
        Type t;
        t.kind = TypeKind::Store;
        t.scalar = elem.scalar;
        t.dimension = dim;
        t.access = mode;
        t.elem_kind = elem.kind;
        t.elem_lanes = elem.is_vector() ? elem.dimension : 1;
        t.struct_id = elem.struct_id;
        t.struct_name = elem.struct_name;
        if (elem.is_array() || elem.is_newtype() || elem.is_enum()) t.nested_elem = std::make_shared<Type>(elem);
        return t;
    }

    static Type image(const Type& elem, uint32_t dim, AccessMode mode = AccessMode::ReadWrite, uint8_t flags = 0) {
        Type t;
        t.kind = TypeKind::Image;
        t.scalar = elem.scalar;
        t.dimension = dim;
        t.access = mode;
        t.elem_kind = elem.kind;
        t.elem_lanes = elem.is_vector() ? elem.dimension : 1;
        t.image_flags = flags;
        return t;
    }

    // A sampled texture of `dim` dimensions (a cube's are its 3 direction
    // components), `flags` kImage*: its texel `elem`, or f32 for a shadow.
    static Type sampler(const Type& elem, uint32_t dim, uint8_t flags = 0) {
        Type t;
        t.kind = TypeKind::Sampler;
        t.scalar = elem.scalar;
        t.dimension = dim;
        t.access = AccessMode::Read;
        t.elem_kind = elem.kind;
        t.elem_lanes = elem.is_vector() ? elem.dimension : 1;
        t.image_flags = flags;
        return t;
    }

    // uniform<T> (kind Uniform) or buffer<T> / read_buffer<T> (kind Buffer).
    static Type block(TypeKind k, const Type& elem, AccessMode mode = AccessMode::Read) {
        Type t;
        t.kind = k;
        t.scalar = elem.scalar;
        t.dimension = elem.is_array() ? elem.dimension : 1;
        t.access = mode;
        t.elem_kind = elem.kind;
        t.elem_lanes = elem.is_vector() ? elem.dimension : 1;
        t.struct_id = elem.struct_id;
        t.struct_name = elem.struct_name;
        if (elem.is_array() || elem.is_newtype() || elem.is_enum()) t.nested_elem = std::make_shared<Type>(elem);
        return t;
    }

    static Type accel_struct() noexcept {
        Type t;
        t.kind = TypeKind::AccelStruct;
        t.access = AccessMode::Read;
        return t;
    }

    static Type ray_query() noexcept {
        Type t;
        t.kind = TypeKind::RayQuery;
        return t;
    }

    bool image_arrayed() const noexcept { return (image_flags & kImageArrayed) != 0; }
    bool image_shadow() const noexcept { return (image_flags & kImageShadow) != 0; }
    bool image_cube() const noexcept { return (image_flags & kImageCube) != 0; }
    bool image_multisampled() const noexcept { return (image_flags & kImageMultisampled) != 0; }
    bool image_separate() const noexcept { return (image_flags & kImageSeparate) != 0; }
    bool sampler_only() const noexcept { return (image_flags & kSamplerOnly) != 0; }
    // An image's or a sampler's coordinate components: its dimensions and,
    // for an array, the layer.
    uint32_t image_coords() const noexcept { return dimension + (image_arrayed() ? 1 : 0); }

    bool is_void() const noexcept { return kind == TypeKind::Void; }
    bool is_scalar() const noexcept { return kind == TypeKind::Scalar; }
    bool is_vector() const noexcept { return kind == TypeKind::Vector; }
    bool is_array() const noexcept { return kind == TypeKind::Array; }
    bool is_matrix() const noexcept {
        return kind == TypeKind::Array && (image_flags & kMatrix) != 0 && elem_kind == TypeKind::Vector;
    }
    bool is_struct() const noexcept { return kind == TypeKind::Struct; }
    bool is_newtype() const noexcept { return newtype_id != UINT32_MAX; }
    bool is_enum() const noexcept { return enum_id != UINT32_MAX; }
    Type unwrapped() const {
        if (!is_newtype()) return *this;
        Type t = *this;
        t.newtype_id = UINT32_MAX;
        t.newtype_name.clear();
        return t;
    }
    bool is_grid() const noexcept { return kind == TypeKind::Grid; }
    bool is_stencil() const noexcept { return kind == TypeKind::Stencil; }
    bool is_store() const noexcept { return kind == TypeKind::Store; }
    bool is_image() const noexcept { return kind == TypeKind::Image; }
    bool is_sampler() const noexcept { return kind == TypeKind::Sampler; }
    bool is_uniform() const noexcept { return kind == TypeKind::Uniform; }
    bool is_buffer() const noexcept { return kind == TypeKind::Buffer; }
    bool is_block() const noexcept { return is_uniform() || is_buffer(); }
    bool is_accel_struct() const noexcept { return kind == TypeKind::AccelStruct; }
    bool is_ray_query() const noexcept { return kind == TypeKind::RayQuery; }
    bool is_resource() const noexcept {
        return is_grid() || is_stencil() || is_store() || is_image() || is_sampler() || is_block() ||
               is_accel_struct();
    }

    bool is_bool() const noexcept { return is_scalar() && scalar == ScalarKind::Bool; }
    bool is_i32() const noexcept { return is_scalar() && scalar == ScalarKind::I32; }
    bool is_u32() const noexcept { return is_scalar() && scalar == ScalarKind::U32; }
    bool is_i64() const noexcept { return is_scalar() && scalar == ScalarKind::I64; }
    bool is_u64() const noexcept { return is_scalar() && scalar == ScalarKind::U64; }
    bool is_f32() const noexcept { return is_scalar() && scalar == ScalarKind::F32; }
    bool is_f64() const noexcept { return is_scalar() && scalar == ScalarKind::F64; }
    bool is_df32() const noexcept { return is_scalar() && scalar == ScalarKind::DF32; }

    bool is_float_scalar() const noexcept {
        return is_scalar() && (scalar == ScalarKind::F32 || scalar == ScalarKind::F64 || scalar == ScalarKind::DF32);
    }
    bool is_float() const noexcept {
        return (is_scalar() || is_vector()) &&
               (scalar == ScalarKind::F32 || scalar == ScalarKind::F64 || scalar == ScalarKind::DF32);
    }
    bool is_signed_int() const noexcept {
        return (is_scalar() || is_vector()) && (scalar == ScalarKind::I32 || scalar == ScalarKind::I64);
    }
    bool is_unsigned_int() const noexcept {
        return (is_scalar() || is_vector()) && (scalar == ScalarKind::U32 || scalar == ScalarKind::U64);
    }
    bool is_integer() const noexcept { return is_signed_int() || is_unsigned_int(); }
    bool is_numeric() const noexcept { return is_float() || is_integer(); }
    bool is_64bit() const noexcept {
        return scalar == ScalarKind::F64 || scalar == ScalarKind::I64 || scalar == ScalarKind::U64;
    }

    Type element_type() const {
        if (is_vector()) return scalar_type(scalar);
        if (is_array() || is_store() || is_stencil() || is_image() || is_sampler() || is_block()) {
            if (nested_elem) return *nested_elem;
            if (elem_kind == TypeKind::Struct) return make_struct(struct_id, struct_name);
            if (elem_kind == TypeKind::Vector) return vec(scalar, elem_lanes);
            return scalar_type(scalar);
        }
        return *this;
    }

    uint32_t scalar_size_bytes() const noexcept;
    uint32_t size_in_bytes() const noexcept;
    std::string to_string() const;

    bool operator==(const Type& o) const noexcept;
    bool operator!=(const Type& o) const noexcept { return !(*this == o); }
};

struct StructField {
    std::string name;
    Type type;
    uint32_t byte_offset = 0;
    uint32_t flat_leaf_offset = 0;
    uint32_t flat_leaf_count = 1;
};

struct StructDef {
    uint32_t id = 0;
    std::string name;
    std::vector<StructField> fields;
    uint32_t byte_size = 0;
    uint32_t flat_leaf_count = 0;

    const StructField* find_field(std::string_view fname) const noexcept;
};

struct NewtypeDef {
    uint32_t id = 0;
    std::string name;
    Type underlying;
};

struct EnumDef {
    uint32_t id = 0;
    std::string name;
    ScalarKind underlying = ScalarKind::I32;
};

class TypeRegistry {
public:
    uint32_t register_struct(StructDef def);
    const StructDef* find_struct(uint32_t id) const noexcept;
    const StructDef* find_struct(std::string_view name) const noexcept;
    const std::vector<StructDef>& structs() const noexcept { return structs_; }

    uint32_t register_newtype(NewtypeDef def);
    const NewtypeDef* find_newtype(uint32_t id) const noexcept;
    const NewtypeDef* find_newtype(std::string_view name) const noexcept;
    const std::vector<NewtypeDef>& newtypes() const noexcept { return newtypes_; }
    Type unwrap_newtype(const Type& t) const;

    uint32_t register_enum(EnumDef def);
    const EnumDef* find_enum(uint32_t id) const noexcept;
    const EnumDef* find_enum(std::string_view name) const noexcept;
    const std::vector<EnumDef>& enums() const noexcept { return enums_; }

    /// Flattens any scalar, vector, array, or struct type into its primitive ScalarKind leaves.
    std::vector<ScalarKind> flatten_scalars(const Type& t) const;
    uint32_t flat_leaf_count(const Type& t) const;
    uint32_t byte_size(const Type& t) const;

    /// A type's size and alignment in a buffer at a descriptor: std140 (a
    /// uniform<T>) or std430 (a buffer<T>'s element).
    struct BlockLayout {
        uint32_t size = 0, align = 0;
    };
    BlockLayout block_layout(const Type& t, bool std140) const;
    /// The distance between an array's elements of type `elem`.
    uint32_t block_stride(const Type& elem, bool std140) const;
    /// A struct field's byte offset (UINT32_MAX when it has no such field).
    uint32_t block_field_offset(const StructDef& sdef, std::string_view field, bool std140) const;

private:
    struct CachedStructLayout {
        bool valid = false;
        BlockLayout layout;
        std::vector<uint32_t> field_offsets;
    };
    const CachedStructLayout& cached_struct_layout(uint32_t id, bool std140) const;

    std::vector<StructDef> structs_;
    std::vector<NewtypeDef> newtypes_;
    std::vector<EnumDef> enums_;
    mutable std::vector<CachedStructLayout> layout_cache_std140_;
    mutable std::vector<CachedStructLayout> layout_cache_std430_;
};

const char* scalar_name(ScalarKind s) noexcept;
bool can_Read(AccessMode m) noexcept;
bool can_Write(AccessMode m) noexcept;

} // namespace brokernel
