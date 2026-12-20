#include "brokernel/types.h"

#include <limits>
#include <sstream>

namespace brokernel {

const char* scalar_name(ScalarKind s) noexcept {
    switch (s) {
        case ScalarKind::Void: return "void";
        case ScalarKind::Bool: return "bool";
        case ScalarKind::I32:  return "i32";
        case ScalarKind::U32:  return "u32";
        case ScalarKind::I64:  return "i64";
        case ScalarKind::U64:  return "u64";
        case ScalarKind::F32:  return "f32";
        case ScalarKind::F64:  return "f64";
        case ScalarKind::DF32: return "df32";
    }
    return "unknown";
}

bool can_Read(AccessMode m) noexcept {
    return m == AccessMode::Read || m == AccessMode::ReadWrite;
}

bool can_Write(AccessMode m) noexcept {
    return m == AccessMode::Write || m == AccessMode::ReadWrite;
}

uint32_t Type::scalar_size_bytes() const noexcept {
    switch (scalar) {
        case ScalarKind::Void: return 0;
        case ScalarKind::Bool:
        case ScalarKind::I32:
        case ScalarKind::U32:
        case ScalarKind::F32:  return 4;
        case ScalarKind::I64:
        case ScalarKind::U64:
        case ScalarKind::F64:
        case ScalarKind::DF32: return 8;
    }
    return 0;
}

uint32_t Type::size_in_bytes() const noexcept {
    switch (kind) {
        case TypeKind::Void:   return 0;
        case TypeKind::Scalar: return scalar_size_bytes();
        case TypeKind::Vector: return scalar_size_bytes() * dimension;
        case TypeKind::Array:  return element_type().size_in_bytes() * dimension;
        case TypeKind::Struct: return 0; // Use TypeRegistry::byte_size for structs
        case TypeKind::Grid:   return 0;
        case TypeKind::Stencil:
        case TypeKind::Store:  return 8; // 64-bit buffer device address / pointer
        case TypeKind::Image:
        case TypeKind::Sampler:
        case TypeKind::Uniform:
        case TypeKind::Buffer:
        case TypeKind::AccelStruct:
        case TypeKind::RayQuery: return 0;
    }
    return 0;
}

std::string Type::to_string() const {
    if (is_newtype()) return newtype_name;
    if (is_enum()) return enum_name;
    std::ostringstream oss;
    switch (kind) {
        case TypeKind::Void:
            return "void";
        case TypeKind::Scalar:
            return scalar_name(scalar);
        case TypeKind::Vector:
            oss << "vec" << dimension << "<" << scalar_name(scalar) << ">";
            return oss.str();
        case TypeKind::Array:
            oss << "array<" << element_type().to_string() << ", " << dimension << ">";
            return oss.str();
        case TypeKind::Struct:
            return struct_name.empty() ? "struct" : struct_name;
        case TypeKind::Grid:
            oss << "grid<" << dimension << ">";
            return oss.str();
        case TypeKind::Stencil:
            oss << "stencil<" << element_type().to_string() << ", " << dimension;
            if (stencil_radius >= 0) oss << ", " << stencil_radius;
            oss << ">";
            return oss.str();
        case TypeKind::Store: {
            const char* prefix = "rw_store";
            if (access == AccessMode::Read) prefix = "read_store";
            else if (access == AccessMode::Write) prefix = "write_store";
            oss << prefix << "<" << element_type().to_string() << ", " << dimension << ">";
            return oss.str();
        }
        case TypeKind::Image:
        case TypeKind::Sampler:
            if (sampler_only()) return "sampler";
            oss << (kind == TypeKind::Image ? "image" : image_separate() ? "texture" : "sampler");
            if (image_cube()) oss << "_cube";
            else oss << dimension << "d";
            if (image_arrayed()) oss << "_array";
            if (image_multisampled()) oss << "_ms";
            if (image_shadow()) return oss.str() + "_shadow";
            oss << "<" << element_type().to_string() << ">";
            return oss.str();
        case TypeKind::Uniform:
            return "uniform<" + element_type().to_string() + ">";
        case TypeKind::Buffer:
            return std::string(access == AccessMode::Read ? "read_buffer<" : "buffer<") + element_type().to_string() + ">";
        case TypeKind::AccelStruct:
            return "accel_struct";
        case TypeKind::RayQuery:
            return "ray_query";
    }
    return "unknown";
}

bool Type::operator==(const Type& o) const noexcept {
    if (kind != o.kind) return false;
    if (newtype_id != o.newtype_id) return false;
    if (enum_id != o.enum_id) return false;
    switch (kind) {
        case TypeKind::Void:
            return true;
        case TypeKind::Scalar:
            return scalar == o.scalar;
        case TypeKind::Vector:
            return scalar == o.scalar && dimension == o.dimension;
        case TypeKind::Array:
            if (static_cast<bool>(nested_elem) != static_cast<bool>(o.nested_elem)) return false;
            if (nested_elem && *nested_elem != *o.nested_elem) return false;
            return scalar == o.scalar && dimension == o.dimension &&
                   elem_kind == o.elem_kind && elem_lanes == o.elem_lanes &&
                   struct_id == o.struct_id;
        case TypeKind::Struct:
            return struct_id == o.struct_id && struct_name == o.struct_name;
        case TypeKind::Grid:
            return dimension == o.dimension;
        case TypeKind::Stencil:
            if (static_cast<bool>(nested_elem) != static_cast<bool>(o.nested_elem)) return false;
            if (nested_elem && *nested_elem != *o.nested_elem) return false;
            return scalar == o.scalar && dimension == o.dimension &&
                   elem_kind == o.elem_kind && elem_lanes == o.elem_lanes &&
                   struct_id == o.struct_id &&
                   (stencil_radius < 0 || o.stencil_radius < 0 || stencil_radius == o.stencil_radius);
        case TypeKind::Store:
            if (static_cast<bool>(nested_elem) != static_cast<bool>(o.nested_elem)) return false;
            if (nested_elem && *nested_elem != *o.nested_elem) return false;
            return scalar == o.scalar && dimension == o.dimension &&
                   access == o.access && elem_kind == o.elem_kind &&
                   elem_lanes == o.elem_lanes && struct_id == o.struct_id;
        case TypeKind::Image:
        case TypeKind::Sampler:
            return scalar == o.scalar && dimension == o.dimension &&
                   elem_kind == o.elem_kind && elem_lanes == o.elem_lanes && image_flags == o.image_flags;
        case TypeKind::Uniform:
        case TypeKind::Buffer:
            if (static_cast<bool>(nested_elem) != static_cast<bool>(o.nested_elem)) return false;
            if (nested_elem && *nested_elem != *o.nested_elem) return false;
            return scalar == o.scalar && access == o.access && elem_kind == o.elem_kind &&
                   elem_lanes == o.elem_lanes && struct_id == o.struct_id;
        case TypeKind::AccelStruct:
        case TypeKind::RayQuery:
            return true;
    }
    return false;
}

const StructField* StructDef::find_field(std::string_view fname) const noexcept {
    for (const auto& f : fields) {
        if (f.name == fname) return &f;
    }
    return nullptr;
}

uint32_t TypeRegistry::register_struct(StructDef def) {
    for (const auto& existing : structs_) {
        if (existing.name == def.name) {
            return existing.id;
        }
    }
    uint32_t id = static_cast<uint32_t>(structs_.size());
    def.id = id;
    uint32_t byte_off = 0;
    uint32_t leaf_off = 0;
    for (auto& f : def.fields) {
        uint32_t f_bytes = byte_size(f.type);
        uint32_t f_leaves = flat_leaf_count(f.type);
        f.byte_offset = byte_off;
        f.flat_leaf_offset = leaf_off;
        f.flat_leaf_count = f_leaves;
        byte_off += f_bytes;
        leaf_off += f_leaves;
    }
    def.byte_size = byte_off;
    def.flat_leaf_count = leaf_off;
    structs_.push_back(std::move(def));
    return id;
}

const StructDef* TypeRegistry::find_struct(uint32_t id) const noexcept {
    return id < structs_.size() ? &structs_[id] : nullptr;
}

const StructDef* TypeRegistry::find_struct(std::string_view name) const noexcept {
    for (const auto& s : structs_) {
        if (s.name == name) return &s;
    }
    return nullptr;
}

uint32_t TypeRegistry::register_newtype(NewtypeDef def) {
    for (const auto& existing : newtypes_) {
        if (existing.name == def.name) return existing.id;
    }
    uint32_t id = static_cast<uint32_t>(newtypes_.size());
    def.id = id;
    newtypes_.push_back(std::move(def));
    return id;
}

const NewtypeDef* TypeRegistry::find_newtype(uint32_t id) const noexcept {
    return id < newtypes_.size() ? &newtypes_[id] : nullptr;
}

const NewtypeDef* TypeRegistry::find_newtype(std::string_view name) const noexcept {
    for (const auto& n : newtypes_) {
        if (n.name == name) return &n;
    }
    return nullptr;
}

Type TypeRegistry::unwrap_newtype(const Type& t) const {
    if (!t.is_newtype()) return t;
    if (const NewtypeDef* def = find_newtype(t.newtype_id)) return def->underlying;
    return t.unwrapped();
}

uint32_t TypeRegistry::register_enum(EnumDef def) {
    for (const auto& existing : enums_) {
        if (existing.name == def.name) return existing.id;
    }
    uint32_t id = static_cast<uint32_t>(enums_.size());
    def.id = id;
    enums_.push_back(std::move(def));
    return id;
}

const EnumDef* TypeRegistry::find_enum(uint32_t id) const noexcept {
    return id < enums_.size() ? &enums_[id] : nullptr;
}

const EnumDef* TypeRegistry::find_enum(std::string_view name) const noexcept {
    for (const auto& e : enums_) {
        if (e.name == name) return &e;
    }
    return nullptr;
}

std::vector<ScalarKind> TypeRegistry::flatten_scalars(const Type& t) const {
    std::vector<ScalarKind> out;
    if (t.is_scalar()) {
        if (t.scalar == ScalarKind::DF32) {
            out.push_back(ScalarKind::DF32);
            out.push_back(ScalarKind::DF32);
        } else {
            out.push_back(t.scalar);
        }
    } else if (t.is_vector()) {
        out.assign(t.scalar == ScalarKind::DF32 ? t.dimension * 2 : t.dimension, t.scalar);
    } else if (t.is_array()) {
        auto elem = flatten_scalars(t.element_type());
        out.reserve(elem.size() * t.dimension);
        for (uint32_t i = 0; i < t.dimension; ++i) {
            out.insert(out.end(), elem.begin(), elem.end());
        }
    } else if (t.is_struct()) {
        if (const StructDef* sd = find_struct(t.struct_id)) {
            for (const auto& f : sd->fields) {
                auto sub = flatten_scalars(f.type);
                out.insert(out.end(), sub.begin(), sub.end());
            }
        }
    }
    return out;
}

uint32_t TypeRegistry::flat_leaf_count(const Type& t) const {
    if (t.is_void()) return 0;
    if (t.is_scalar()) return t.scalar == ScalarKind::DF32 ? 2 : 1;
    if (t.is_vector()) return t.dimension * (t.scalar == ScalarKind::DF32 ? 2 : 1);
    if (t.is_array()) {
        const uint64_t prod = static_cast<uint64_t>(flat_leaf_count(t.element_type())) * t.dimension;
        return prod > std::numeric_limits<uint32_t>::max() ? std::numeric_limits<uint32_t>::max()
                                                           : static_cast<uint32_t>(prod);
    }
    if (t.is_struct()) {
        if (const StructDef* sd = find_struct(t.struct_id)) {
            return sd->flat_leaf_count;
        }
        return 0;
    }
    return 1;
}

uint32_t TypeRegistry::byte_size(const Type& t) const {
    if (t.is_struct()) {
        if (const StructDef* sd = find_struct(t.struct_id)) {
            return sd->byte_size;
        }
        return 0;
    }
    if (t.is_array()) {
        const uint64_t prod = static_cast<uint64_t>(byte_size(t.element_type())) * t.dimension;
        return prod > std::numeric_limits<uint32_t>::max() ? std::numeric_limits<uint32_t>::max()
                                                           : static_cast<uint32_t>(prod);
    }
    return t.size_in_bytes();
}

namespace {

uint32_t round_up(uint32_t v, uint32_t a) { return a ? (v + a - 1) / a * a : v; }

} // namespace

const TypeRegistry::CachedStructLayout& TypeRegistry::cached_struct_layout(uint32_t id, bool std140) const {
    auto& cache = std140 ? layout_cache_std140_ : layout_cache_std430_;
    if (cache.size() <= id) cache.resize(static_cast<size_t>(id) + 1);
    if (!cache[id].valid) {
        CachedStructLayout entry;
        entry.valid = true;
        const StructDef* sdef = find_struct(id);
        uint32_t offset = 0, align = 4;
        if (sdef) {
            entry.field_offsets.reserve(sdef->fields.size());
            for (const auto& f : sdef->fields) {
                BlockLayout l = block_layout(f.type, std140);
                offset = round_up(offset, l.align);
                entry.field_offsets.push_back(offset);
                offset += l.size;
                align = std::max(align, l.align);
            }
        }
        if (std140) align = std::max(align, 16u);
        entry.layout = {round_up(offset, align), align};
        cache[id] = std::move(entry);
    }
    return cache[id];
}

TypeRegistry::BlockLayout TypeRegistry::block_layout(const Type& t, bool std140) const {
    if (t.is_scalar()) {
        return t.scalar == ScalarKind::DF32 || t.is_64bit() ? BlockLayout{8, 8} : BlockLayout{4, 4};
    }
    if (t.is_vector()) {
        if (t.scalar == ScalarKind::DF32) {
            if (t.dimension == 2) return {16, 16};
            return {t.dimension * 8, 16};
        }
        if (t.dimension == 2) return {8, 8};
        return {t.dimension * 4, 16};
    }
    if (t.is_array()) {
        uint32_t stride = block_stride(t.element_type(), std140);
        BlockLayout e = block_layout(t.element_type(), std140);
        return {stride * t.dimension, std140 ? std::max(e.align, 16u) : e.align};
    }
    if (t.is_struct()) {
        return cached_struct_layout(t.struct_id, std140).layout;
    }
    return {4, 4};
}

uint32_t TypeRegistry::block_stride(const Type& elem, bool std140) const {
    BlockLayout l = block_layout(elem, std140);
    return round_up(l.size, std140 ? std::max(l.align, 16u) : l.align);
}

uint32_t TypeRegistry::block_field_offset(const StructDef& sdef, std::string_view field, bool std140) const {
    const auto& cached = cached_struct_layout(sdef.id, std140);
    if (cached.field_offsets.size() == sdef.fields.size()) {
        for (size_t i = 0; i < sdef.fields.size(); ++i) {
            if (sdef.fields[i].name == field) return cached.field_offsets[i];
        }
        return UINT32_MAX;
    }
    uint32_t offset = 0;
    for (const auto& f : sdef.fields) {
        BlockLayout l = block_layout(f.type, std140);
        offset = round_up(offset, l.align);
        if (f.name == field) return offset;
        offset += l.size;
    }
    return UINT32_MAX;
}

} // namespace brokernel
