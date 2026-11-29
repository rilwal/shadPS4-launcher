// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <bitset>

#include "common/types.h"
#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/frontend/fetch_shader.h"
#include "shader_recompiler/info.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/runtime_buffer_format.h"
#include "video_core/amdgpu/pixel_format.h"

namespace Shader {

struct VsAttribSpecialization {
    u32 divisor{};
    AmdGpu::NumberClass num_class{};
    AmdGpu::DataFormat data_format{};
    AmdGpu::CompMapping dst_sel{};
    /// The format is read at run time (see UsesRuntimeVertexFormat), and so are the class,
    /// the data format and the select.
    bool runtime_format{};

    bool operator==(const VsAttribSpecialization&) const = default;
};

struct BufferSpecialization {
    u32 stride : 14;
    u32 is_formatted : 1;
    u32 swizzle_enable : 1;
    u32 data_format : 6;
    u32 num_format : 4;
    u32 index_stride : 2;
    u32 element_size : 2;
    /// Formatted loads read the format at run time, so it isn't part of the specialisation.
    u32 runtime_format : 1;
    AmdGpu::CompMapping dst_sel{};
    AmdGpu::NumberConversion num_conversion{};

    bool operator==(const BufferSpecialization& other) const {
        return stride == other.stride && is_formatted == other.is_formatted &&
               swizzle_enable == other.swizzle_enable && runtime_format == other.runtime_format &&
               (!is_formatted || runtime_format ||
                (data_format == other.data_format && num_format == other.num_format &&
                 dst_sel == other.dst_sel && num_conversion == other.num_conversion)) &&
               (!swizzle_enable ||
                (index_stride == other.index_stride && element_size == other.element_size));
    }
};

struct ImageSpecialization {
    AmdGpu::ImageType type = AmdGpu::ImageType::Color2D;
    bool is_integer = false;
    bool is_storage = false;
    bool is_srgb = false;
    AmdGpu::DataFormat data_format{};
    AmdGpu::CompMapping dst_sel{};
    AmdGpu::NumberConversion num_conversion{};
    // FIXME any pipeline cache changes needed?
    u32 num_bindings = 0;

    bool operator==(const ImageSpecialization&) const = default;
};

struct FMaskSpecialization {
    u32 width;
    u32 height;

    bool operator==(const FMaskSpecialization&) const = default;
};

struct SamplerSpecialization {
    u8 force_unnormalized : 1;
    u8 force_degamma : 1;

    bool operator==(const SamplerSpecialization&) const = default;
};

/**
 * Alongside runtime information, this structure also checks bound resources
 * for compatibility. Can be used as a key for storing shader permutations.
 * Is separate from runtime information, because resource layout can only be deduced
 * after the first compilation of a module.
 */
struct StageSpecialization {
    static constexpr size_t MaxStageResources = 128;

    const Info* info{};
    RuntimeInfo runtime_info{};
    std::bitset<MaxStageResources> bitset{};
    Gcn::FetchShaderData fetch_shader_data{};
    SmallVector<VsAttribSpecialization, 32> vs_attribs;
    SmallVector<BufferSpecialization, 16> buffers;
    SmallVector<ImageSpecialization, 16> images;
    SmallVector<FMaskSpecialization, 8> fmasks;
    SmallVector<SamplerSpecialization, 16> samplers;
    Backend::Bindings start{};

    StageSpecialization() = default;
    StageSpecialization(const Info& info_, const RuntimeInfo& runtime_info_,
                        const Profile& profile_, Backend::Bindings start_) {
        Build(info_, runtime_info_, profile_, start_);
    }

    /// Fills it for a draw, as constructing would. Each draw's lookup refills one kept per stage
    /// instead of building a new one: constructing the ~1.5 KB object was half the cost.
    void Build(const Info& info_, const RuntimeInfo& runtime_info_, const Profile& profile_,
               Backend::Bindings start_) {
        info = &info_;
        runtime_info = runtime_info_;
        start = start_;
        bitset.reset();
        fetch_shader_data.size = 0;
        fetch_shader_data.attributes.clear();
        fetch_shader_data.vertex_offset_sgpr = Gcn::FetchShaderData{}.vertex_offset_sgpr;
        fetch_shader_data.instance_offset_sgpr = Gcn::FetchShaderData{}.instance_offset_sgpr;
        vs_attribs.clear();
        buffers.clear();
        images.clear();
        fmasks.clear();
        samplers.clear();
        if (info_.sw_stage == SwStage::Vertex && Gcn::ParseFetchShader(info_, fetch_shader_data)) {
            // Specialize shader on VS input number types to follow spec.
            // The divisor isn't in the code (the vertex input applies it), so with fewer
            // variants it's left out.
            const bool keep_divisor = !profile_.fewer_shader_variants;
            const bool runtime_vertex = profile_.runtime_vertex_formats;
            ForEachSharp(vs_attribs, fetch_shader_data.attributes,
                         [this, keep_divisor, runtime_vertex](auto& spec, const auto& desc,
                                                              AmdGpu::Buffer sharp) {
                             using InstanceIdType = Shader::Gcn::VertexAttribute::InstanceIdType;
                             if (const auto step_rate = desc.GetStepRate();
                                 keep_divisor && step_rate != InstanceIdType::None) {
                                 spec.divisor = step_rate == InstanceIdType::OverStepRate0
                                                    ? runtime_info.sw.vs.step_rate_0
                                                    : (step_rate == InstanceIdType::OverStepRate1
                                                           ? runtime_info.sw.vs.step_rate_1
                                                           : 1);
                             }
                             spec.runtime_format = UsesRuntimeVertexFormat(runtime_vertex, sharp);
                             if (!spec.runtime_format) {
                                 spec.num_class = AmdGpu::GetNumberClass(sharp.GetNumberFmt());
                                 spec.data_format = AmdGpu::DataFormat(sharp.data_format);
                                 spec.dst_sel = sharp.DstSelect();
                             }
                         });
        }
        u32 binding{};
        // With runtime strides (heap + fewer variants), shaders read buffer strides at run time.
        const bool runtime_stride = profile_.runtime_buffer_strides;
        const bool runtime_formats = profile_.runtime_buffer_formats;
        ForEachSharp(
            binding, buffers, info->buffers,
            [runtime_stride, runtime_formats](auto& spec, const auto& desc, AmdGpu::Buffer sharp) {
                spec.stride = runtime_stride ? 0 : sharp.GetStride();
                spec.is_formatted = desc.is_formatted;
                spec.swizzle_enable = sharp.swizzle_enable;
                spec.runtime_format = UsesRuntimeBufferFormat(runtime_formats, desc, sharp);
                if (spec.is_formatted && !spec.runtime_format) {
                    spec.data_format = sharp.data_format;
                    spec.num_format = static_cast<u32>(sharp.GetNumberFmt());
                    spec.dst_sel = sharp.DstSelect();
                    spec.num_conversion = sharp.GetNumberConversion();
                }
                if (spec.swizzle_enable) {
                    spec.index_stride = sharp.index_stride;
                    spec.element_size = sharp.element_size;
                }
            });
        const bool runtime_swizzles = profile_.runtime_storage_swizzles;
        ForEachSharp(binding, images, info->images,
                     [&](auto& spec, const auto& desc, AmdGpu::Image sharp) {
                         spec.type = sharp.GetViewType(desc.is_array);
                         spec.is_integer = AmdGpu::IsInteger(sharp.GetNumberFmt());
                         spec.is_storage = desc.is_written;
                         if (spec.is_storage) {
                             // With runtime swizzles the shader reads them from the table.
                             if (!runtime_swizzles) {
                                 spec.data_format = AmdGpu::DataFormat(sharp.data_format);
                                 spec.dst_sel = sharp.DstSelect();
                             }
                         } else {
                             spec.is_srgb = sharp.GetNumberFmt() == AmdGpu::NumberFormat::Srgb;
                         }
                         spec.num_conversion = sharp.GetNumberConversion();
                         spec.num_bindings = desc.NumBindings(*info);
                     });
        ForEachSharp(binding, fmasks, info->fmasks,
                     [](auto& spec, const auto& desc, AmdGpu::Image sharp) {
                         spec.width = sharp.width;
                         spec.height = sharp.height;
                     });
        ForEachSharp(samplers, info->samplers,
                     [](auto& spec, const auto& desc, AmdGpu::Sampler sharp) {
                         spec.force_unnormalized = sharp.force_unnormalized;
                         spec.force_degamma = sharp.force_degamma;
                     });

        // sRGB only changes the code where a sampler forces degamma; otherwise the view format
        // does the conversion.
        if (profile_.fewer_shader_variants &&
            std::ranges::none_of(samplers, [](const auto& s) { return s.force_degamma; })) {
            for (auto& image : images) {
                image.is_srgb = false;
            }
        }

        // Initialize runtime_info fields that rely on analysis in tessellation passes
        if (info->sw_stage == SwStage::TessellationControl ||
            info->sw_stage == SwStage::TessellationEval) {
            TessellationDataConstantBuffer tess_constants{};
            info->ReadTessConstantBuffer(tess_constants);
            runtime_info.InitFromTessConstants(tess_constants);
        }
    }

    void ForEachSharp(auto& spec_list, auto& desc_list, auto&& func) {
        spec_list.resize(desc_list.size());
        auto* spec = spec_list.data();
        for (const auto& desc : desc_list) {
            const auto sharp = desc.GetSharp(*info);
            if (sharp) {
                func(*spec, desc, sharp);
            }
            ++spec;
        }
    }

    void ForEachSharp(u32& binding, auto& spec_list, auto& desc_list, auto&& func) {
        spec_list.resize(desc_list.size());
        auto* spec = spec_list.data();
        for (const auto& desc : desc_list) {
            const auto sharp = desc.GetSharp(*info);
            if (sharp) {
                bitset[binding] = true;
                func(*spec, desc, sharp);
            }
            ++binding;
            ++spec;
        }
    }

    [[nodiscard]] bool Valid() const {
        return info != nullptr;
    }

    bool operator==(const StageSpecialization& other) const {
        if (!Valid()) {
            return false;
        }

        if (vs_attribs != other.vs_attribs) {
            return false;
        }

        if (runtime_info != other.runtime_info) {
            return false;
        }

        if (fetch_shader_data != other.fetch_shader_data) {
            return false;
        }

        if (fmasks != other.fmasks) {
            return false;
        }

        // For VS which only generates geometry and doesn't have any inputs, its start
        // bindings still may change as they depend on previously processed FS. The check below
        // handles this case and prevents generation of redundant permutations. This is also safe
        // for other types of shaders with no bindings.
        if (buffers.empty() && images.empty() && samplers.empty()) {
            return true;
        }

        if (start != other.start) {
            return false;
        }

        u32 binding{};
        for (u32 i = 0; i < buffers.size(); i++) {
            if (other.bitset[binding++] && buffers[i] != other.buffers[i]) {
                return false;
            }
        }
        for (u32 i = 0; i < images.size(); i++) {
            if (other.bitset[binding++] && images[i] != other.images[i]) {
                return false;
            }
        }

        for (u32 i = 0; i < samplers.size(); i++) {
            if (samplers[i] != other.samplers[i]) {
                return false;
            }
        }
        return true;
    }

    void Serialize(Serialization::Archive& ar) const;
    bool Deserialize(Serialization::Archive& ar);
};

} // namespace Shader
