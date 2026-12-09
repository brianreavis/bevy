use crate::renderer::WgpuWrapper;
use alloc::{borrow::Cow, sync::Arc};
use bevy_asset::Handle;
use bevy_mesh::VertexBufferLayout;
use bevy_shader::{Shader, ShaderDefVal};
use bevy_utils::define_atomic_id;
use core::iter;
use core::ops::Deref;
use thiserror::Error;
use wgpu::{
    BindGroupLayoutEntry, ColorTargetState, DepthStencilState, MultisampleState, PrimitiveState,
};

define_atomic_id!(RenderPipelineId);

/// A [`RenderPipeline`] represents a graphics pipeline and its stages (shaders), bindings and vertex buffers.
///
/// May be converted from and dereferences to a wgpu [`RenderPipeline`](wgpu::RenderPipeline).
/// Can be created via [`RenderDevice::create_render_pipeline`](crate::renderer::RenderDevice::create_render_pipeline).
#[derive(Clone, Debug)]
pub struct RenderPipeline {
    id: RenderPipelineId,
    value: WgpuWrapper<wgpu::RenderPipeline>,
    /// Per bind group index, the layout this pipeline was built with where
    /// it differs from the one its descriptor named (a layout
    /// [trimmed to usage](BindGroupLayoutDescriptor::trimmed_to_usage)).
    trimmed: Option<Arc<[Option<TrimmedBindGroupLayout>]>>,
}

impl RenderPipeline {
    #[inline]
    pub fn id(&self) -> RenderPipelineId {
        self.id
    }

    /// The trimmed layout this pipeline binds at `index`, if its layout
    /// there was trimmed.
    #[inline]
    pub fn trimmed_layout(&self, index: usize) -> Option<&TrimmedBindGroupLayout> {
        self.trimmed.as_deref()?.get(index)?.as_ref()
    }

    /// Every group index's trimmed layout.
    #[inline]
    pub fn trimmed_layouts(&self) -> Option<&Arc<[Option<TrimmedBindGroupLayout>]>> {
        self.trimmed.as_ref()
    }

    pub(crate) fn with_trimmed_layouts(mut self, trimmed: Arc<[Option<TrimmedBindGroupLayout>]>) -> Self {
        self.trimmed = Some(trimmed);
        self
    }
}

impl From<wgpu::RenderPipeline> for RenderPipeline {
    fn from(value: wgpu::RenderPipeline) -> Self {
        RenderPipeline {
            id: RenderPipelineId::new(),
            value: WgpuWrapper::new(value),
            trimmed: None,
        }
    }
}

impl Deref for RenderPipeline {
    type Target = wgpu::RenderPipeline;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.value
    }
}

define_atomic_id!(ComputePipelineId);

/// A [`ComputePipeline`] represents a compute pipeline and its single shader stage.
///
/// May be converted from and dereferences to a wgpu [`ComputePipeline`](wgpu::ComputePipeline).
/// Can be created via [`RenderDevice::create_compute_pipeline`](crate::renderer::RenderDevice::create_compute_pipeline).
#[derive(Clone, Debug)]
pub struct ComputePipeline {
    id: ComputePipelineId,
    value: WgpuWrapper<wgpu::ComputePipeline>,
}

impl ComputePipeline {
    /// Returns the [`ComputePipelineId`].
    #[inline]
    pub fn id(&self) -> ComputePipelineId {
        self.id
    }
}

impl From<wgpu::ComputePipeline> for ComputePipeline {
    fn from(value: wgpu::ComputePipeline) -> Self {
        ComputePipeline {
            id: ComputePipelineId::new(),
            value: WgpuWrapper::new(value),
        }
    }
}

impl Deref for ComputePipeline {
    type Target = wgpu::ComputePipeline;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.value
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct BindGroupLayoutDescriptor {
    /// Debug label of the bind group layout descriptor. This will show up in graphics debuggers for easy identification.
    pub label: Cow<'static, str>,
    pub entries: Vec<BindGroupLayoutEntry>,
    /// See [`Self::trimmed_to_usage`].
    pub trim_to_usage: bool,
}

impl BindGroupLayoutDescriptor {
    pub fn new(label: impl Into<Cow<'static, str>>, entries: &[BindGroupLayoutEntry]) -> Self {
        Self {
            label: label.into(),
            entries: entries.into(),
            trim_to_usage: false,
        }
    }

    /// A layout each pipeline narrows to what its shaders read: textures,
    /// samplers and storage textures no stage reads are left out, and the
    /// rest are visible only to the stages that read them. Buffers stay as
    /// declared, so dynamic offsets are unchanged.
    ///
    /// For a wide layout shared by many pipelines that each read a part of
    /// it. Every binding counts against the device's per-stage limits
    /// whether a shader reads it or not, and on an adapter with low limits
    /// (16 to 23 sampled textures per stage) the whole layout does not fit
    /// where each pipeline's part does. A bind group for it must be created
    /// with [`RenderDevice::create_trimmable_bind_group`], which binds the
    /// variant each pipeline's layout needs.
    ///
    /// Takes effect only where every stage's usage is known (shaders
    /// composed from WGSL, or precompiled ones whose manifest records it);
    /// elsewhere the pipeline binds the layout whole.
    ///
    /// [`RenderDevice::create_trimmable_bind_group`]: crate::renderer::RenderDevice::create_trimmable_bind_group
    pub fn trimmed_to_usage(mut self) -> Self {
        self.trim_to_usage = true;
        self
    }

    /// This layout narrowed to `used` (per entry, the stages that read it),
    /// or `None` if nothing changes.
    pub(crate) fn trim(&self, used: impl Fn(u32) -> wgpu::ShaderStages) -> Option<Self> {
        let mut changed = false;
        let entries: Vec<BindGroupLayoutEntry> = self
            .entries
            .iter()
            .filter_map(|entry| {
                if matches!(entry.ty, wgpu::BindingType::Buffer { .. }) {
                    return Some(*entry);
                }
                let visibility = entry.visibility & used(entry.binding);
                if visibility != entry.visibility {
                    changed = true;
                }
                (!visibility.is_empty()).then_some(BindGroupLayoutEntry { visibility, ..*entry })
            })
            .collect();
        changed.then(|| Self {
            label: format!("{} (trimmed)", self.label).into(),
            entries,
            trim_to_usage: false,
        })
    }
}

/// A layout a pipeline was built with in place of one
/// [trimmed to usage](BindGroupLayoutDescriptor::trimmed_to_usage).
#[derive(Clone, Debug)]
pub struct TrimmedBindGroupLayout {
    pub layout: super::BindGroupLayout,
    /// The bindings it keeps, ascending.
    pub bindings: Arc<[u32]>,
}

/// Describes a render (graphics) pipeline.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct RenderPipelineDescriptor {
    /// Debug label of the pipeline. This will show up in graphics debuggers for easy identification.
    pub label: Option<Cow<'static, str>>,
    /// The layout of bind groups for this pipeline.
    pub layout: Vec<BindGroupLayoutDescriptor>,
    /// The immediate size for this pipeline.
    /// Supply 0 if the pipeline doesn't use push constants/immediates.
    pub immediate_size: u32,
    /// The compiled vertex stage, its entry point, and the input buffers layout.
    pub vertex: VertexState,
    /// The properties of the pipeline at the primitive assembly and rasterization level.
    pub primitive: PrimitiveState,
    /// The effect of draw calls on the depth and stencil aspects of the output target, if any.
    pub depth_stencil: Option<DepthStencilState>,
    /// The multi-sampling properties of the pipeline.
    pub multisample: MultisampleState,
    /// The compiled fragment stage, its entry point, and the color targets.
    pub fragment: Option<FragmentState>,
    /// Whether to zero-initialize workgroup memory by default. If you're not sure, set this to true.
    /// If this is false, reading from workgroup variables before writing to them will result in garbage values.
    pub zero_initialize_workgroup_memory: bool,
}

#[derive(Copy, Clone, Debug, Error)]
#[error("RenderPipelineDescriptor has no FragmentState configured")]
pub struct NoFragmentStateError;

impl RenderPipelineDescriptor {
    pub fn fragment_mut(&mut self) -> Result<&mut FragmentState, NoFragmentStateError> {
        self.fragment.as_mut().ok_or(NoFragmentStateError)
    }

    pub fn set_layout(&mut self, index: usize, layout: BindGroupLayoutDescriptor) {
        filling_set_at(&mut self.layout, index, bevy_utils::default(), layout);
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Default)]
pub struct VertexState {
    /// The compiled shader module for this stage.
    pub shader: Handle<Shader>,
    pub shader_defs: Vec<ShaderDefVal>,
    /// The name of the entry point in the compiled shader, or `None` if the default entry point
    /// is used.
    pub entry_point: Option<Cow<'static, str>>,
    /// The format of any vertex buffers used with this pipeline.
    pub buffers: Vec<VertexBufferLayout>,
}

/// Describes the fragment process in a render pipeline.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct FragmentState {
    /// The compiled shader module for this stage.
    pub shader: Handle<Shader>,
    pub shader_defs: Vec<ShaderDefVal>,
    /// The name of the entry point in the compiled shader, or `None` if the default entry point
    /// is used.
    pub entry_point: Option<Cow<'static, str>>,
    /// The color state of the render targets.
    pub targets: Vec<Option<ColorTargetState>>,
}

impl FragmentState {
    pub fn set_target(&mut self, index: usize, target: ColorTargetState) {
        filling_set_at(&mut self.targets, index, None, Some(target));
    }
}

/// Describes a compute pipeline.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct ComputePipelineDescriptor {
    pub label: Option<Cow<'static, str>>,
    pub layout: Vec<BindGroupLayoutDescriptor>,
    pub immediate_size: u32,
    /// The compiled shader module for this stage.
    pub shader: Handle<Shader>,
    pub shader_defs: Vec<ShaderDefVal>,
    /// The name of the entry point in the compiled shader, or `None` if the default entry point
    /// is used.
    pub entry_point: Option<Cow<'static, str>>,
    /// Whether to zero-initialize workgroup memory by default. If you're not sure, set this to true.
    /// If this is false, reading from workgroup variables before writing to them will result in garbage values.
    pub zero_initialize_workgroup_memory: bool,
}

// utility function to set a value at the specified index, extending with
// a filler value if the index is out of bounds.
fn filling_set_at<T: Clone>(vec: &mut Vec<T>, index: usize, filler: T, value: T) {
    let num_to_fill = (index + 1).saturating_sub(vec.len());
    vec.extend(iter::repeat_n(filler, num_to_fill));
    vec[index] = value;
}
