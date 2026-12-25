//! Vulkan device, buffers and compute pipelines.
use anyhow::{Context, Result, ensure};
use ash::{khr, vk};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

/// Storage buffers a shader can bind.
pub const BINDINGS: usize = 8;
const PUSH_BYTES: u32 = 64;
const AMD: u32 = 0x1002;

/// What the engine needs to know to choose kernels.
#[derive(Clone, Debug)]
pub struct Caps {
    pub name: String,
    /// Tile depth of the signed INT8 cooperative matrix: 32 on NVIDIA, 16 on AMD, `None` without hardware.
    pub int8_depth: Option<u32>,
    /// Whether there are 16x16x16 FP16 cooperative matrices with FP32 results.
    pub fp16_matrix: bool,
    pub int8_dot: bool,
    pub integrated: bool,
    /// Largest workgroup, in invocations.
    pub max_group: u32,
    /// Memory shared within a workgroup, in bytes.
    pub max_shared: u32,
}

pub struct Gpu {
    pub caps: Caps,
    pub(crate) dev: ash::Device,
    /// Locked only while submitting, so one model can load while another runs.
    pub(crate) queue: Mutex<vk::Queue>,
    pub(crate) family: u32,
    pub(crate) set_layout: vk::DescriptorSetLayout,
    pub(crate) layout: vk::PipelineLayout,
    memory: vk::PhysicalDeviceMemoryProperties,
    pub(crate) max_binding: u64,
    /// Nanoseconds per timestamp tick.
    pub(crate) tick: f64,
    /// VRAM allocated by Iris.
    pub(crate) used: AtomicU64,
    pd: vk::PhysicalDevice,
    /// Whether the driver reports how much VRAM is free.
    budget: bool,
    headroom: AtomicU64,
}

fn caps(entry: &ash::Entry, inst: &ash::Instance, pd: vk::PhysicalDevice) -> Result<Caps> {
    unsafe {
        let mut dot = vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut dot);
        inst.get_physical_device_properties2(pd, &mut p2);
        let p = p2.properties;
        let ext = inst.enumerate_device_extension_properties(pd)?;
        let listed = ext.iter().any(|e| e.extension_name_as_c_str() == Ok(khr::cooperative_matrix::NAME));
        // AMD's Windows driver reportedly lists the extension on cards without matrix hardware.
        // This dot-product flag separates RDNA3 and newer from those.
        let real = p.vendor_id != AMD || dot.integer_dot_product4x8_bit_packed_mixed_signedness_accelerated == vk::TRUE;
        let (mut int8_depth, mut fp16_matrix) = (None, false);
        if listed && real {
            let api = khr::cooperative_matrix::Instance::new(entry, inst);
            let shapes = api.get_physical_device_cooperative_matrix_properties(pd)?;
            type C = vk::ComponentTypeKHR;
            let has = |a: C, r: C, k: u32| {
                shapes.iter().any(|c| {
                    (c.m_size, c.n_size, c.k_size) == (16, 16, k)
                        && (c.a_type, c.b_type, c.c_type, c.result_type) == (a, a, r, r)
                        && c.scope == vk::ScopeKHR::SUBGROUP
                })
            };
            int8_depth = [32, 16].into_iter().find(|&k| has(C::SINT8, C::SINT32, k));
            fp16_matrix = has(C::FLOAT16, C::FLOAT32, 16);
        }
        Ok(Caps {
            name: p.device_name_as_c_str()?.to_string_lossy().into_owned(),
            int8_depth,
            fp16_matrix,
            int8_dot: dot.integer_dot_product4x8_bit_packed_signed_accelerated == vk::TRUE,
            integrated: p.device_type != vk::PhysicalDeviceType::DISCRETE_GPU,
            max_group: p.limits.max_compute_work_group_invocations.min(p.limits.max_compute_work_group_size[0]),
            max_shared: p.limits.max_compute_shared_memory_size,
        })
    }
}

impl Gpu {
    fn instance() -> Result<&'static (ash::Entry, ash::Instance)> {
        // One for the whole process, never destroyed. Destroying the last instance makes the Vulkan
        // loader unload the drivers, and after a few dozen reloads NVIDIA's stops listing its GPUs.
        static INSTANCE: Mutex<Option<&'static (ash::Entry, ash::Instance)>> = Mutex::new(None);
        let mut shared = INSTANCE.lock().unwrap();
        if let Some(i) = *shared {
            return Ok(i);
        }
        unsafe {
            let entry = ash::Entry::load().context("no Vulkan driver found")?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            let inst = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)?;
            Ok(shared.insert(Box::leak(Box::new((entry, inst)))))
        }
    }

    /// Lists GPUs that support Vulkan 1.3; positions match the `index` of [`Gpu::open`].
    pub fn list() -> Result<Vec<Caps>> {
        unsafe {
            let (entry, inst) = Self::instance()?;
            let out = Self::usable(inst)?.into_iter().map(|pd| caps(entry, inst, pd)).collect();
            out
        }
    }

    unsafe fn usable(inst: &ash::Instance) -> Result<Vec<vk::PhysicalDevice>> {
        unsafe {
            let mut v = inst.enumerate_physical_devices()?;
            v.retain(|&pd| {
                let p = inst.get_physical_device_properties(pd);
                p.api_version >= vk::API_VERSION_1_3 && p.device_type != vk::PhysicalDeviceType::CPU
            });
            Ok(v)
        }
    }

    /// Opens a GPU, or the first discrete one if `index` is `None`.
    pub fn open(index: Option<usize>) -> Result<Arc<Gpu>> {
        unsafe {
            let (entry, inst) = Self::instance()?;
            let all = Self::usable(inst)?;
            ensure!(
                !all.is_empty(),
                "no GPU with Vulkan 1.3 found; in a container, see \"Run in a container\" in the README"
            );
            let infos = all.iter().map(|&pd| caps(entry, inst, pd)).collect::<Result<Vec<_>>>()?;
            let i = index.unwrap_or_else(|| infos.iter().position(|c| !c.integrated).unwrap_or(0));
            let pd = *all.get(i).with_context(|| format!("there is no GPU {i}"))?;
            let caps = infos[i].clone();

            let families = inst.get_physical_device_queue_family_properties(pd);
            let family = families
                .iter()
                .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .context("GPU has no compute queue")? as u32;
            let mut f11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
                .shader_float16(true)
                .shader_int8(true)
                .vulkan_memory_model(true)
                .timeline_semaphore(true);
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
                .subgroup_size_control(true)
                .compute_full_subgroups(true)
                .shader_integer_dot_product(true)
                .maintenance4(true);
            let mut fc = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
            let f10 = vk::PhysicalDeviceFeatures::default().shader_int16(true);
            let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&[1.0])];
            let extensions = inst.enumerate_device_extension_properties(pd)?;
            let budget = extensions.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::ext::memory_budget::NAME));
            let matrices = caps.int8_depth.is_some() || caps.fp16_matrix;
            let mut names = vec![];
            if budget {
                names.push(ash::ext::memory_budget::NAME.as_ptr());
            }
            if matrices {
                names.push(khr::cooperative_matrix::NAME.as_ptr());
            }
            let mut ci = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_features(&f10)
                .push_next(&mut f11)
                .push_next(&mut f12)
                .push_next(&mut f13);
            ci = ci.enabled_extension_names(&names);
            if matrices {
                ci = ci.push_next(&mut fc);
            }
            let dev = inst.create_device(pd, &ci, None).with_context(|| format!("opening {}", caps.name))?;
            let binds: Vec<_> = (0..BINDINGS as u32)
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let set_layout =
                dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None)?;
            let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(PUSH_BYTES)];
            let layout = dev.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&[set_layout]).push_constant_ranges(&push),
                None,
            )?;
            Ok(Arc::new(Gpu {
                caps,
                queue: Mutex::new(dev.get_device_queue(family, 0)),
                family,
                set_layout,
                layout,
                memory: inst.get_physical_device_memory_properties(pd),
                used: AtomicU64::new(0),
                pd,
                budget,
                headroom: AtomicU64::new(500 << 20),
                tick: inst.get_physical_device_properties(pd).limits.timestamp_period as f64,
                max_binding: inst.get_physical_device_properties(pd).limits.max_storage_buffer_range as u64,
                dev,
            }))
        }
    }

    /// VRAM allocated by Iris, in bytes.
    pub fn used_vram(&self) -> u64 {
        self.used.load(Ordering::Relaxed)
    }

    /// VRAM Iris may still take: what is free, less what it leaves to the driver, the desktop and other programs.
    pub fn available_vram(&self) -> u64 {
        self.free_vram().saturating_sub(self.headroom.load(Ordering::Relaxed))
    }

    /// Changes how much VRAM is always left free, in bytes. 500 MB by default.
    pub fn set_headroom(&self, bytes: u64) {
        self.headroom.store(bytes, Ordering::Relaxed);
    }

    /// VRAM that can still be allocated, in bytes. An estimate: other programs use the GPU too.
    pub fn free_vram(&self) -> u64 {
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p = vk::PhysicalDeviceMemoryProperties2::default();
        if self.budget {
            p = p.push_next(&mut budget);
        }
        let (_, inst) = Self::instance().expect("already created");
        unsafe { inst.get_physical_device_memory_properties2(self.pd, &mut p) };
        let m = p.memory_properties;
        let kind =
            m.memory_types_as_slice().iter().find(|t| t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL));
        let heap = kind.map_or(0, |t| t.heap_index as usize);
        if self.budget {
            budget.heap_budget[heap].saturating_sub(budget.heap_usage[heap])
        } else {
            m.memory_heaps[heap].size.saturating_sub(self.used.load(Ordering::Relaxed))
        }
    }

    /// `spec` fills specialization constants 0, 1, 2...
    pub(crate) fn pipeline(&self, spv: &[u8], spec: &[u32], subgroup32: bool) -> Result<vk::Pipeline> {
        unsafe {
            let code = ash::util::read_spv(&mut std::io::Cursor::new(spv))?;
            let module = self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
            let entries: Vec<_> = (0..spec.len() as u32)
                .map(|i| vk::SpecializationMapEntry { constant_id: i, offset: i * 4, size: 4 })
                .collect();
            let info = vk::SpecializationInfo::default().map_entries(&entries).data(bytemuck::cast_slice(spec));
            // Matrix shaders need 32-wide subgroups; AMD defaults to 64.
            let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .specialization_info(&info);
            if subgroup32 {
                stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS).push_next(&mut size);
            }
            let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.layout);
            let made = self.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None);
            self.dev.destroy_shader_module(module, None);
            Ok(made.map_err(|(_, e)| e)?[0])
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            self.dev.destroy_pipeline_layout(self.layout, None);
            self.dev.destroy_descriptor_set_layout(self.set_layout, None);
            self.dev.destroy_device(None);
        }
    }
}

/// Where a buffer lives.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Place {
    Vram,
    /// System memory for exchanging data with the CPU.
    Host,
    /// System memory for weights that don't fit in VRAM. The GPU reads it over the bus.
    Spill,
}

/// A buffer with its own memory, freed on drop.
pub(crate) struct Buffer {
    gpu: Arc<Gpu>,
    pub raw: vk::Buffer,
    memory: vk::DeviceMemory,
    pub size: u64,
    /// Bytes counted in `Gpu::used`.
    vram: u64,
    map: *mut u8,
}

// The mapping is only reached through `&mut self` or after the GPU has finished writing.
unsafe impl Send for Buffer {}

impl Buffer {
    pub fn new(gpu: &Arc<Gpu>, size: u64, host: bool) -> Result<Buffer> {
        Self::place(gpu, size, if host { Place::Host } else { Place::Vram })
    }

    /// Buffers in system memory stay mapped.
    pub fn place(gpu: &Arc<Gpu>, size: u64, place: Place) -> Result<Buffer> {
        use vk::{BufferUsageFlags as U, MemoryPropertyFlags as F};
        let size = size.max(64).next_multiple_of(64);
        // Checked for every buffer: a GPU without any free memory can take the whole machine down with it.
        if place == Place::Vram {
            let left = gpu.available_vram();
            ensure!(
                size <= left,
                "not enough GPU memory: {} MiB needed, {} MiB available",
                size.div_ceil(1 << 20),
                left >> 20
            );
        }
        ensure!(size <= gpu.max_binding, "a {} MiB buffer is larger than this GPU allows", size >> 20);
        unsafe {
            let usage = U::STORAGE_BUFFER | U::INDIRECT_BUFFER | U::TRANSFER_SRC | U::TRANSFER_DST;
            let raw = gpu.dev.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None)?;
            // From here on, dropping `buf` cleans up whatever has been created.
            let mut buf = Buffer {
                gpu: gpu.clone(),
                raw,
                memory: vk::DeviceMemory::null(),
                size,
                vram: 0,
                map: std::ptr::null_mut(),
            };
            let need = gpu.dev.get_buffer_memory_requirements(raw);
            let find = |want: F, avoid: F| {
                gpu.memory.memory_types_as_slice().iter().enumerate().position(|(i, t)| {
                    need.memory_type_bits >> i & 1 == 1
                        && t.property_flags.contains(want)
                        && !t.property_flags.intersects(avoid)
                })
            };
            let host = F::HOST_VISIBLE | F::HOST_COHERENT;
            let kind = match place {
                Place::Vram => find(F::DEVICE_LOCAL, F::empty()),
                // Cached memory makes reading results back much faster.
                Place::Host => find(host | F::HOST_CACHED, F::empty()).or(find(host, F::empty())),
                // The CPU never reads this, and some VRAM is also visible to it, which would defeat the point.
                Place::Spill => find(host, F::DEVICE_LOCAL | F::HOST_CACHED).or(find(host, F::empty())),
            };
            let kind = kind.context("no suitable GPU memory")? as u32;
            let info = vk::MemoryAllocateInfo::default().allocation_size(need.size).memory_type_index(kind);
            if place == Place::Vram {
                gpu.used.fetch_add(need.size, Ordering::Relaxed);
                buf.vram = need.size;
            }
            buf.memory = gpu
                .dev
                .allocate_memory(&info, None)
                .with_context(|| format!("out of memory allocating {} MiB", size >> 20))?;
            gpu.dev.bind_buffer_memory(raw, buf.memory, 0)?;
            if place != Place::Vram {
                buf.map = gpu.dev.map_memory(buf.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *mut u8;
            }
            Ok(buf)
        }
    }

    pub fn bytes(&self) -> &[u8] {
        assert!(!self.map.is_null());
        unsafe { std::slice::from_raw_parts(self.map, self.size as usize) }
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        assert!(!self.map.is_null());
        unsafe { std::slice::from_raw_parts_mut(self.map, self.size as usize) }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            self.gpu.dev.destroy_buffer(self.raw, None);
            self.gpu.dev.free_memory(self.memory, None);
            self.gpu.used.fetch_sub(self.vram, Ordering::Relaxed);
        }
    }
}
