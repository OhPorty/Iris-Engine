//! Speed and correctness test for quantized matrix kernels on raw Vulkan.
//! Usage: vulkan-kernels [device-index]. Uses generated data only; no model needed.
use ash::{khr, vk};
use half::f16;

const K: usize = 2048;

struct Gpu {
    inst: ash::Instance,
    pd: vk::PhysicalDevice,
    dev: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    period_ns: f64,
    coop: bool,
    /// Tile depth of the signed INT8 cooperative matrix, if the GPU has one: 32 on NVIDIA, 16 on AMD.
    int8_depth: Option<u32>,
    _entry: ash::Entry,
}
struct Buf {
    b: vk::Buffer,
    m: vk::DeviceMemory,
    size: u64,
}

impl Gpu {
    unsafe fn new(index: usize) -> Gpu {
        unsafe {
            let entry = ash::Entry::load().expect("no Vulkan loader");
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            let inst = entry
                .create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)
                .unwrap();
            let pd = inst.enumerate_physical_devices().unwrap()[index];
            let props = inst.get_physical_device_properties(pd);
            println!("{}", props.device_name_as_c_str().unwrap().to_string_lossy());
            // The coop shader is written for 16x16x16 f16*f16+f32 at subgroup size 32.
            let ext = inst.enumerate_device_extension_properties(pd).unwrap();
            let has = ext.iter().any(|e| e.extension_name_as_c_str() == Ok(khr::cooperative_matrix::NAME));
            // AMD's Windows driver reportedly lists the extension on cards without matrix hardware
            // (RDNA2 and older). RADV reports this dot-product flag only on RDNA3+, so require it on AMD.
            let mut dot = vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
            inst.get_physical_device_properties2(pd, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut dot));
            const AMD: u32 = 0x1002;
            let real = props.vendor_id != AMD
                || dot.integer_dot_product4x8_bit_packed_mixed_signedness_accelerated == vk::TRUE;
            println!(
                "matrix hardware: {}, accelerated INT8 dot: {}",
                has && real,
                dot.integer_dot_product4x8_bit_packed_signed_accelerated == vk::TRUE
            );
            let cm = khr::cooperative_matrix::Instance::new(&entry, &inst);
            let shapes = if has && real {
                cm.get_physical_device_cooperative_matrix_properties(pd)
                    .unwrap()
            } else {
                vec![]
            };
            type C = vk::ComponentTypeKHR;
            let find = |a: C, r: C, depths: &[u32]| {
                depths.iter().copied().find(|&k| {
                    shapes.iter().any(|c| {
                        (c.m_size, c.n_size, c.k_size) == (16, 16, k)
                            && (c.a_type, c.b_type, c.c_type, c.result_type) == (a, a, r, r)
                            && c.scope == vk::ScopeKHR::SUBGROUP
                    })
                })
            };
            let coop = find(C::FLOAT16, C::FLOAT32, &[16]).is_some();
            let int8_depth = find(C::SINT8, C::SINT32, &[32, 16]);
            let mut f11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
                .shader_float16(true)
                .shader_int8(true)
                .vulkan_memory_model(true);
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
                .subgroup_size_control(true)
                .compute_full_subgroups(true)
                .shader_integer_dot_product(true)
                .maintenance4(true);
            let mut fc = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
            let f10 = vk::PhysicalDeviceFeatures::default().shader_int16(true);
            let q = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&[1.0])];
            let names = [khr::cooperative_matrix::NAME.as_ptr()];
            let mut ci = vk::DeviceCreateInfo::default()
                .queue_create_infos(&q)
                .enabled_features(&f10)
                .push_next(&mut f11)
                .push_next(&mut f12)
                .push_next(&mut f13);
            if coop || int8_depth.is_some() {
                ci = ci.enabled_extension_names(&names).push_next(&mut fc);
            }
            let dev = inst.create_device(pd, &ci, None).unwrap();
            let queue = dev.get_device_queue(0, 0);
            let pool = dev.create_command_pool(&vk::CommandPoolCreateInfo::default(), None).unwrap();
            let period_ns = props.limits.timestamp_period as f64;
            Gpu { inst, pd, dev, queue, pool, period_ns, coop, int8_depth, _entry: entry }
        }
    }

    unsafe fn buffer(&self, size: u64, host: bool) -> Buf {
        unsafe {
            use vk::BufferUsageFlags as U;
            use vk::MemoryPropertyFlags as F;
            let b = self
                .dev
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size)
                        .usage(U::STORAGE_BUFFER | U::TRANSFER_SRC | U::TRANSFER_DST),
                    None,
                )
                .unwrap();
            let r = self.dev.get_buffer_memory_requirements(b);
            let want = if host { F::HOST_VISIBLE | F::HOST_COHERENT } else { F::DEVICE_LOCAL };
            let mp = self.inst.get_physical_device_memory_properties(self.pd);
            let ty = mp
                .memory_types_as_slice()
                .iter()
                .enumerate()
                .position(|(i, t)| r.memory_type_bits >> i & 1 == 1 && t.property_flags.contains(want))
                .unwrap() as u32;
            let m = self
                .dev
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default().allocation_size(r.size).memory_type_index(ty),
                    None,
                )
                .unwrap();
            self.dev.bind_buffer_memory(b, m, 0).unwrap();
            Buf { b, m, size }
        }
    }

    unsafe fn free(&self, b: Buf) {
        unsafe {
            self.dev.destroy_buffer(b.b, None);
            self.dev.free_memory(b.m, None);
        }
    }

    unsafe fn submit(&self, f: impl FnOnce(vk::CommandBuffer)) {
        unsafe {
            let cb = self
                .dev
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1),
                )
                .unwrap();
            self.dev.begin_command_buffer(cb[0], &vk::CommandBufferBeginInfo::default()).unwrap();
            f(cb[0]);
            self.dev.end_command_buffer(cb[0]).unwrap();
            self.dev
                .queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cb)], vk::Fence::null())
                .unwrap();
            self.dev.queue_wait_idle(self.queue).unwrap();
            self.dev.free_command_buffers(self.pool, &cb);
        }
    }

    unsafe fn upload(&self, data: &[u8]) -> Buf {
        unsafe {
            let s = self.buffer(data.len() as u64, true);
            let p = self.dev.map_memory(s.m, 0, s.size, vk::MemoryMapFlags::empty()).unwrap();
            std::ptr::copy_nonoverlapping(data.as_ptr(), p as *mut u8, data.len());
            self.dev.unmap_memory(s.m);
            let d = self.buffer(s.size, false);
            self.submit(|cb| {
                self.dev.cmd_copy_buffer(cb, s.b, d.b, &[vk::BufferCopy::default().size(s.size)])
            });
            self.free(s);
            d
        }
    }

    unsafe fn download(&self, d: &Buf) -> Vec<f16> {
        unsafe {
            let s = self.buffer(d.size, true);
            self.submit(|cb| {
                self.dev.cmd_copy_buffer(cb, d.b, s.b, &[vk::BufferCopy::default().size(s.size)])
            });
            let p = self.dev.map_memory(s.m, 0, s.size, vk::MemoryMapFlags::empty()).unwrap();
            let v = std::slice::from_raw_parts(p as *const f16, d.size as usize / 2).to_vec();
            self.free(s);
            v
        }
    }

    /// Runs one kernel repeatedly and returns the median seconds per dispatch.
    unsafe fn run(&self, spv: &[u8], tiles: [u32; 3], full32: bool, bufs: [&Buf; 5], push: [u32; 3], groups: [u32; 2]) -> f64 {
        unsafe {
            let d = &self.dev;
            let code = ash::util::read_spv(&mut std::io::Cursor::new(spv)).unwrap();
            let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).unwrap();
            let binds: Vec<_> = (0..5)
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let dsl = [d
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None)
                .unwrap()];
            let pc = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(12)];
            let layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&dsl).push_constant_ranges(&pc),
                    None,
                )
                .unwrap();
            let entries = [
                vk::SpecializationMapEntry { constant_id: 0, offset: 0, size: 4 },
                vk::SpecializationMapEntry { constant_id: 1, offset: 4, size: 4 },
                vk::SpecializationMapEntry { constant_id: 2, offset: 8, size: 4 },
            ];
            let spec = vk::SpecializationInfo::default()
                .map_entries(&entries)
                .data(bytemuck::cast_slice(&tiles));
            // Matrix shaders assume 32-wide subgroups. AMD defaults to 64, so this must be explicit.
            let mut sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .specialization_info(&spec);
            if full32 {
                stage = stage
                    .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                    .push_next(&mut sg);
            }
            let pipe = d
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)],
                    None,
                )
                .unwrap()[0];
            let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 5 }];
            let dp = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes),
                    None,
                )
                .unwrap();
            let set = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default().descriptor_pool(dp).set_layouts(&dsl),
                )
                .unwrap();
            for (i, b) in bufs.iter().enumerate() {
                let info = [vk::DescriptorBufferInfo { buffer: b.b, offset: 0, range: vk::WHOLE_SIZE }];
                d.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(set[0])
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&info)],
                    &[],
                );
            }
            let qp = d
                .create_query_pool(
                    &vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2),
                    None,
                )
                .unwrap();
            let mut times = vec![];
            // GPUs idle at low clocks: keep it busy for 1.5 s, then keep the last 25 timings.
            let start = std::time::Instant::now();
            while times.len() < 30 || start.elapsed().as_secs_f32() < 1.5 {
                self.submit(|cb| {
                    d.cmd_reset_query_pool(cb, qp, 0, 2);
                    d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                    d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &set, &[]);
                    d.cmd_push_constants(
                        cb, layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&push),
                    );
                    d.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
                    d.cmd_dispatch(cb, groups[0], groups[1], 1);
                    d.cmd_write_timestamp(cb, vk::PipelineStageFlags::COMPUTE_SHADER, qp, 1);
                });
                let mut t = [0u64; 2];
                d.get_query_pool_results(qp, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)
                    .unwrap();
                times.push((t[1] - t[0]) as f64 * self.period_ns * 1e-9);
            }
            d.destroy_query_pool(qp, None);
            d.destroy_descriptor_pool(dp, None);
            d.destroy_pipeline(pipe, None);
            d.destroy_pipeline_layout(layout, None);
            d.destroy_descriptor_set_layout(dsl[0], None);
            d.destroy_shader_module(module, None);
            let mut warm = times.split_off(times.len() - 25);
            warm.sort_by(f64::total_cmp);
            warm[warm.len() / 2]
        }
    }
}


fn f16_bytes(v: &[f16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Index of a value stored in 16-row panels; see GROUP in common.glsl.
fn packed(row: usize, col: usize) -> usize {
    ((row / 16 * (K / 32) + col / 32) * 16 + row % 16) * 32 + col % 32
}

/// Weight at a packed index from the packed little-endian integers.
fn weight(w: &[u8], bits: usize, i: usize) -> f32 {
    if bits == 8 {
        w[i] as i8 as f32
    } else {
        // See common.glsl: low nibbles of each u32 come first, then high nibbles.
        (((w[i / 8 * 4 + i % 4] >> (4 * (i / 4 % 2))) as i8) << 4 >> 4) as f32
    }
}

/// Largest error against a CPU calculation, relative to the typical output size.
fn check(w: &[u8], s: &[f16], x: &[f32], y: &[f16], bits: usize, m: usize, n: usize, rng: &mut Rng) -> f64 {
    let (mut worst, mut sq) = (0f64, 0f64);
    let samples = 400;
    for i in 0..samples {
        // Always include the corners, then random positions.
        let (r, t) = match i {
            0 => (0, 0),
            1 => (m - 1, n - 1),
            _ => (rng.next() as usize % m, rng.next() as usize % n),
        };
        let e: f64 = (0..K)
            .map(|k| {
                let i = packed(r, k);
                let sc = s[i / 32].to_f32();
                (weight(w, bits, i) * sc) as f64 * x[t * K + k] as f64
            })
            .sum();
        worst = worst.max((e - y[t * m + r].to_f32() as f64).abs());
        sq += e * e;
    }
    worst / (sq / samples as f64).sqrt()
}

macro_rules! spv {
    ($n:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $n, ".spv")).as_slice()
    };
}

fn main() {
    let index = std::env::args().nth(1).map_or(0, |a| a.parse().unwrap());
    unsafe {
        let g = Gpu::new(index);
        let mut rng = Rng(0x9E3779B97F4A7C15);
        println!("{:<20}{:>4}{:>8}{:>10}{:>14}{:>10}{:>12}", "kernel", "bits", "tokens", "ms", "weights GB/s", "TFLOP/s", "max error");
        for bits in [8usize, 4] {
            let m = 32768;
            let w: Vec<u8> = (0..m * K * bits / 64).flat_map(|_| rng.next().to_le_bytes()).collect();
            let lim = if bits == 8 { 127.0 } else { 8.0 };
            let s: Vec<f16> = (0..m * K / 32).map(|_| f16::from_f32((0.5 + rng.unit()) * 0.05 / lim)).collect();
            let (wb, sb) = (g.upload(&w), g.upload(&f16_bytes(&s)));
            let bytes = (w.len() + s.len() * 2) as f64;
            let (rd, mv, mc, mi, md, mp) = if bits == 8 {
                (spv!("read8"), spv!("matvec8"), spv!("matmul_coop8"), spv!("matmul_int88"), spv!("matmul_dot8"), spv!("matmul_plain8"))
            } else {
                (spv!("read4"), spv!("matvec4"), spv!("matmul_coop4"), spv!("matmul_int84"), spv!("matmul_dot4"), spv!("matmul_plain4"))
            };
            for n in [1usize, 16, 64, 256] {
                let x: Vec<f16> = (0..n * K).map(|_| f16::from_f32(rng.unit() * 2.0 - 1.0)).collect();
                // INT8 inputs: one scale per 32 values. The engine will do this on the GPU.
                let pad = n.next_multiple_of(16); // panels always hold 16 tokens
                let (mut xs, mut xq, mut xd) = (vec![f16::ZERO; pad * K / 32], vec![0i8; pad * K], vec![0f32; n * K]);
                for i in 0..n * K / 32 {
                    let c = &x[i * 32..][..32];
                    let sc = f16::from_f32(c.iter().fold(0f32, |a, v| a.max(v.to_f32().abs())) / 127.0);
                    let p = packed(i * 32 / K, i * 32 % K);
                    xs[p / 32] = sc;
                    for (j, v) in c.iter().enumerate() {
                        xq[p + j] = (v.to_f32() / sc.to_f32()).round().clamp(-127.0, 127.0) as i8;
                        xd[i * 32 + j] = xq[p + j] as f32 * sc.to_f32();
                    }
                }
                let xf: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
                let xb = g.upload(&f16_bytes(&x));
                let xqb = g.upload(bytemuck::cast_slice(&xq));
                let xsb = g.upload(&f16_bytes(&xs));
                let yb = g.buffer((n * m * 2) as u64, false);
                // (name, shader, [token tiles, row tiles, depth] per workgroup)
                let mut runs: Vec<(&str, &[u8], [u32; 3])> = vec![];
                if n == 1 {
                    runs.push(("read", rd, [1, 1, 0]));
                    runs.push(("matvec", mv, [8, 16, 0]));
                } else {
                    let t = (n as u32 / 16).min(4);
                    if g.coop {
                        runs.push(("matmul_coop", mc, [t, 4, 0]));
                    }
                    if let Some(d) = g.int8_depth {
                        for r in [2, 4] {
                            runs.push(("matmul_int8", mi, [t, r, d]));
                        }
                    }
                    runs.push(("matmul_dot", md, [1, 1, 0]));
                    runs.push(("matmul_plain", mp, [1, 1, 0]));
                }
                for (name, spv, tiles) in runs {
                    let [tt, rt, _] = tiles;
                    let rows = if name == "matvec" { rt } else { 16 * rt };
                    let groups = [m as u32 / rows, if n == 1 { 1 } else { n as u32 / 16 / tt }];
                    let int8 = matches!(name, "matmul_int8" | "matmul_dot");
                    let matrix = matches!(name, "matmul_int8" | "matmul_coop");
                    let input = if int8 { &xqb } else { &xb };
                    let t = g.run(spv, tiles, matrix, [&wb, &sb, input, &yb, &xsb], [K as u32, m as u32, n as u32], groups);
                    let note = if name == "read" {
                        String::from("-")
                    } else {
                        let e = check(&w, &s, if int8 { &xd } else { &xf }, &g.download(&yb), bits, m, n, &mut rng);
                        format!("{e:.1e}{}", if e < 0.01 { "" } else { " WRONG" })
                    };
                    let size = if name == "read" { w.len() as f64 } else { bytes };
                    println!(
                        "{:<20}{bits:>4}{n:>8}{:>10.3}{:>14.1}{:>10.2}{note:>12}",
                        format!("{name} {tt}x{rt}"), t * 1e3, size / t / 1e9, 2.0 * (K * m * n) as f64 / t / 1e12
                    );
                }
                g.free(xqb);
                g.free(xsb);
                g.free(xb);
                g.free(yb);
            }
            g.free(wb);
            g.free(sb);
        }
    }
}
