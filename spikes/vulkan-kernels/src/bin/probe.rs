//! Prints the Vulkan features that decide which kernels a GPU can run.
use ash::{khr, vk};
use std::ffi::CStr;

fn main() {
    unsafe {
        let entry = ash::Entry::load().expect("no Vulkan loader");
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let inst = entry
            .create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)
            .unwrap();
        let coop = khr::cooperative_matrix::Instance::new(&entry, &inst);
        for pd in inst.enumerate_physical_devices().unwrap() {
            let mut sg = vk::PhysicalDeviceSubgroupProperties::default();
            let mut p = vk::PhysicalDeviceProperties2::default().push_next(&mut sg);
            inst.get_physical_device_properties2(pd, &mut p);
            let p = p.properties;
            println!(
                "\n{} (Vulkan {}.{})",
                p.device_name_as_c_str().unwrap().to_string_lossy(),
                vk::api_version_major(p.api_version),
                vk::api_version_minor(p.api_version)
            );
            println!("  subgroup size {}", sg.subgroup_size);
            println!("  max storage buffer {} MiB", p.limits.max_storage_buffer_range >> 20);
            println!("  max shared memory {} KiB", p.limits.max_compute_shared_memory_size >> 10);
            let m = inst.get_physical_device_memory_properties(pd);
            for h in m.memory_heaps_as_slice() {
                println!("  heap {} MiB {:?}", h.size >> 20, h.flags);
            }
            for (i, q) in inst.get_physical_device_queue_family_properties(pd).iter().enumerate() {
                println!("  queue family {i}: x{} {:?}", q.queue_count, q.queue_flags);
            }
            let ext = inst.enumerate_device_extension_properties(pd).unwrap();
            let has = |n: &CStr| ext.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
            println!("  cooperative matrix {}", has(khr::cooperative_matrix::NAME));
            if has(khr::cooperative_matrix::NAME) {
                for c in coop.get_physical_device_cooperative_matrix_properties(pd).unwrap() {
                    println!(
                        "    {}x{}x{} A={:?} B={:?} C={:?} R={:?} {:?}",
                        c.m_size, c.n_size, c.k_size, c.a_type, c.b_type, c.c_type,
                        c.result_type, c.scope
                    );
                }
            }
        }
    }
}
