use shaderc::{CompileOptions, Compiler, EnvVersion, ShaderKind, SpirvVersion, TargetEnv};
use std::{env, fs, path::Path};

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    let out = env::var("OUT_DIR").unwrap();
    let c = Compiler::new().unwrap();
    for name in ["read", "matvec", "matmul_coop", "matmul_int8", "matmul_plain", "matmul_dot"] {
        for bits in ["4", "8"] {
            let path = format!("shaders/{name}.comp");
            let src = fs::read_to_string(&path).unwrap();
            let mut o = CompileOptions::new().unwrap();
            o.set_target_env(TargetEnv::Vulkan, EnvVersion::Vulkan1_3 as u32);
            o.set_target_spirv(SpirvVersion::V1_6);
            o.add_macro_definition("BITS", Some(bits));
            o.set_include_callback(|name, _, _, _| {
                let path = format!("shaders/{name}");
                let content = fs::read_to_string(&path).map_err(|e| e.to_string())?;
                Ok(shaderc::ResolvedInclude { resolved_name: path, content })
            });
            o.set_optimization_level(shaderc::OptimizationLevel::Performance);
            let spv = c
                .compile_into_spirv(&src, ShaderKind::Compute, &path, "main", Some(&o))
                .unwrap_or_else(|e| panic!("{e}"));
            fs::write(Path::new(&out).join(format!("{name}{bits}.spv")), spv.as_binary_u8()).unwrap();
        }
    }
}
