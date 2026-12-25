//! Compiles the shaders in `shaders/` to SPIR-V and embeds them.
use shaderc::{
    CompileOptions, Compiler, EnvVersion, OptimizationLevel, ResolvedInclude, ShaderKind, SpirvVersion, TargetEnv,
};
use std::{env, fs, path::Path};

/// Shaders that read quantized weights get a 4-bit and an 8-bit build.
const WEIGHT_SHADERS: &[&str] = &["embed", "matvec", "matmul_int8", "matmul_half", "matmul_dot", "matmul_plain"];
const EXPERT_SHADERS: &[&str] = &["matmul_int8", "matmul_half", "matmul_dot", "matmul_plain"];
const SHADERS: &[&str] = &[
    "lookup",
    "group_dot",
    "spread",
    "conv",
    "conv_keep",
    "previous",
    "slice",
    "merge",
    "index_block",
    "index_score",
    "index_select",
    "to_half",
    "delta_net",
    "moe_cache",
    "moe_fetch",
    "moe_route",
    "moe_group",
    "moe_assign",
    "moe_gather",
    "moe_scatter",
    "map",
    "rms_norm",
    "rope",
    "cache_write",
    "cache_write8",
    "attention",
    "attention_coop",
    "attention_join",
    "gather",
    "quantize",
];

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    let out = env::var("OUT_DIR").unwrap();
    let compiler = Compiler::new().unwrap();
    let builds = WEIGHT_SHADERS.iter().flat_map(|n| [(n, "4", ""), (n, "8", "")]);
    // The "x" builds pick their rows by expert; the "y" ones can also read them from system memory.
    let experts = EXPERT_SHADERS.iter().flat_map(|n| [(n, "4", "x"), (n, "8", "x"), (n, "4", "y"), (n, "8", "y")]);
    // The "w" builds keep their history in 32 bits.
    let conv = [
        (&"conv", "", ""),
        (&"conv", "", "w"),
        (&"conv_keep", "", ""),
        (&"conv_keep", "", "w"),
        (&"previous", "", "w"),
    ];
    // The "c" builds read an 8-bit cache.
    let cached = [(&"attention", "", "c"), (&"attention_coop", "", "c")];
    for (name, bits, variant) in
        builds.chain(experts).chain(SHADERS.iter().map(|n| (n, "", ""))).chain(conv).chain(cached)
    {
        let path = format!("shaders/{name}.comp");
        let mut o = CompileOptions::new().unwrap();
        o.set_target_env(TargetEnv::Vulkan, EnvVersion::Vulkan1_3 as u32);
        o.set_target_spirv(SpirvVersion::V1_6);
        o.set_optimization_level(OptimizationLevel::Performance);
        if !bits.is_empty() {
            o.add_macro_definition("BITS", Some(bits));
        }
        match variant {
            "x" => o.add_macro_definition("MOE", None),
            "y" => {
                o.add_macro_definition("MOE", None);
                o.add_macro_definition("SPILL", None);
            }
            "w" => o.add_macro_definition("WIDE", None),
            "c" => o.add_macro_definition("CACHE8", None),
            _ => {}
        }
        o.set_include_callback(|name, _, _, _| {
            let path = format!("shaders/{name}");
            let content = fs::read_to_string(&path).map_err(|e| e.to_string())?;
            Ok(ResolvedInclude { resolved_name: path, content })
        });
        let src = fs::read_to_string(&path).unwrap();
        let spv = compiler
            .compile_into_spirv(&src, ShaderKind::Compute, &path, "main", Some(&o))
            .unwrap_or_else(|e| panic!("{e}"));
        fs::write(Path::new(&out).join(format!("{name}{bits}{variant}.spv")), spv.as_binary_u8()).unwrap();
    }
}
