use std::{env, fs, path::PathBuf};
fn main() {
    println!("cargo:rerun-if-env-changed=RETOUCH_ASSET_DIR");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let mut code = String::new();
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let dir = PathBuf::from(env::var_os("RETOUCH_ASSET_DIR").expect("Set RETOUCH_ASSET_DIR for Windows builds"));
        for (constant, file) in [("ORT_DLL","onnxruntime.dll"),("ORT_SHARED_DLL","onnxruntime_providers_shared.dll"),
            ("SCRFD_MODEL","scrfd_2.5g.onnx"),("BISENET_MODEL","face_parsing_resnet18_v2.onnx")] {
            let path = dir.join(file);
            println!("cargo:rerun-if-changed={}", path.display());
            if !path.is_file() { panic!("Missing embedded asset: {}", path.display()); }
            let literal = format!("{:?}", path.to_string_lossy().replace('\\', "/"));
            code.push_str(&format!("pub static {constant}: &[u8] = include_bytes!({literal});\n"));
        }
    } else {
        for constant in ["ORT_DLL","ORT_SHARED_DLL","SCRFD_MODEL","BISENET_MODEL"] {
            code.push_str(&format!("pub static {constant}: &[u8] = &[];\n"));
        }
    }
    fs::write(out.join("retouch_embedded_assets.rs"), code).expect("write embedded asset module");
}
