//! Shared ONNX Runtime initialization for the SCRFD detector.
use std::sync::OnceLock;

pub fn init() -> Result<(), String> {
    static RUNTIME: OnceLock<Result<(), String>> = OnceLock::new();
    RUNTIME.get_or_init(load).clone()
}

fn load() -> Result<(), String> {
    #[cfg(target_os = "windows")]
    const LIB: &str = "onnxruntime.dll";
    #[cfg(target_os = "linux")]
    const LIB: &str = "libonnxruntime.so.1.23.2";
    #[cfg(all(not(target_os = "linux"), not(target_os = "windows")))]
    const LIB: &str = "libonnxruntime.dylib";
    #[cfg(windows)]
    let path = crate::embedded_assets::ensure_runtime_dir()?.join(LIB);
    #[cfg(not(windows))]
    let path = {
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let local = exe.with_file_name(LIB);
        #[cfg(not(target_os = "linux"))]
        { std::env::var_os("ORT_DYLIB_PATH").map(std::path::PathBuf::from).unwrap_or(local) }
        #[cfg(target_os = "linux")]
        { local }
    };
    ort::init_from(&path).map_err(|e| format!("{}: {e}", path.display()))?.commit();
    Ok(())
}
