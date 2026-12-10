//! Retouch core: no GUI dependencies. Classic (non-neural) algorithms; the `Effect`
//! stages in `pipeline` can later be swapped for ONNX-based ones.
pub mod dodge_burn;
pub mod face;
pub mod facedet;
pub mod filters;
pub mod glow;
pub mod heal;
pub mod img;
pub mod lesion_model;
pub mod pipeline;
pub mod redness;
pub mod photo;
pub mod skin;
pub mod volumes;
pub mod scrfd;
pub mod ort_runtime;
pub mod face_parsing;

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

#[derive(Debug)]
pub struct Cancelled;

/// Cancellation token + progress reporting shared with the GUI thread.
#[derive(Clone)]
pub struct Ctl {
    pub cancel: Arc<AtomicBool>,
    pub progress: Arc<AtomicU32>,
    base: f32,
    span: f32,
}

impl Ctl {
    pub fn new() -> Self {
        Ctl { cancel: Arc::new(AtomicBool::new(false)), progress: Arc::new(AtomicU32::new(0)), base: 0.0, span: 1.0 }
    }
    pub fn check(&self) -> Result<(), Cancelled> {
        if self.cancel.load(Ordering::Relaxed) { Err(Cancelled) } else { Ok(()) }
    }
    pub fn set(&self, f: f32) {
        self.progress.store((self.base + self.span * f.clamp(0.0, 1.0)).to_bits(), Ordering::Relaxed);
    }
    pub fn get(&self) -> f32 {
        f32::from_bits(self.progress.load(Ordering::Relaxed))
    }
    pub fn scoped(&self, base: f32, span: f32) -> Ctl {
        Ctl { cancel: self.cancel.clone(), progress: self.progress.clone(), base: self.base + self.span * base, span: self.span * span }
    }
}

impl Default for Ctl {
    fn default() -> Self { Self::new() }
}


// Windows single-file distribution: embedded ONNX Runtime and neural models.
#[cfg(windows)]
pub mod embedded_assets {
    use std::{path::PathBuf, sync::OnceLock};
    include!(concat!(env!("OUT_DIR"), "/retouch_embedded_assets.rs"));
    pub fn ensure_runtime_dir() -> Result<PathBuf, String> {
        static DIR: OnceLock<Result<PathBuf, String>> = OnceLock::new();
        DIR.get_or_init(|| {
            let dir = std::env::temp_dir().join("RetouchStudio-runtime-0.8.0");
            std::fs::create_dir_all(&dir).map_err(|e| format!("Cannot create runtime cache: {e}"))?;
            for (name, bytes) in [("onnxruntime.dll", ORT_DLL), ("onnxruntime_providers_shared.dll", ORT_SHARED_DLL),
                ("scrfd_2.5g.onnx", SCRFD_MODEL), ("face_parsing_resnet18_v2.onnx", BISENET_MODEL)] {
                if bytes.is_empty() { return Err(format!("Embedded asset {name} is missing")); }
                let path = dir.join(name);
                let valid = std::fs::metadata(&path).map(|m| m.len() == bytes.len() as u64).unwrap_or(false);
                if !valid {
                    let tmp = dir.join(format!("{name}.tmp"));
                    std::fs::write(&tmp, bytes).map_err(|e| format!("Cannot unpack {name}: {e}"))?;
                    std::fs::rename(&tmp, &path).or_else(|_| { std::fs::copy(&tmp, &path).map(|_| ()) })
                        .map_err(|e| format!("Cannot install {name}: {e}"))?;
                    let _ = std::fs::remove_file(tmp);
                }
            }
            Ok(dir)
        }).clone()
    }
}
