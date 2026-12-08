//! Glowlytics EfficientNet-B0 multi-signal skin assessment (MIT model).
use crate::img::Img;
use ort::{session::Session, value::Tensor};
use std::{path::PathBuf, sync::{Mutex, OnceLock}};
const INPUT: usize = 224;
static SESSION: OnceLock<Result<Mutex<Session>, String>> = OnceLock::new();
pub fn model_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("RETOUCH_SKIN_SIGNALS_MODEL") { let p=PathBuf::from(p); return p.is_file().then_some(p); }
    let exe=std::env::current_exe().ok()?; let p=exe.parent()?.join("models").join("skin_signals.onnx"); p.is_file().then_some(p)
}
pub fn available() -> bool { model_path().is_some() }
fn init() -> Result<Mutex<Session>, String> {
    crate::yunet::init_runtime()?;
    let path=model_path().ok_or("skin_signals.onnx not found")?;
    let bytes=std::fs::read(&path).map_err(|e|format!("{}: {e}",path.display()))?;
    let session=Session::builder().map_err(|e|e.to_string())?.with_intra_threads(2).map_err(|e|e.to_string())?.commit_from_memory(&bytes).map_err(|e|e.to_string())?;
    Ok(Mutex::new(session))
}
/// Scores are ordered: structure, hydration, sun damage, elasticity (0..100).
/// Preprocessing from model card: resize 256x256, center crop 224, RGB ImageNet normalization.
pub fn infer(img:&Img)->Result<[f32;4],String>{
    if img.w==0||img.h==0||img.d.len()!=img.w*img.h*3{return Err("Invalid image dimensions".into());}
    let resized=image::imageops::resize(&img.to_rgb8(),256,256,image::imageops::FilterType::Triangle);
    let crop=image::imageops::crop_imm(&resized,16,16,INPUT as u32,INPUT as u32).to_image();
    let mean=[0.485f32,0.456,0.406]; let std=[0.229f32,0.224,0.225]; let mut data=vec![0.0f32;3*INPUT*INPUT];
    for (x,y,px) in crop.enumerate_pixels(){let i=y as usize*INPUT+x as usize;for c in 0..3{data[c*INPUT*INPUT+i]=(px[c] as f32/255.0-mean[c])/std[c];}}
    let tensor=Tensor::from_array(([1,3,INPUT,INPUT],data)).map_err(|e|e.to_string())?;
    let session=SESSION.get_or_init(init).as_ref().map_err(Clone::clone)?; let mut session=session.lock().map_err(|e|e.to_string())?;
    let outputs=session.run(ort::inputs![tensor]).map_err(|e|e.to_string())?;
    let (_,values)=outputs.get("output").or_else(||outputs.get("Identity")).ok_or("skin_signals: output tensor not found")?.try_extract_tensor::<f32>().map_err(|e|e.to_string())?;
    if values.len()!=4||values.iter().any(|v|!v.is_finite()){return Err(format!("skin_signals: expected 4 finite scores, got {}",values.len()));}
    let mut scores=[0.0;4];for(dst,src)in scores.iter_mut().zip(values.iter()){*dst=(src*100.0).clamp(0.0,100.0);}Ok(scores)
}
