//! Non-destructive RGB layer stack primitives. The GUI can retain the original
//! image and replay visible layers without modifying the source pixels.
use crate::{filters::Plane, img::Img};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlendMode {
    Normal,
    SoftLight,
}

#[derive(Clone)]
pub struct Layer {
    pub name: String,
    pub image: Img,
    /// Per-pixel alpha mask in [0, 1], one value per pixel.
    pub mask: Plane,
    pub opacity: f32,
    pub visible: bool,
    pub blend: BlendMode,
}

impl Layer {
    pub fn new(name: impl Into<String>, image: Img) -> Self {
        let mask = vec![1.0; image.w * image.h];
        Self { name: name.into(), image, mask, opacity: 1.0, visible: true, blend: BlendMode::Normal }
    }

    pub fn validate(&self, base: &Img) -> Result<(), String> {
        if self.image.w != base.w || self.image.h != base.h {
            return Err(format!("layer '{}' dimensions do not match base image", self.name));
        }
        if self.image.d.len() != base.w * base.h * 3 || self.mask.len() != base.w * base.h {
            return Err(format!("layer '{}' has invalid buffer length", self.name));
        }
        if !self.opacity.is_finite() || self.mask.iter().any(|v| !v.is_finite()) {
            return Err(format!("layer '{}' contains non-finite alpha", self.name));
        }
        Ok(())
    }
}

fn soft_light(base: f32, blend: f32) -> f32 {
    let b = base.clamp(0.0, 1.0);
    let s = blend.clamp(0.0, 1.0);
    if s <= 0.5 {
        b - (1.0 - 2.0 * s) * b * (1.0 - b)
    } else {
        let d = if b <= 0.25 { ((16.0 * b - 12.0) * b + 4.0) * b } else { b.sqrt() };
        b + (2.0 * s - 1.0) * (d - b)
    }
}

/// Composite layers in order over an immutable base image.
pub fn composite(base: &Img, layers: &[Layer]) -> Result<Img, String> {
    let mut out = base.clone();
    for layer in layers {
        layer.validate(base)?;
        if !layer.visible { continue; }
        let opacity = layer.opacity.clamp(0.0, 1.0);
        for i in 0..base.w * base.h {
            let alpha = opacity * layer.mask[i].clamp(0.0, 1.0);
            if alpha <= 0.0 { continue; }
            for c in 0..3 {
                let k = i * 3 + c;
                let src = layer.image.d[k].clamp(0.0, 1.0);
                let dst = out.d[k].clamp(0.0, 1.0);
                let blended = match layer.blend {
                    BlendMode::Normal => src,
                    BlendMode::SoftLight => soft_light(dst, src),
                };
                out.d[k] = dst * (1.0 - alpha) + blended * alpha;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn img(v: f32) -> Img { Img { w: 2, h: 1, d: vec![v; 6] } }

    #[test]
    fn hidden_or_zero_mask_layer_is_identity() {
        let base = img(0.25);
        let mut layer = Layer::new("heal", img(0.9));
        layer.visible = false;
        assert_eq!(composite(&base, &[layer.clone()]).unwrap().d, base.d);
        layer.visible = true;
        layer.mask.fill(0.0);
        assert_eq!(composite(&base, &[layer]).unwrap().d, base.d);
    }

    #[test]
    fn opacity_and_pixel_mask_are_applied() {
        let base = img(0.2);
        let mut layer = Layer::new("retouch", img(0.8));
        layer.opacity = 0.5;
        layer.mask = vec![1.0, 0.0];
        let out = composite(&base, &[layer]).unwrap();
        assert!((out.d[0] - 0.5).abs() < 1e-6);
        assert!((out.d[3] - 0.2).abs() < 1e-6);
    }

    #[test]
    fn mismatched_dimensions_are_rejected() {
        let base = img(0.2);
        let layer = Layer::new("bad", Img { w: 1, h: 1, d: vec![0.8; 3] });
        assert!(matches!(composite(&base, &[layer]), Err(message) if message.contains("dimensions")));
    }
}
