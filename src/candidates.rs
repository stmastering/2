//! Defect candidate analysis shared by the preview overlay and repair dispatcher.
//! Components are extracted from a binary candidate plane before feathering.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RepairKind { Telea, LargeInpaint, HealFallback }

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidate { pub x0: usize, pub y0: usize, pub x1: usize, pub y1: usize, pub area: usize, pub kind: RepairKind }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SizePolicy { pub telea_max_area: usize, pub large_inpaint_min_area: usize }

impl Default for SizePolicy { fn default() -> Self { Self { telea_max_area: 36, large_inpaint_min_area: 144 } } }
impl SizePolicy {
    pub fn classify(self, area: usize) -> RepairKind {
        if area == 0 { RepairKind::HealFallback }
        else if area <= self.telea_max_area { RepairKind::Telea }
        else if area >= self.large_inpaint_min_area { RepairKind::LargeInpaint }
        else { RepairKind::HealFallback }
    }
}

/// Label 8-connected components. Input must be a binary candidate plane.
pub fn components(candidate: &[u8], w: usize, h: usize, policy: SizePolicy) -> Vec<Candidate> {
    if w == 0 || h == 0 || candidate.len() != w.saturating_mul(h) { return Vec::new(); }
    let mut seen = vec![false; candidate.len()];
    let mut out = Vec::new();
    let mut stack = Vec::<usize>::new();
    for seed in 0..candidate.len() {
        if candidate[seed] == 0 || seen[seed] { continue; }
        seen[seed] = true; stack.push(seed);
        let (mut x0, mut y0, mut x1, mut y1) = (seed % w, seed / w, seed % w, seed / w);
        let mut area = 0usize;
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w); area += 1;
            x0=x0.min(x); y0=y0.min(y); x1=x1.max(x); y1=y1.max(y);
            for yy in y.saturating_sub(1)..=(y+1).min(h-1) {
                for xx in x.saturating_sub(1)..=(x+1).min(w-1) {
                    let j=yy*w+xx;
                    if candidate[j] != 0 && !seen[j] { seen[j]=true; stack.push(j); }
                }
            }
        }
        out.push(Candidate { x0,y0,x1,y1,area,kind:policy.classify(area) });
    }
    out
}

#[cfg(test)] mod tests { use super::*;
    #[test] fn routes_small_medium_and_large_conservatively() { let p=SizePolicy::default(); assert_eq!(p.classify(1),RepairKind::Telea); assert_eq!(p.classify(36),RepairKind::Telea); assert_eq!(p.classify(37),RepairKind::HealFallback); assert_eq!(p.classify(143),RepairKind::HealFallback); assert_eq!(p.classify(144),RepairKind::LargeInpaint); assert_eq!(p.classify(0),RepairKind::HealFallback); }
    #[test] fn labels_eight_connected_regions_and_exact_bounds() { let (w,h)=(8,7); let mut m=vec![0u8;w*h]; for (x,y) in [(1,1),(2,1),(2,2),(5,4),(6,4),(5,5)] { m[y*w+x]=1; } let c=components(&m,w,h,SizePolicy::default()); assert_eq!(c.len(),2); assert_eq!((c[0].area,c[0].x0,c[0].y0,c[0].x1,c[0].y1),(3,1,1,2,2)); assert_eq!((c[1].area,c[1].x0,c[1].y0,c[1].x1,c[1].y1),(3,5,4,6,5)); }
    #[test] fn invalid_dimensions_are_empty() { assert!(components(&[1,0],3,3,SizePolicy::default()).is_empty()); assert!(components(&[],0,0,SizePolicy::default()).is_empty()); }
}