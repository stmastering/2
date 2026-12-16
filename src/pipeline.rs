use crate::face::Face;
use crate::filters::Plane;
use crate::img::Img;
use crate::{dodge_burn, heal, volumes, Cancelled, Ctl};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Stage {
    pub on: bool,
    pub s: f32,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Params {
    pub heal: Stage,
    pub db: Stage,
    pub vol: Stage,
    pub face: Face,
    /// второй источник кандидатов (внешний детектор), по умолчанию выключен
    pub acne: bool,
}

impl Params {
    pub fn defaults(face: Face) -> Params {
        Params {
            heal: Stage { on: true, s: 0.45 },
            db: Stage { on: false, s: 0.5 },
            vol: Stage { on: false, s: 0.45 },
            face,
            acne: false,
        }
    }
}

pub struct Prepared {
    pub img: Arc<Img>,
    /// мягкая маска кожи: цветовая, ограниченная областью лица
    pub skin: Arc<Plane>,
    /// «сырая» цветовая маска кожи без учёта лица
    pub raw: Arc<Plane>,
    /// настоящая кожа: только её можно брать эталоном (донор, заливка)
    pub clean: Arc<Plane>,
    /// Запретные пиксели: глаза, брови, губы и их локальные цвето-текстурные границы.
    pub exclusion: Arc<Plane>,
    pub scale: f32,
    pub protection_error: Option<String>,
    pub protection_enabled: bool,
    /// Whether the HumanPro-style landmark geometry mask is selected.
    pub humanpro_mask_enabled: bool,
    /// Errors from the face detectors, retained for visible diagnostics.
    pub detector_errors: Vec<String>,
    /// найденные лица (с опорными точками)
    pub faces: Arc<Vec<Face>>,
}

impl Prepared {
    pub fn new(img: Img) -> Prepared {
        Self::with_protection(img, true)
    }

    pub fn with_protection(img: Img, protect: bool) -> Prepared {
        Self::with_protection_shared(Arc::new(img), protect)
    }

    pub fn with_protection_shared(img: Arc<Img>, protect: bool) -> Prepared {
        Self::with_options_shared(img, protect, false)
    }

    pub fn with_options(img: Img, protect: bool, humanpro_mask: bool) -> Prepared {
        Self::with_options_shared(Arc::new(img), protect, humanpro_mask)
    }

    pub fn with_options_shared(img: Arc<Img>, protect: bool, humanpro_mask: bool) -> Prepared {
        // 1. цветовая маска кожи по всему кадру
        let (soft_all, raw, scale) = crate::skin::skin_mask(&img);
        // 2. лицо: по нему строятся зоны-исключения (глаза, брови, рот)
        let mut detector_errors = Vec::new();
        let scrfd = crate::scrfd::detect(&img).unwrap_or_else(|e| {
            detector_errors.push(format!("SCRFD: {e}"));
            Vec::new()
        });
        let dense = crate::mediapipe_face::detect(&img).unwrap_or_else(|e| {
            detector_errors.push(format!("MediaPipe Face Landmarker: {e}"));
            Vec::new()
        });
        // SCRFD provides robust face proposals; MediaPipe supplies the dense
        // geometry. If SCRFD is unavailable or finds nothing, use MediaPipe
        // directly rather than falling back to a second detector.
        let faces = if scrfd.is_empty() {
            dense
        } else {
            // Greedy one-to-one assignment: one MediaPipe mesh must not be
            // reused for two nearby SCRFD boxes in a crowded group photo.
            let mut unused: Vec<usize> = (0..dense.len()).collect();
            let mut refined = Vec::with_capacity(scrfd.len());
            for face in scrfd {
                let g = crate::face::Geometry::of(&face);
                let best = unused.iter().enumerate().filter_map(|(slot, &idx)| {
                    let dg = crate::face::Geometry::of(&dense[idx]);
                    let distance = (g.eye_mid.0-dg.eye_mid.0).hypot(g.eye_mid.1-dg.eye_mid.1);
                    (distance < g.eye_dist.max(dg.eye_dist)*0.75).then_some((slot, idx, distance))
                }).min_by(|a,b| a.2.total_cmp(&b.2));
                if let Some((slot, idx, _)) = best {
                    unused.swap_remove(slot);
                    refined.push(dense[idx]);
                } else {
                    refined.push(face);
                }
            }
            // Keep MediaPipe-only detections too: SCRFD and the landmarker
            // complement one another on small, occluded, or profile faces.
            for idx in unused { refined.push(dense[idx]); }
            refined
        };
        // Keep the public detector contract bounded even when SCRFD and
        // MediaPipe contribute complementary, non-overlapping proposals.
        let mut faces = faces;
        faces.sort_by(|a, b| b.score.total_cmp(&a.score));
        faces.truncate(12);
        // 3. маски: кожа внутри лица + «настоящая кожа» по цветовому гейту
        let (skin, raw, clean, mask_scale, protection_error) = match crate::skin::masks_with_protection(&img, &faces, soft_all, raw, scale, protect) {
            Ok(m) => (m.soft, m.raw, m.clean, m.scale, None),
            Err(err) => {
                let empty = vec![0.0; img.w * img.h];
                (empty.clone(), empty.clone(), empty, scale, Some(err))
            }
        };
        let mut exclusion = vec![0.0f32; img.w * img.h];
        for face in faces.iter().filter(|f| f.has_landmarks()) {
            let one = crate::face::exclusion_mask_for_image(img.w, img.h, face, &img);
            for (a, b) in exclusion.iter_mut().zip(one.iter()) { *a = (*a).max(*b); }
        }
        let skin = if humanpro_mask {
            crate::skin::humanpro_geometry_mask(img.w, img.h, &faces, &exclusion)
        } else {
            skin
        };
        Prepared {
            img,
            skin: Arc::new(skin),
            raw: Arc::new(raw),
            clean: Arc::new(clean),
            exclusion: Arc::new(exclusion),
            scale: mask_scale,
            protection_error,
            protection_enabled: protect,
            humanpro_mask_enabled: humanpro_mask,
            detector_errors,
            faces: Arc::new(faces),
        }
    }

    /// Лицо для стилизации объёма: найденное детектором, иначе запасное.
    pub fn face(&self) -> Face {
        self.faces.first().copied().unwrap_or_else(|| crate::face::detect(&self.skin, self.img.w, self.img.h))
    }
}

#[derive(Default)]
struct Entry {
    key: u64,
    img: Option<Arc<Img>>,
    layer: Option<Arc<Plane>>,
    count: usize,
    heal_mask: Option<Arc<Plane>>,
}

#[derive(Default)]
pub struct Cache {
    e: [Entry; 3],
}

pub struct Out {
    pub img: Arc<Img>,
    pub layer: Option<Arc<Plane>>,
    pub defects: usize,
    /// Exact feathered alpha mask used by Heal.
    pub heal_mask: Option<Arc<Plane>>,
}

fn hash(prev: u64, tag: u8, s: f32, face: Option<&Face>) -> u64 {
    let mut h = DefaultHasher::new();
    prev.hash(&mut h);
    tag.hash(&mut h);
    s.to_bits().hash(&mut h);
    if let Some(f) = face {
        for v in [f.cx, f.cy, f.fw, f.fh, f.angle] {
            v.to_bits().hash(&mut h);
        }
    }
    h.finish()
}

pub fn run(p: &Prepared, par: &Params, cache: &mut Cache, ctl: &Ctl) -> Result<Out, Cancelled> {
    let mut cur = p.img.clone();
    if p.protection_error.is_some() {
        ctl.check()?;
        ctl.set(1.0);
        return Ok(Out { img: cur, layer: None, defects: 0, heal_mask: None });
    }
    let mut key = 0u64;
    let mut layer = None;
    let mut defects = 0;
    let mut heal_mask: Option<Arc<Plane>> = None;
    // кандидаты от внешнего детектора (если он есть и включён)
    let extra: Vec<crate::glow::Hit> = if par.acne && par.heal.on {
        crate::glow::detect(p.img.as_ref())
    } else {
        Vec::new()
    };
    let stages = [(par.heal, 1u8), (par.db, 2u8), (par.vol, 3u8)];
    for (i, (st, tag)) in stages.iter().enumerate() {
        ctl.check()?;
        if !st.on {
            cache.e[i] = Entry::default();
            continue;
        }
        key = hash(key, *tag, st.s, if *tag == 3 { Some(&par.face) } else { None });
        if *tag == 3 {
            for face in p.faces.iter() { key = hash(key, 0, 0.0, Some(face)); }
        }
        if *tag == 1 {
            key = hash(key, 9, if par.acne { 1.0 } else { 0.0 }, None);
        }
        let sub = ctl.scoped(i as f32 / 3.0, 1.0 / 3.0);
        if cache.e[i].key == key && cache.e[i].img.is_some() {
            cur = cache.e[i].img.clone().unwrap();
            if *tag == 2 {
                layer = cache.e[i].layer.clone();
            }
            if *tag == 1 {
                defects = cache.e[i].count;
                heal_mask = cache.e[i].heal_mask.clone();
            }
            continue;
        }
        let mut ent = Entry { key, ..Default::default() };
        match tag {
            1 => {
                // Точные зоны-исключения (глаза, брови, рот) строятся по точкам лица.
                // Если лицо не найдено (крупный план, профиль), ретушь всё равно
                // делается, но только по маске кожи: тёмные структуры — глаза,
                // брови, ресницы, ноздри, губы — отсекаются гейтом по цвету и
                // защитой тёмных деталей в heal.rs.
                if !p.faces.iter().any(Face::has_landmarks)
                    && p.clean.iter().filter(|&&v| v > 0.5).count() < p.img.w * p.img.h / 200 {
                    // Нет ни лица, ни сколько-нибудь надёжной кожи — кадр не трогаем.
                    ent.img = Some(cur.clone());
                    cache.e[i] = ent;
                    continue;
                }
                let r = heal::heal(&cur, &p.skin, &p.raw, &p.clean, &p.exclusion, p.scale, st.s, &extra, &sub)?;
                defects = r.count;
                ent.count = r.count;
                let mask = Arc::new(r.mask);
                ent.heal_mask = Some(mask.clone());
                heal_mask = Some(mask);
                cur = Arc::new(r.img);
            }
            2 => {
                let r = dodge_burn::dodge_burn(&cur, &p.skin, p.scale, st.s, &sub)?;
                let l = Arc::new(r.layer);
                ent.layer = Some(l.clone());
                layer = Some(l);
                cur = Arc::new(r.img);
            }
            _ => {
                let fallback = p.face();
                let faces = if p.faces.is_empty() { std::slice::from_ref(&fallback) } else { p.faces.as_slice() };
                cur = Arc::new(volumes::volumes_multi(&cur, &p.skin, p.scale, faces, st.s, &sub)?);
            }
        }
        ent.img = Some(cur.clone());
        cache.e[i] = ent;
    }
    ctl.set(1.0);
    Ok(Out { img: cur, layer, defects, heal_mask })
}
