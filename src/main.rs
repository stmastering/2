#![cfg_attr(windows, windows_subsystem = "windows")]
//! Retouch Studio: simple automatic Heal. Egui front-end; all processing runs in a worker thread.
use eframe::egui::{self, Color32, RichText};
use retouch::face::Face;
use retouch::img::Img;
use retouch::heal::Spot;
use retouch::photo::{self, load_rgb, save_rgb};
use eframe::glow::HasContext as _;
use retouch::pipeline::{self, Cache, Params, Prepared};
use retouch::Ctl;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::time::{Duration, Instant};

const AMBER: Color32 = Color32::from_rgb(200, 140, 90);
const BTN: Color32 = Color32::from_rgb(34, 38, 46);
const BTN_ACCENT: Color32 = Color32::from_rgb(168, 105, 60);
const BG: Color32 = Color32::from_rgb(20, 22, 26);
const PANEL: Color32 = Color32::from_rgb(31, 35, 41);
const MUTED: Color32 = Color32::from_rgb(140, 148, 160);
const SEG_WARNING: &str = "Не удалось построить маску BiSeNet или применить защиту маски. Heal остановлен, чтобы не ретушировать по неполной маске.";

enum Cmd {
    Load { gen: u64, path: PathBuf },
    Clear,
    Run { gen: u64, s: f32, protect: bool, acne: bool, spots: Vec<Spot> },
    Export { path: PathBuf, s: f32, protect: bool, acne: bool, spots: Vec<Spot> },
    Batch { files: Vec<PathBuf>, dir: PathBuf, s: f32, protect: bool, acne: bool },
}

struct Job { cmd: Cmd, ctl: Ctl }
type ThumbJob = (PathBuf, Arc<AtomicBool>);

enum Ev {
    Thumb { path: PathBuf, w: usize, h: usize, rgba: Vec<u8> },
    Loaded { gen: u64, path: PathBuf, w: usize, h: usize, fw: u32, fh: u32, rgba: Vec<u8> },
    Result { gen: u64, rgba: Vec<u8>, mask_rgba: Option<Vec<u8>>, defects: usize, ms: u128, face_found: bool, warning: Option<String> },
    Cancelled { gen: u64 },
    LoadError { gen: u64, message: String },
    Done(String),
    Error(String),
}

fn unique(dir: &Path, stem: &str) -> PathBuf {
    let mut p = dir.join(format!("{stem}_retouched.jpg"));
    let mut n = 2;
    while p.exists() {
        p = dir.join(format!("{stem}_retouched_{n}.jpg"));
        n += 1;
    }
    p
}

fn params(s: f32, acne: bool) -> Params {
    let mut p = Params::defaults(Face::empty());
    p.heal.on = true;
    p.heal.s = s;
    p.db.on = false;
    p.vol.on = false;
    p.acne = acne;
    p
}

fn send_event(tx: &Sender<Ev>, ctx: &egui::Context, ev: Ev) {
    let _ = tx.send(ev);
    ctx.request_repaint();
}

fn send_thumb(path: PathBuf, rgb: &image::RgbImage, tx: &Sender<Ev>, ctx: &egui::Context) {
    let scale = (220.0 / rgb.width() as f64).min(150.0 / rgb.height() as f64).min(1.0);
    let t = image::imageops::thumbnail(rgb, (rgb.width() as f64 * scale).round().max(1.0) as u32,
        (rgb.height() as f64 * scale).round().max(1.0) as u32);
    send_event(tx, ctx, Ev::Thumb { path, w: t.width() as usize, h: t.height() as usize,
        rgba: image::DynamicImage::ImageRgb8(t).into_rgba8().into_raw() });
}

fn thumbnails(rx: Receiver<ThumbJob>, tx: Sender<Ev>, ctx: egui::Context) {
    while let Ok((path, active)) = rx.recv() {
        if !active.load(Ordering::Relaxed) { continue; }
        if let Ok(rgb) = load_rgb(&path) {
            if active.load(Ordering::Relaxed) { send_thumb(path, &rgb, &tx, &ctx); }
        }
    }
}

fn prepare_selected(preview: &mut Option<Img>, prep: &mut Option<Prepared>, cache: &mut Cache, protect: bool) {
    let img = preview.take().map(Arc::new).or_else(|| {
        prep.as_ref().filter(|p| p.protection_enabled != protect).map(|p| p.img.clone())
    });
    if let Some(img) = img {
        *prep = None;
        *cache = Cache::default();
        *prep = Some(Prepared::with_protection_shared(img, protect));
    }
}

fn warning(p: &Prepared) -> Option<String> {
    if p.protection_error.is_some() {
        Some(SEG_WARNING.into())
    } else if p.faces.is_empty() && p.protection_enabled && !p.detector_errors.is_empty() {
        Some(format!("Лица не обнаружены; Heal остановлен. Подробности SCRFD: {}", p.detector_errors.join(" | ")))
    } else if p.faces.is_empty() && p.protection_enabled {
        Some("Лицо не обнаружено — Heal пропущен, фон не обрабатывался".into())
    } else {
        None
    }
}

fn worker(rx: Receiver<Job>, tx: Sender<Ev>, ctx: egui::Context, max_side: u32) {
    let mut full: Option<image::RgbImage> = None;
    let mut preview: Option<Img> = None;
    let mut prep: Option<Prepared> = None;
    let mut cache = Cache::default();
    let send = |e| send_event(&tx, &ctx, e);
    while let Ok(Job { cmd, ctl }) = rx.recv() {
        match cmd {
            Cmd::Clear => {
                full = None;
                preview = None;
                prep = None;
                cache = Cache::default();
            }
            Cmd::Load { gen, path } => {
                if ctl.check().is_err() { send(Ev::Cancelled { gen }); continue; }
                full = None;
                preview = None;
                prep = None;
                cache = Cache::default();
                let rgb = match load_rgb(&path) {
                    Ok(rgb) => rgb,
                    Err(message) => { send(Ev::LoadError { gen, message }); continue; }
                };
                if ctl.check().is_err() { send(Ev::Cancelled { gen }); continue; }
                send_thumb(path.clone(), &rgb, &tx, &ctx);
                let pv = Img::preview(&rgb, max_side);
                send(Ev::Loaded { gen, path, w: pv.w, h: pv.h, fw: rgb.width(), fh: rgb.height(), rgba: pv.to_rgba8() });
                full = Some(rgb);
                preview = Some(pv);
            }
            Cmd::Run { gen, s, protect, acne, spots } => {
                let t = Instant::now();
                let result = (|| {
                    ctl.check()?;
                    prepare_selected(&mut preview, &mut prep, &mut cache, protect);
                    let p = prep.as_ref().ok_or(retouch::Cancelled)?;
                    let mut o = pipeline::run(p, &params(s, acne), &mut cache, &ctl)?;
                    let corrected = retouch::heal::manual_retouch(&o.img, &p.skin, &p.clean, &p.exclusion, &spots, 1.0, &ctl)?;
                    o.img = Arc::new(corrected);
                    Ok::<_, retouch::Cancelled>((o, p.faces.iter().any(Face::has_landmarks), warning(p)))
                })();
                match result {
                    Ok((o, face_found, warning)) if ctl.check().is_ok() => send(Ev::Result { gen, rgba: o.img.to_rgba8(), mask_rgba: o.heal_mask.as_ref().map(|m| { let mut px = Vec::with_capacity(m.len() * 4); for &a in m.iter() { px.extend_from_slice(&[255, 54, 38, (a.clamp(0.0, 1.0) * 170.0) as u8]); } px }), defects: o.defects, ms: t.elapsed().as_millis(), face_found, warning }),
                    _ => send(Ev::Cancelled { gen }),
                }
            }
            Cmd::Export { path, s, protect, acne, spots } => {
                let result = (|| {
                    ctl.check().map_err(|_| "Сохранение отменено".to_string())?;
                    let mut rgb = full.as_ref().ok_or("Нет открытого кадра")?.clone();
                    prepare_selected(&mut preview, &mut prep, &mut cache, protect);
                    let p = prep.as_ref().ok_or("Нет открытого кадра")?;
                    if s > 0.0 { if let Some(msg) = warning(p) { return Err(msg.into()); } }
                    photo::export_heal(&mut rgb, p, s, acne, &spots, &mut cache, &ctl).map_err(|_| "Сохранение отменено".to_string())?;
                    save_rgb(&path, &rgb)
                })();
                match result {
                    Ok(()) => send(Ev::Done(format!("Сохранено: {}", path.display()))),
                    Err(e) => send(Ev::Error(e)),
                }
            }
            Cmd::Batch { files, dir, s, protect, acne } => {
                let total = files.len();
                let mut ok = 0;
                let mut error = None;
                for (k, p) in files.iter().enumerate() {
                    if ctl.check().is_err() { break; }
                    let stem = p.file_stem().unwrap_or_default().to_string_lossy();
                    let sub = ctl.scoped(k as f32 / total as f32, 1.0 / total as f32);
                    sub.set(0.0);
                    let result = (|| {
                        let mut rgb = load_rgb(p)?;
                        sub.check().map_err(|_| "Отменено".to_string())?;
                        // Защита определяется независимо для каждого файла в пачке.
                        let analysis = Arc::new(Img::preview(&rgb, max_side));
                        let mut prepared = Prepared::with_protection_shared(analysis.clone(), true);
                        if prepared.faces.is_empty() {
                            prepared = Prepared::with_protection_shared(analysis, false);
                        }
                        if s > 0.0 {
                            if let Some(msg) = warning(&prepared) {
                                return Err(msg.into());
                            }
                        }
                        photo::export_heal(&mut rgb, &prepared, s, acne, &[], &mut Cache::default(), &sub).map_err(|_| "Отменено".to_string())?;
                        save_rgb(&unique(&dir, &stem), &rgb)
                    })();
                    match result {
                        Ok(()) => ok += 1,
                        Err(e) => { if ctl.check().is_err() { break; } error.get_or_insert(e); }
                    }
                }
                let action = if ctl.check().is_err() { "Пакетная обработка отменена" } else { "Пакетная обработка завершена" };
                let info = error.unwrap_or_else(|| format!("Папка: {}", dir.display()));
                send(Ev::Done(format!("{action}: {ok} из {total}. {info}")));
            }
        }
    }
}

struct Item {
    path: PathBuf,
    thumb: Option<egui::TextureHandle>,
    active: Arc<AtomicBool>,
}

struct App {
    tx: Sender<Job>,
    thumbs: Sender<ThumbJob>,
    rx: Receiver<Ev>,
    ctl: Ctl,
    items: Vec<Item>,
    sel: Option<usize>,
    strength: f32,
    healed: bool,
    protect: bool,
    /// второй источник кандидатов (внешний детектор), доступен если есть модель
    acne: bool,
    gen: u64,
    busy: bool,
    writing: bool,
    last_change: Option<Instant>,
    orig: Option<egui::TextureHandle>,
    res: Option<egui::TextureHandle>,
    mask_tex: Option<egui::TextureHandle>,
    show_mask: bool,
    mask_opacity: f32,
    size: (usize, usize),
    full_size: (u32, u32),
    status: String,
    show_orig: bool,
    zoom: f32,
    pan: egui::Vec2,
    fit: bool,
    brush_enabled: bool,
    show_support: bool,
    show_about: bool,
    brush_radius: f32,
    manual_spots: Vec<Spot>,
    stroke_starts: Vec<usize>,
    cur: Option<PathBuf>,
    /// служебное: прямоугольники крестиков в ленте (только для headless-тестов)
    #[cfg(test)]
    close_rects: Vec<(usize, egui::Rect)>,
    /// служебное: кнопки верхней панели (только для headless-тестов)
    #[cfg(test)]
    top_buttons: Vec<(String, egui::Rect)>,
}

fn style(ctx: &egui::Context) {
    let mut v = egui::Visuals::dark();
    v.panel_fill = BG;
    v.window_fill = PANEL;
    v.extreme_bg_color = BG;
    v.widgets.noninteractive.bg_fill = PANEL;
    v.widgets.inactive.weak_bg_fill = BTN;
    v.widgets.inactive.bg_fill = BTN;
    v.widgets.hovered.weak_bg_fill = Color32::from_rgb(46, 52, 62);
    v.widgets.hovered.bg_fill = Color32::from_rgb(46, 52, 62);
    v.widgets.active.weak_bg_fill = BTN_ACCENT;
    v.selection.bg_fill = AMBER;
    v.widgets.inactive.rounding = 8.0.into();
    v.widgets.hovered.rounding = 8.0.into();
    v.widgets.active.rounding = 8.0.into();
    ctx.set_visuals(v);
    let mut st = (*ctx.style()).clone();
    st.spacing.button_padding = egui::vec2(16.0, 10.0);
    st.interaction.show_tooltips_only_when_still = true;
    st.interaction.tooltip_grace_time = 0.25;
    st.spacing.item_spacing = egui::vec2(10.0, 8.0);
    ctx.set_style(st);
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        style(&cc.egui_ctx);
        let (tx, wrx) = channel();
        let (wtx, rx) = channel();
        let (thumbs, thumbnails_rx) = channel();
        let (ttx, tctx) = (wtx.clone(), cc.egui_ctx.clone());
        std::thread::spawn(move || thumbnails(thumbnails_rx, ttx, tctx));
        let ctx = cc.egui_ctx.clone();
        let gpu_limit = if let Some(render) = &cc.wgpu_render_state {
            render.device.limits().max_texture_dimension_2d
        } else if let Some(gl) = &cc.gl {
            (unsafe { gl.get_parameter_i32(eframe::glow::MAX_TEXTURE_SIZE) }).max(1) as u32
        } else {
            2048
        };
        let max_side = gpu_limit.min(photo::ANALYSIS_SIDE);
        std::thread::spawn(move || worker(wrx, wtx, ctx, max_side));
        let mut app = App {
            tx, thumbs, rx, ctl: Ctl::new(), items: vec![], sel: None, strength: 0.45, healed: false, protect: true, acne: false, gen: 0, busy: false, writing: false, last_change: None,
            orig: None, res: None, mask_tex: None, show_mask: false, mask_opacity: 0.68, size: (0, 0), full_size: (0, 0), status: "Нет выбранного файла".into(), show_orig: false, zoom: 1.0,
            pan: egui::Vec2::ZERO, fit: true, brush_enabled: false, show_support: false, show_about: false, brush_radius: 18.0, manual_spots: Vec::new(), stroke_starts: Vec::new(), cur: None,
            #[cfg(test)]
            close_rects: Vec::new(),
            #[cfg(test)]
            top_buttons: Vec::new(),
        };
        app.add_files(std::env::args_os().skip(1).map(PathBuf::from).collect());
        app
    }
    fn start(&mut self, cmd: Cmd) {
        self.ctl.cancel.store(true, Ordering::Relaxed);
        self.ctl = Ctl::new();
        self.busy = true;
        let _ = self.tx.send(Job { cmd, ctl: self.ctl.clone() });
    }
    fn add_files(&mut self, files: Vec<PathBuf>) {
        if self.writing { return; }
        let first = self.items.len();
        for path in files {
            if self.items.iter().any(|i| i.path == path) { continue; }
            self.items.push(Item { path, thumb: None, active: Arc::new(AtomicBool::new(true)) });
        }
        if first == self.items.len() { return; }
        self.select(first);
        for it in &self.items[first + 1..] {
            let _ = self.thumbs.send((it.path.clone(), it.active.clone()));
        }
    }
    fn remove(&mut self, i: usize) {
        if self.writing || i >= self.items.len() { return; }
        self.items.remove(i).active.store(false, Ordering::Relaxed);
        match self.sel {
            Some(j) if i < j => self.sel = Some(j - 1),
            Some(j) if i == j && !self.items.is_empty() => self.select(i.min(self.items.len() - 1)),
            Some(j) if i == j => {
                self.reset_view();
                self.sel = None;
                self.busy = false;
                self.status = "Нет выбранного файла".into();
                self.ctl.cancel.store(true, Ordering::Relaxed);
                let _ = self.tx.send(Job { cmd: Cmd::Clear, ctl: Ctl::new() });
            }
            _ => {}
        }
    }
    fn reset_view(&mut self) {
        self.gen += 1;
        self.orig = None;
        self.res = None;
        // A mask belongs to the previously selected image. Never keep its
        // overlay visible while the next image is loading or after a load error.
        self.mask_tex = None;
        self.show_mask = false;
        self.size = (0, 0);
        self.full_size = (0, 0);
        self.cur = None;
        self.last_change = None;
        self.show_orig = false;
        self.fit = true;
        self.manual_spots.clear();
        self.stroke_starts.clear();
        self.brush_enabled = false;
    }
    fn select(&mut self, i: usize) {
        if self.writing || i >= self.items.len() { return; }
        if let Some(old) = self.sel.and_then(|j| self.items.get(j)) {
            if old.thumb.is_none() { let _ = self.thumbs.send((old.path.clone(), old.active.clone())); }
        }
        self.reset_view();
        // Каждая выбранная фотография начинает с включённой защиты;
        // результат собственного поиска лица при необходимости её отключит.
        self.protect = true;
        self.sel = Some(i);
        let path = self.items[i].path.clone();
        self.status = format!("Загрузка {}…", path.file_name().unwrap_or_default().to_string_lossy());
        self.start(Cmd::Load { gen: self.gen, path });
    }
    fn run(&mut self) {
        if self.orig.is_none() || (!self.healed && self.manual_spots.is_empty()) || self.writing { return; }
        self.gen += 1;
        self.show_orig = false;
        self.start(Cmd::Run { gen: self.gen, s: if self.healed { self.strength } else { 0.0 }, protect: self.protect, acne: self.acne, spots: self.manual_spots.clone() });
    }
    fn undo_last_stroke(&mut self) {
        if let Some(start) = self.stroke_starts.pop() {
            self.manual_spots.truncate(start);
            self.last_change = Some(Instant::now());
            self.show_orig = false;
        }
    }
    fn save_current(&mut self) {
        let Some(src) = self.cur.clone() else { return };
        let stem = src.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or("photo".into());
        let Some(dest) = pick_save_path(&src, &stem) else { return };
        self.writing = true;
        self.status = "Сохранение в полном разрешении…".into();
        self.start(Cmd::Export { path: dest, s: if self.healed { self.strength } else { 0.0 }, protect: self.protect, acne: self.acne, spots: self.manual_spots.clone() });
    }
    fn batch(&mut self) {
        if self.items.is_empty() {
            return;
        }
        let Some(dir) = pick_folder() else { return };
        self.writing = true;
        self.status = "Пакетная обработка…".into();
        let files = self.items.iter().map(|i| i.path.clone()).collect();
        self.start(Cmd::Batch { files, dir, s: self.strength, protect: self.protect, acne: self.acne });
    }
}

fn tex(ctx: &egui::Context, name: &str, w: usize, h: usize, rgba: &[u8]) -> egui::TextureHandle {
    ctx.load_texture(name, egui::ColorImage::from_rgba_unmultiplied([w, h], rgba), egui::TextureOptions::LINEAR)
}

/// Диалоги выбора файлов живут в отдельной фиче: без них интерфейс
/// собирается и проверяется headless-тестами (без системных библиотек).
#[cfg(feature = "dialogs")]
fn pick_open_files() -> Option<Vec<PathBuf>> {
    rfd::FileDialog::new().add_filter("Изображения", &["jpg", "jpeg", "png", "tif", "tiff"]).pick_files()
}
#[cfg(not(feature = "dialogs"))]
fn pick_open_files() -> Option<Vec<PathBuf>> { None }

#[cfg(feature = "dialogs")]
fn pick_save_path(src: &Path, stem: &str) -> Option<PathBuf> {
    rfd::FileDialog::new()
        .set_file_name(format!("{stem}_retouched.jpg"))
        .add_filter("JPEG", &["jpg", "jpeg"]).add_filter("PNG", &["png"]).add_filter("TIFF", &["tif", "tiff"])
        .set_directory(src.parent().unwrap_or(Path::new("."))).save_file()
}
#[cfg(not(feature = "dialogs"))]
fn pick_save_path(_src: &Path, _stem: &str) -> Option<PathBuf> { None }

#[cfg(feature = "dialogs")]
fn pick_folder() -> Option<PathBuf> {
    rfd::FileDialog::new().set_title("Папка для готовых JPEG").pick_folder()
}
#[cfg(not(feature = "dialogs"))]
fn pick_folder() -> Option<PathBuf> { None }

fn button(ui: &mut egui::Ui, text: &str, accent: bool, enabled: bool) -> egui::Response {
    let mut b = egui::Button::new(RichText::new(text).size(16.0).color(if enabled { Color32::from_rgb(232, 236, 242) } else { MUTED }));
    b = b.fill(if accent && enabled { BTN_ACCENT } else { BTN }).stroke(egui::Stroke::new(1.0_f32, Color32::from_rgb(52, 58, 68)));
    ui.add_enabled(enabled, b)
}

impl eframe::App for App {
    fn clear_color(&self, _: &egui::Visuals) -> [f32; 4] {
        BG.to_normalized_gamma_f32()
    }

    fn update(&mut self, ctx: &egui::Context, _f: &mut eframe::Frame) {
        self.ui(ctx);
    }
}

/// Всё рисование интерфейса вынесено из eframe: так поведение окна можно
/// проверять headless-тестами egui (без дисплея и без системных диалогов).
impl App {
    fn ui(&mut self, ctx: &egui::Context) {
        while let Ok(ev) = self.rx.try_recv() {
            match ev {
                Ev::Thumb { path, w, h, rgba } => {
                    if let Some(it) = self.items.iter_mut().find(|i| i.path == path) {
                        it.thumb = Some(tex(ctx, &path.to_string_lossy(), w, h, &rgba));
                    }
                }
                Ev::Loaded { gen, path, w, h, fw, fh, rgba } if gen == self.gen => {
                    self.orig = Some(tex(ctx, "orig", w, h, &rgba));
                    self.size = (w, h);
                    self.full_size = (fw, fh);
                    self.fit = true;
                    self.cur = Some(path.clone());
                    self.busy = false;
                    self.status = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
                    self.run();
                }
                Ev::Result { gen, rgba, mask_rgba, defects, ms, face_found, warning } => {
                    if gen == self.gen {
                        // If protection was requested but no face was detected, turn it off
                        // and rerun explicitly in unprotected mode instead of silently
                        // leaving the user with an unchanged image.
                        if self.protect && !face_found {
                            self.protect = false;
                            self.res = None;
                            self.mask_tex = None;
                            self.status = "Лицо не обнаружено — защита отключена автоматически. Повторная обработка без защиты…".into();
                            self.run();
                            continue;
                        }
                        self.res = Some(tex(ctx, "res", self.size.0, self.size.1, &rgba));
                        self.mask_tex = mask_rgba.map(|pixels| tex(ctx, "heal-mask", self.size.0, self.size.1, &pixels));
                        self.busy = false;
                        self.status = if let Some(message) = warning { message.into() } else if face_found { if defects == 0 { format!("Лицо обнаружено · пятна не найдены · {:.1} с{}", ms as f32 / 1000.0, if self.protect { " · маска BiSeNet · защита маски" } else { "" }) } else { format!("Исправлено пятен: {defects} · {:.1} с{}", ms as f32 / 1000.0, if self.protect { " · защита маски" } else { "" }) } } else if self.protect { "Лицо не обнаружено — Heal пропущен".into() } else { format!("Лицо не обнаружено · обработка по маске кожи · пятен: {defects}").into() };
                    }
                }
                Ev::Cancelled { gen } => {
                    if gen == self.gen {
                        self.busy = false;
                        self.status = "Операция отменена".into();
                    }
                }
                Ev::Loaded { .. } => {},
                Ev::LoadError { gen, message } => {
                    if gen == self.gen { self.busy = false; self.status = message; }
                }
                Ev::Done(s) | Ev::Error(s) => {
                    self.writing = false;
                    self.busy = false;
                    self.status = s;
                }
            }
        }
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().filter_map(|f| f.path.clone()).collect());
        if !dropped.is_empty() {
            self.add_files(dropped);
        }
        if let Some(t) = self.last_change {
            if t.elapsed() >= Duration::from_millis(150) {
                self.last_change = None;
                self.run();
            } else {
                ctx.request_repaint_after(Duration::from_millis(50));
            }
        }
        let undo_pressed = ctx.input(|i| (i.modifiers.ctrl || i.modifiers.command) && i.key_pressed(egui::Key::Z));
        if undo_pressed && !self.stroke_starts.is_empty() && !self.writing {
            self.undo_last_stroke();
        }
        if self.busy {
            ctx.request_repaint_after(Duration::from_millis(50));
        }

        // Прямоугольники кнопок верхней панели — только для headless-тестов.
        #[cfg_attr(not(test), allow(unused_mut, unused_variables))]
        let mut top_buttons: Vec<(String, egui::Rect)> = Vec::new();
        egui::TopBottomPanel::top("top").exact_height(70.0)
            .frame(egui::Frame::none().fill(PANEL).inner_margin(egui::Margin::symmetric(12.0, 0.0)))
            .show(ctx, |ui| {
                // Отступ сверху центрирует ряд кнопок по вертикали внутри серой панели.
                ui.add_space(12.0);
                ui.horizontal_wrapped(|ui| {
                    let narrow = ui.available_width() < 1050.0;
                    ui.spacing_mut().item_spacing.x = if narrow { 4.0 } else { 7.0 };
                    ui.spacing_mut().button_padding.x = if narrow { 5.0 } else { 9.0 };
                    ui.add_space(7.0);
                    ui.label(RichText::new("RETOUCH").size(22.0).strong().color(Color32::WHITE));
                    ui.label(RichText::new("STUDIO").size(22.0).strong().color(AMBER));
                    ui.add_space(9.0);
                    let loaded = self.orig.is_some();
                    if button(ui, "Открыть", false, !self.writing).clicked() {
                        if let Some(p) = pick_open_files() {
                            self.add_files(p);
                        }
                    }
                    if button(ui, "Авто Heal", false, loaded && !self.busy).clicked() {
                        self.healed = true;
                        self.run();
                    }
                    if button(ui, "Кисть", self.brush_enabled, loaded && !self.writing).on_hover_text("Ретушь пятен с восстановлением текстуры. Колесо — масштаб, Alt + колесо — размер кисти").clicked() {
                        self.brush_enabled = !self.brush_enabled;
                        self.show_orig = false;
                    }
                    if self.brush_enabled {
                        ui.label(RichText::new(format!("Кисть {:.0}px", self.brush_radius)).size(13.0).color(MUTED));
                    }
                    if button(ui, "Шаг назад", false, !self.stroke_starts.is_empty() && !self.writing)
                        .on_hover_text("Отменить последний штрих кисти (Ctrl+Z)").clicked() {
                        self.undo_last_stroke();
                    }
                    let resp_orig = button(ui, "До/После", self.show_orig, self.res.is_some())
                        .on_hover_text("Переключить между оригиналом и ретушью");
                    #[cfg(test)]
                    top_buttons.push(("До/После".to_string(), resp_orig.rect));
                    if resp_orig.clicked() {
                        self.show_orig = !self.show_orig;
                    }
                    if button(ui, "Маска Heal", self.show_mask, loaded && self.mask_tex.is_some()).on_hover_text("Показать точную область и мягкие края коррекции Heal").clicked() { self.show_mask = !self.show_mask; }
                    if self.show_mask {
                        ui.spacing_mut().slider_width = 62.0;
                        ui.add(egui::Slider::new(&mut self.mask_opacity, 0.10..=1.0).show_value(false).text("Прозрачность"));
                    }
                    if button(ui, "Вписать", false, loaded).on_hover_text("Вписать кадр в окно").clicked() {
                        self.fit = true;
                    }
                    ui.add_space(5.0);
                    ui.label(RichText::new("Интенсивность").size(14.0).color(MUTED));
                    ui.spacing_mut().slider_width = 85.0;
                    let r = ui.add_enabled(loaded && !self.writing, egui::Slider::new(&mut self.strength, 0.0..=1.0).show_value(false));
                    if r.changed() { self.last_change = Some(Instant::now()); }
                    ui.label(RichText::new(format!("{:.0}%", self.strength * 100.0)).size(14.0));
                    ui.add_space(19.0);
                    if button(ui, "Сохранить", false, loaded && !self.busy).clicked() {
                        self.save_current();
                    }
                    if button(ui, "Пакетный JPEG", true, !self.items.is_empty() && !self.busy).clicked() {
                        self.batch();
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let (coffee_rect, _) = ui.allocate_exact_size(egui::vec2(34.0, 34.0), egui::Sense::hover());
                        let coffee = ui.interact(coffee_rect, ui.make_persistent_id("about_coffee_icon"), egui::Sense::click());
                        if coffee.hovered() {
                            ui.painter().rect_filled(coffee_rect, 6.0, Color32::from_rgba_unmultiplied(255, 255, 255, 12));
                        }
                        let p = ui.painter();
                        let cup_color = Color32::from_rgb(190, 132, 76);
                        let cup = egui::Rect::from_min_max(
                            coffee_rect.min + egui::vec2(6.0, 15.0),
                            coffee_rect.min + egui::vec2(23.0, 26.0)
                        );
                        p.rect_filled(cup, 2.5, cup_color);
                        p.rect_stroke(cup, 2.5, egui::Stroke::new(1.2, Color32::from_rgb(220, 190, 155)));
                        p.circle_stroke(coffee_rect.min + egui::vec2(24.0, 19.5), 3.5, egui::Stroke::new(1.8, cup_color));
                        p.line_segment(
                            [coffee_rect.min + egui::vec2(11.0, 10.0), coffee_rect.min + egui::vec2(9.0, 6.0)],
                            egui::Stroke::new(1.3, Color32::from_rgb(170, 175, 185))
                        );
                        p.line_segment(
                            [coffee_rect.min + egui::vec2(18.0, 10.0), coffee_rect.min + egui::vec2(16.0, 6.0)],
                            egui::Stroke::new(1.3, Color32::from_rgb(170, 175, 185))
                        );
                        if coffee.clicked() {
                            self.show_about = true;
                        }
                        coffee.on_hover_text("О программе и поддержка разработчика");
                    });
                    if self.busy && button(ui, "Отмена", false, true).clicked() {
                        self.ctl.cancel.store(true, Ordering::Relaxed);
                        self.status = "Отмена…".into();
                    }
                });
            });
        #[cfg(test)]
        {
            self.top_buttons = top_buttons;
        }


        let mut open_support_from_about = false;
        if self.show_about {
            egui::Window::new("О программе — Retouch Studio")
                .collapsible(false).resizable(false).default_width(360.0)
                .open(&mut self.show_about).show(ctx, |ui| {
                    ui.vertical_centered(|ui| {
                        ui.heading(RichText::new("RETOUCH STUDIO").size(23.0).strong().color(Color32::WHITE));
                        ui.label(RichText::new("Инструмент интеллектуальной ретуши фотографий").color(Color32::from_rgb(205, 211, 220)));
                        ui.add_space(14.0);
                        if button(ui, "Поддержать разработчика", true, true).clicked() {
                            open_support_from_about = true;
                        }
                        ui.add_space(6.0);
                        ui.hyperlink_to("Связаться с разработчиком ВКонтакте", "https://vk.ru/mono2mono");
                    });
                });
        }
        if open_support_from_about {
            self.show_about = false;
            self.show_support = true;
        }

        if self.show_support {
            egui::Window::new("Поддержать Retouch Studio").collapsible(false).resizable(false).default_width(430.0)
                .open(&mut self.show_support).show(ctx, |ui| {
                    ui.visuals_mut().override_text_color = Some(Color32::from_rgb(235, 238, 242));
                    ui.vertical_centered(|ui| {
                        ui.heading(RichText::new("Поддержать разработку").color(Color32::from_rgb(255, 190, 105)));
                        ui.add_space(8.0);
                        ui.label("Программа разрабатывается и улучшается благодаря вашей поддержке.");
                        ui.label("Сделайте небольшое пожертвование на любую сумму.");
                        ui.add_space(10.0);
                        ui.label("Наведите камеру телефона на QR-код для пожертвования");
                        let qr_rows = "11111110011100111001000100001101001111111
10000010010101100010101000010100101000001
10111010111110101000000110101110001011101
10111010100111000010011010010001001011101
10111010110100010101100100101011101011101
10000010101111010100101001010100001000001
11111110101010101010101010101010101111111
00000000111100000000110110000001000000000
10111110011001101100001011110100101111100
10011001010110010101000100001001101010101
00001111101101001000110000111010110110010
10010101000110010000111010100001110011010
11010110110000110100001001110101010101110
11010101100001011010101010111010001110001
01110010111100011011001001000100110111110
01110000010101110011111010001000001001011
10011111010101001111101011100110110100110
00001101110100100101010001000001001111111
10011110111001101100110001111010110011000
11100101010011100110111111010000001010001
11001111010000011001110100101010000101101
11110001100111100011101100001001111010011
01000011100011111110000000111100110010000
01101100000110101011111010101001100010010
00011111111010001101100111101101010101111
01100100011001010001110100101101001011001
00010010101101101110011010010100110110010
11000101101000011011010110101011100001010
10100010110010010100101011101101110001110
10000000100010100010010000110011001110101
10111111001110111010111110011100111100000
10010001110001100010010100110000011101000
10100111010011101110101111111110111110100
00000000110111111001000100000101100011011
11111110001000110010101010011101101011110
10000010101100000000100100110110100010000
10111010111111100010011110011000111111100
10111010101011110100100100100010110100000
10111010101110001010101001011101011110000
10000010001101000000110000000001000010010
11111110111111001110101011100111000111100".lines().collect::<Vec<_>>();
                        let module = 6.0_f32;
                        let quiet = 4.0_f32 * module;
                        let side = 49.0_f32 * module;
                        let (r, _) = ui.allocate_exact_size(egui::vec2(side, side), egui::Sense::hover());
                        ui.painter().rect_filled(r, 0.0, Color32::WHITE);
                        for (y, row) in qr_rows.iter().enumerate() {
                            for (x, bit) in row.bytes().enumerate() {
                                if bit == b'1' {
                                    let pos = r.min + egui::vec2(quiet + x as f32 * module, quiet + y as f32 * module);
                                    ui.painter().rect_filled(egui::Rect::from_min_size(pos, egui::vec2(module, module)), 0.0, Color32::BLACK);
                                }
                            }
                        }
                        ui.add_space(8.0);
                        ui.label("Также вы можете написать мне сообщение о том, какие изменения хотели бы видеть в программе.");
                        if ui.button("Открыть страницу ВКонтакте").clicked() {
                            ui.ctx().open_url(egui::OpenUrl { url: "https://vk.ru/mono2mono".into(), new_tab: true });
                        }
                    });
                });
        }

        // Защита лица выбирается автоматически отдельно для каждого изображения.

        // Прямоугольники крестиков в ленте — только для headless-тестов.
        #[cfg_attr(not(test), allow(unused_mut, unused_variables))]
        let mut close_rects: Vec<(usize, egui::Rect)> = Vec::new();
        egui::TopBottomPanel::bottom("strip").exact_height(150.0).frame(egui::Frame::none().fill(PANEL).inner_margin(egui::Margin::symmetric(24.0, 10.0))).show(ctx, |ui| {
            if self.items.is_empty() {
                ui.centered_and_justified(|ui| ui.label(RichText::new("Фотографии появятся здесь").size(15.0).color(MUTED)));
                return;
            }
            let mut pick = None;
            let mut remove = None;
            egui::ScrollArea::horizontal().show(ui, |ui| {
                ui.horizontal(|ui| {
                    for (i, it) in self.items.iter().enumerate() {
                        let size = egui::vec2(150.0, 112.0);
                        let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
                        let p = ui.painter_at(rect);
                        p.rect_filled(rect, 8.0, BG);
                        if let Some(t) = &it.thumb {
                            let ts = t.size_vec2();
                            let k = (size.x / ts.x).min(size.y / ts.y);
                            let r = egui::Rect::from_center_size(rect.center(), ts * k);
                            p.image(t.id(), r, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), Color32::WHITE);
                        }
                        if self.sel == Some(i) {
                            p.rect_stroke(rect, 8.0, egui::Stroke::new(2.0_f32, AMBER));
                        }
                        let corner = egui::Rect::from_min_size(rect.right_top() + egui::vec2(-26.0, 4.0), egui::vec2(22.0, 22.0));
                        #[cfg(test)]
                        close_rects.push((i, corner));
                        let col = if !self.writing { BTN_ACCENT } else { BTN };
                        let close = ui.put(corner, egui::Button::new(RichText::new("×").size(17.0).strong())
                            .fill(col)
                            .stroke(egui::Stroke::new(1.0_f32, Color32::from_rgb(70, 76, 86))));
                        let over_close = close.contains_pointer();
                        if close.on_hover_text(if self.writing { "Недоступно во время сохранения" } else { "Убрать из очереди (файл останется на диске)" }).clicked() && !self.writing {
                            remove = Some(i);
                        } else if !over_close && resp.on_hover_text(it.path.display().to_string()).clicked() {
                            pick = Some(i);
                        }
                    }
                });
            });
            if let Some(i) = remove {
                self.remove(i);
            } else if let Some(i) = pick {
                if self.sel != Some(i) {
                    self.select(i);
                }
            }
        });
        #[cfg(test)]
        {
            self.close_rects = close_rects;
        }

        egui::CentralPanel::default().frame(egui::Frame::none().fill(BG)).show(ctx, |ui| {
            let (rect, resp) = ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
            let painter = ui.painter_at(rect);
            let space_pan = ui.input(|i| i.key_down(egui::Key::Space));
            if space_pan && resp.hovered() {
                ctx.set_cursor_icon(if resp.dragged() { egui::CursorIcon::Grabbing } else { egui::CursorIcon::Grab });
            }
            let canvas = rect.with_max_y((rect.bottom() - 64.0).max(rect.top() + 1.0));
            if let Some(orig) = &self.orig {
                let (iw, ih) = (self.size.0 as f32, self.size.1 as f32);
                if self.fit {
                    self.zoom = (canvas.width() / iw).min(canvas.height() / ih) * 0.98;
                    self.pan = egui::Vec2::ZERO;

                }
                let r = egui::Rect::from_center_size(canvas.center() + self.pan, egui::vec2(iw, ih) * self.zoom);
                if resp.hovered() {
                    let (sc, alt) = ui.input(|i| (i.smooth_scroll_delta.y, i.modifiers.alt));
                    if sc != 0.0 {
                        if alt && self.brush_enabled {
                            self.brush_radius = (self.brush_radius - sc * 0.08).clamp(2.0, 180.0);
                        } else {
                            self.fit = false;
                            let old = self.zoom;
                            self.zoom = (self.zoom * (1.0 + sc * 0.002)).clamp(0.05, 16.0);
                            if let Some(m) = resp.hover_pos() {
                                let c = canvas.center() + self.pan;
                                self.pan += (m - c) * (1.0 - self.zoom / old);
                            }
                        }
                    }
                }
                if space_pan && resp.dragged() {
                    // Space temporarily switches the canvas into hand/pan mode.
                    self.fit = false;
                    self.pan += ui.input(|i| i.pointer.delta());
                } else if self.brush_enabled && resp.drag_started() {
                    self.stroke_starts.push(self.manual_spots.len());
                }
                if !space_pan && self.brush_enabled && resp.dragged() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        if r.contains(pos) {
                            let spot = Spot {
                                x: ((pos.x-r.left())/r.width()*iw).clamp(0.0, iw-1.0),
                                y: ((pos.y-r.top())/r.height()*ih).clamp(0.0, ih-1.0),
                                radius: self.brush_radius,
                            };
                            let add = self.manual_spots.last().map(|p| {
                                let dx=p.x-spot.x; let dy=p.y-spot.y;
                                dx*dx+dy*dy > (self.brush_radius*0.22).powi(2)
                            }).unwrap_or(true);
                            if add {
                                self.manual_spots.push(spot);
                                self.last_change = Some(Instant::now());
                                self.show_orig = false;
                            }
                        }
                    }
                } else if !space_pan && resp.dragged() {
                    self.fit = false;
                    self.pan += ui.input(|i| i.pointer.delta());
                }
                let t = if self.show_orig { orig } else { self.res.as_ref().unwrap_or(orig) };
                ui.painter_at(canvas).image(t.id(), r, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), Color32::WHITE);
                if self.brush_enabled {
                    if let Some(pos) = resp.hover_pos() {
                        if r.contains(pos) {
                            ui.painter_at(canvas).circle_stroke(pos, self.brush_radius*self.zoom,
                                egui::Stroke::new(1.5, Color32::from_rgb(255, 220, 170)));
                        }
                    }
                }
                if self.show_mask { if let Some(mask) = &self.mask_tex { ui.painter_at(canvas).image(mask.id(), r, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), Color32::from_white_alpha((self.mask_opacity.clamp(0.0, 1.0) * 255.0) as u8)); } }
            } else {
                painter.text(rect.center() - egui::vec2(0.0, 150.0), egui::Align2::CENTER_CENTER, "Простая ретушь. Ничего лишнего.", egui::FontId::proportional(26.0), Color32::WHITE);
                painter.text(rect.center() - egui::vec2(0.0, 95.0), egui::Align2::CENTER_CENTER, "Откройте JPEG, PNG или TIFF либо перетащите файлы в окно.\nАвтоматическая ретушь убирает воспалённые пятна и сохраняет текстуру кожи.", egui::FontId::proportional(17.0), MUTED);
            }
            // status chip, bottom left
            let mut status = self.status.clone();
            if self.orig.is_some() {
                let (w, h) = self.full_size;
                status.push_str(&format!("  ·  {w}×{h} · {:.1} Мп", f64::from(w) * f64::from(h) / 1e6));
            }
            let pos = rect.left_bottom() + egui::vec2(14.0, -60.0);
            let galley = painter.layout(status, egui::FontId::proportional(14.0), Color32::from_rgb(190, 198, 210), (rect.width() - 56.0).max(1.0));
            let chip = egui::Rect::from_min_size(pos - egui::vec2(0.0, (galley.size().y - 20.0).max(0.0)), galley.size() + egui::vec2(24.0, 14.0));
            painter.rect_filled(chip, 8.0, BTN);
            painter.galley(chip.min + egui::vec2(12.0, 7.0), galley, Color32::WHITE);
            if self.busy {
                let w = rect.width().min(360.0);
                let pr = egui::Rect::from_min_size(egui::pos2(rect.center().x - w / 2.0, rect.bottom() - 14.0), egui::vec2(w, 4.0));
                painter.rect_filled(pr, 2.0, BTN);
                painter.rect_filled(egui::Rect::from_min_size(pr.min, egui::vec2(w * self.ctl.get().clamp(0.02, 1.0), 4.0)), 2.0, AMBER);
            }
        });
    }
}


fn app_icon() -> egui::IconData {
    let mut rgba = vec![0u8; 64 * 64 * 4];
    for y in 0..64 { for x in 0..64 {
        let edge = (x < 5 && y < 5 && (x as i32-5).pow(2)+(y as i32-5).pow(2)>25)
            || (x > 58 && y < 5 && (x as i32-58).pow(2)+(y as i32-5).pow(2)>25)
            || (x < 5 && y > 58 && (x as i32-5).pow(2)+(y as i32-58).pow(2)>25)
            || (x > 58 && y > 58 && (x as i32-58).pow(2)+(y as i32-58).pow(2)>25);
        if !edge { let i=(y*64+x)*4; rgba[i..i+4].copy_from_slice(&[31,35,41,255]); }
    }}
    let glyphs = [
        ["11110","10001","10001","11110","10100","10010","10001"],
        ["01111","10000","10000","01110","00001","00001","11110"]
    ];
    for (g, ox, color) in [(0usize,12usize,[230,145,35,255]),(1usize,36usize,[245,245,245,255])] {
        for (y,row) in glyphs[g].iter().enumerate() { for (x,c) in row.chars().enumerate() {
            if c=='1' { for py in 0..5 { for px in 0..4 {
                let xx=ox+x*4+px; let yy=10+y*6+py; let i=(yy*64+xx)*4;
                rgba[i..i+4].copy_from_slice(&color);
            }}}
        }}
    }
    egui::IconData { rgba, width:64, height:64 }
}

fn run_window(renderer: eframe::Renderer, started: &std::cell::Cell<bool>) -> eframe::Result<()> {
    let backend = match renderer {
        eframe::Renderer::Wgpu => "Direct3D 12",
        eframe::Renderer::Glow => "OpenGL",
    };
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_icon(app_icon())
            .with_inner_size([1360.0, 860.0])
            .with_min_inner_size([980.0, 620.0])
            .with_drag_and_drop(true)
            .with_transparent(false)
            .with_title(format!("Retouch Studio 0.8.0 — {backend}")),
        renderer,
        run_and_return: true,
        vsync: true,
        wgpu_options: eframe::egui_wgpu::WgpuConfiguration {
            supported_backends: eframe::wgpu::Backends::DX12,
            present_mode: eframe::wgpu::PresentMode::Fifo,
            ..Default::default()
        },
        ..Default::default()
    };
    eframe::run_native("Retouch Studio", opts, Box::new(|cc| {
        let app = App::new(cc);
        started.set(true);
        Ok(Box::new(app))
    }))
}

fn main() -> eframe::Result<()> {
    // OpenGL is the stable default on Windows as well: some systems initialize
    // D3D12 successfully but fail later during presentation. The OpenGL launcher
    // and the regular EXE therefore use the same tested renderer.
    let started = std::cell::Cell::new(false);
    run_window(eframe::Renderer::Glow, &started)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Экран фиксированного размера: headless-прогон egui без окна.
    fn screen() -> egui::RawInput {
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1360.0, 860.0))),
            ..Default::default()
        }
    }

    fn click(pos: egui::Pos2) -> egui::RawInput {
        let mut input = screen();
        input.events.push(egui::Event::PointerMoved(pos));
        input.events.push(egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::default(),
        });
        input.events.push(egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::default(),
        });
        input
    }

    /// Приложение без worker-потока и без файлов на диске.
    fn headless(items: usize) -> (App, egui::Context) {
        let ctx = egui::Context::default();
        style(&ctx);
        let (tx, _wx) = channel();
        let (_wtx, rx) = channel();
        let (thumbs, _tx) = channel();
        let app = App {
            tx,
            thumbs,
            rx,
            ctl: Ctl::new(),
            items: (0..items)
                .map(|i| Item {
                    path: PathBuf::from(format!("/tmp/photo_{i}.jpg")),
                    thumb: None,
                    active: Arc::new(AtomicBool::new(true)),
                })
                .collect(),
            sel: None,
            strength: 0.45,
            mask_opacity: 0.68,
            healed: false,
            protect: false,
            acne: false,
            gen: 0,
            busy: false,
            writing: false,
            last_change: None,
            orig: None,
            res: None,
            mask_tex: None,
            show_mask: false,
            size: (0, 0),
            full_size: (0, 0),
            status: "Нет выбранного файла".into(),
            show_orig: false,
            zoom: 1.0,
            pan: egui::Vec2::ZERO,
            fit: true,
            brush_enabled: false,
            show_support: false,
            show_about: false,
            brush_radius: 18.0,
            manual_spots: Vec::new(),
            stroke_starts: Vec::new(),
            cur: None,
            close_rects: Vec::new(),
            top_buttons: Vec::new(),
        };
        (app, ctx)
    }

    #[test]
    fn selecting_a_new_photo_clears_the_previous_mask_overlay() {
        let (mut app, _ctx) = headless(2);
        app.sel = Some(0);
        app.show_mask = true;
        app.size = (640, 480);
        app.full_size = (1280, 960);

        app.reset_view();

        assert!(!app.show_mask, "старую красную маску нельзя показывать на новом фото");
        assert_eq!(app.size, (0, 0), "размер старой маски должен сбрасываться");
        assert_eq!(app.full_size, (0, 0), "размер старого кадра должен сбрасываться");
    }

    #[test]
    fn original_button_lives_in_top_panel() {
        let (mut app, ctx) = headless(0);
        ctx.run(screen(), |ctx| {
            app.ui(ctx);
        });
        let names: Vec<&str> = app.top_buttons.iter().map(|(n, _)| n.as_str()).collect();
        assert!(names.contains(&"До/После"), "кнопка До/После должна быть в верхней панели: {names:?}");
    }

    #[test]
    fn cross_button_removes_file_from_strip() {
        let (mut app, ctx) = headless(3);
        ctx.run(screen(), |ctx| {
            app.ui(ctx);
        });
        assert_eq!(app.close_rects.len(), 3, "у каждой миниатюры должен быть крестик");
        let target = app.close_rects[1].1.center();
        ctx.run(click(target), |ctx| {
            app.ui(ctx);
        });
        assert_eq!(app.items.len(), 2, "крестик должен убирать фото из очереди");
        assert_eq!(app.items[1].path, PathBuf::from("/tmp/photo_2.jpg"));
    }

    #[test]
    fn removing_selected_file_keeps_selection_valid() {
        let (mut app, _ctx) = headless(3);
        app.sel = Some(1);
        app.remove(1);
        assert_eq!(app.items.len(), 2);
        let sel = app.sel.expect("после удаления выбранного фото должно остаться выделение");
        assert!(sel < app.items.len(), "выделение должно указывать на существующий файл");
    }

    #[test]
    fn removing_last_file_clears_selection() {
        let (mut app, _ctx) = headless(1);
        app.sel = Some(0);
        app.remove(0);
        assert!(app.items.is_empty());
        assert_eq!(app.sel, None, "если файлов не осталось, выделение должно сброситься");
    }

    #[test]
    fn removing_earlier_file_keeps_selection() {
        let (mut app, _ctx) = headless(3);
        app.sel = Some(2);
        app.remove(0);
        assert_eq!(app.items.len(), 2);
        assert_eq!(app.sel, Some(1), "выделение должно переехать на прежний следующий файл");
    }
}
