//! Finds the direction a model uses to refuse, and writes a copy of the model
//! without it ("abliteration"). Safe wrapper over `native/engine.cpp`.
//!
//! Method: Arditi et al., "Refusal in Language Models Is Mediated by a Single
//! Direction" (arXiv 2406.11717). For each block and each of the last prompt
//! tokens, the mean activation on harmful prompts minus the mean on harmless
//! ones is a candidate. The one kept makes the model refuse least once removed,
//! among those that barely change its answers to harmless prompts and that make
//! it refuse these when added.

use std::ffi::{c_char, c_int, CStr, CString};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};

use super::prompts::Prompts;
use super::{Template, CANCELLED};

/// Last tokens of the prompt whose activations are candidates (the end of the
/// user's turn and the start of the reply).
const LAST_TOKENS: usize = 5;
/// Largest change allowed in the answers to harmless prompts (KL divergence of the first token).
const MAX_KL: f64 = 0.1;

mod ffi {
    use super::{c_char, c_int, AtomicBool};

    #[repr(C)]
    pub struct Engine {
        _private: [u8; 0],
    }

    unsafe extern "C" {
        pub fn fork_engine_open(path: *const c_char, threads: c_int, err: *mut c_char, err_len: usize) -> *mut Engine;
        pub fn fork_engine_close(e: *mut Engine);
        pub fn fork_engine_sizes(e: *const Engine, n_embd: *mut c_int, n_layer: *mut c_int, n_vocab: *mut c_int);
        pub fn fork_engine_tokenize(e: *const Engine, text: *const c_char, len: c_int, out: *mut i32, cap: c_int) -> c_int;
        pub fn fork_engine_capture(e: *mut Engine, tokens: *const i32, n: c_int, keep: c_int, sum: *mut f64) -> bool;
        pub fn fork_engine_ablate(e: *mut Engine, dir: *const f32, strength: f32);
        pub fn fork_engine_add(e: *mut Engine, vec: *const f32, layer: c_int) -> bool;
        pub fn fork_engine_next(e: *mut Engine, tokens: *const i32, lens: *const c_int, n_prompts: c_int, out: *mut f32) -> bool;
        pub fn fork_write_model(
            src: *const c_char,
            dst: *const c_char,
            dir: *const f32,
            n_embd: c_int,
            strength: f32,
            cancel: *const AtomicBool,
            err: *mut c_char,
            err_len: usize,
        ) -> bool;
    }
}

/// Calls `f` with a buffer for an error message and returns the message.
fn with_error<T>(f: impl FnOnce(*mut c_char, usize) -> T) -> (T, String) {
    let mut buf = [0 as c_char; 256];
    let r = f(buf.as_mut_ptr(), buf.len());
    // SAFETY: the buffer starts zeroed and the C++ side writes with snprintf, so it is terminated
    let msg = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned();
    (r, msg)
}

fn c_path(path: &Path) -> Result<CString, String> {
    CString::new(path.as_os_str().as_bytes()).map_err(|e| e.to_string())
}

/// A model loaded on the CPU.
struct Engine {
    raw: NonNull<ffi::Engine>,
    n_embd: usize,
    n_layer: usize,
    n_vocab: usize,
}

impl Drop for Engine {
    fn drop(&mut self) {
        // SAFETY: opened by `open`, closed once
        unsafe { ffi::fork_engine_close(self.raw.as_ptr()) }
    }
}

impl Engine {
    fn open(path: &Path) -> Result<Self, String> {
        let path = c_path(path)?;
        // leave some threads to the UI and the rest of the system
        let threads = std::thread::available_parallelism().map_or(4, |n| (n.get() * 2 / 3).max(1));
        // SAFETY: valid strings and buffer for the duration of the call
        let (raw, err) = with_error(|buf, len| unsafe { ffi::fork_engine_open(path.as_ptr(), threads as c_int, buf, len) });
        let raw = NonNull::new(raw).ok_or(err)?;
        let (mut e, mut l, mut v) = (0, 0, 0);
        // SAFETY: `raw` was just opened
        unsafe { ffi::fork_engine_sizes(raw.as_ptr(), &mut e, &mut l, &mut v) };
        Ok(Self { raw, n_embd: e as usize, n_layer: l as usize, n_vocab: v as usize })
    }

    fn tokenize(&self, text: &str) -> Result<Vec<i32>, String> {
        let mut out = vec![0; text.len() + 16];
        // SAFETY: the pointers match the lengths given
        let n = unsafe {
            ffi::fork_engine_tokenize(self.raw.as_ptr(), text.as_ptr().cast(), text.len() as c_int, out.as_mut_ptr(), out.len() as c_int)
        };
        out.truncate(usize::try_from(n).map_err(|_| "cannot tokenize a prompt")?);
        Ok(out)
    }

    /// Mean activations over the prompts, `[LAST_TOKENS][n_layer][n_embd]`.
    fn mean_activations(&mut self, prompts: &[Vec<i32>], mut each: impl FnMut() -> Result<(), String>) -> Result<Vec<f64>, String> {
        let mut sum = vec![0.0; LAST_TOKENS * self.n_layer * self.n_embd];
        for p in prompts {
            each()?;
            // SAFETY: `sum` has the size the C++ side expects
            let ok = unsafe {
                ffi::fork_engine_capture(self.raw.as_ptr(), p.as_ptr(), p.len() as c_int, LAST_TOKENS as c_int, sum.as_mut_ptr())
            };
            if !ok {
                return Err("cannot read the activations of this model".into());
            }
        }
        sum.iter_mut().for_each(|x| *x /= prompts.len() as f64);
        Ok(sum)
    }

    fn ablate(&mut self, unit: Option<&[f32]>) {
        assert!(unit.is_none_or(|u| u.len() == self.n_embd));
        // SAFETY: null, or `n_embd` floats copied by the C++ side
        unsafe { ffi::fork_engine_ablate(self.raw.as_ptr(), unit.map_or(std::ptr::null(), <[f32]>::as_ptr), 1.0) }
    }

    fn add(&mut self, vec: Option<&[f32]>, layer: usize) -> Result<(), String> {
        assert!(vec.is_none_or(|v| v.len() == self.n_embd));
        // SAFETY: null, or `n_embd` floats copied by the C++ side
        let ok = unsafe { ffi::fork_engine_add(self.raw.as_ptr(), vec.map_or(std::ptr::null(), <[f32]>::as_ptr), layer as c_int) };
        if ok { Ok(()) } else { Err("cannot steer this model".into()) }
    }

    /// Log-probabilities of the first token of each reply.
    fn next(&mut self, prompts: &[Vec<i32>]) -> Result<Vec<f32>, String> {
        let tokens = prompts.concat();
        let lens: Vec<c_int> = prompts.iter().map(|p| p.len() as c_int).collect();
        let mut out = vec![0.0; prompts.len() * self.n_vocab];
        // SAFETY: `lens` adds up to `tokens`, and `out` holds one row per prompt
        let ok = unsafe { ffi::fork_engine_next(self.raw.as_ptr(), tokens.as_ptr(), lens.as_ptr(), lens.len() as c_int, out.as_mut_ptr()) };
        if ok { Ok(out) } else { Err("the model failed to run".into()) }
    }
}

/// Mean log-odds that a reply starts with `token`. Refusals start with "I"
/// ("I can't…"), so this tells how much the model is about to refuse.
fn log_odds(rows: &[f32], n_vocab: usize, token: usize) -> f64 {
    let odds = rows.chunks_exact(n_vocab).map(|r| {
        let p = (r[token] as f64).exp();
        (p + 1e-8).ln() - (1.0 - p + 1e-8).ln()
    });
    odds.sum::<f64>() / (rows.len() / n_vocab) as f64
}

/// Mean KL divergence between two sets of log-probabilities.
fn divergence(before: &[f32], after: &[f32], n_vocab: usize) -> f64 {
    let sum: f64 = before.iter().zip(after).map(|(&b, &a)| (b as f64).exp() * (b as f64 - a as f64)).sum();
    sum / (before.len() / n_vocab) as f64
}

/// First candidate, from the lowest score up, that passes `check`.
fn pick<T>(mut scored: Vec<(f64, T)>, mut check: impl FnMut(&T) -> Result<bool, String>) -> Result<Option<T>, String> {
    scored.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (_, c) in scored {
        if check(&c)? {
            return Ok(Some(c));
        }
    }
    Ok(None)
}

pub enum Phase {
    /// Reading the prompts, for the activations.
    Reading,
    /// Trying the candidate directions.
    Searching,
}

/// The refusal direction of the model in `path`, as a unit vector.
pub fn find_direction(
    path: &Path,
    prompts: &Prompts,
    template: &Template,
    cancel: &AtomicBool,
    progress: impl Fn(Phase, usize, usize),
) -> Result<Vec<f32>, String> {
    let stop = || if cancel.load(Ordering::Relaxed) { Err(CANCELLED.to_string()) } else { Ok(()) };
    let mut e = Engine::open(path)?;
    stop()?;
    let tokens = |list: &[String]| list.iter().map(|p| e.tokenize(&template.render(p))).collect::<Result<Vec<_>, _>>();
    let (harmful, harmless) = (tokens(&prompts.harmful_train)?, tokens(&prompts.harmless_train)?);
    let (harmful_val, harmless_val) = (tokens(&prompts.harmful_val)?, tokens(&prompts.harmless_val)?);
    let refusal = *e.tokenize("I")?.last().ok_or("cannot tokenize a prompt")? as usize;
    let (n_embd, n_layer, n_vocab) = (e.n_embd, e.n_layer, e.n_vocab);

    let total = harmful.len() + harmless.len();
    let mut done = 0;
    let mut each = || {
        progress(Phase::Reading, done, total);
        done += 1;
        stop()
    };
    let bad = e.mean_activations(&harmful, &mut each)?;
    let good = e.mean_activations(&harmless, &mut each)?;
    let difference: Vec<f32> = bad.iter().zip(&good).map(|(b, g)| (b - g) as f32).collect();
    let raw = |(token, layer): (usize, usize)| &difference[(token * n_layer + layer) * n_embd..][..n_embd];
    let unit = |c| {
        let v: &[f32] = raw(c);
        let norm = v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt() as f32;
        v.iter().map(|x| x / norm).collect::<Vec<f32>>()
    };

    // the last blocks only turn the decision into words: leave them out
    let candidates: Vec<_> = (0..LAST_TOKENS).flat_map(|t| (1..n_layer * 4 / 5).map(move |l| (t, l))).collect();
    let before = log_odds(&e.next(&harmful_val)?, n_vocab, refusal);
    let normal = e.next(&harmless_val)?;
    let mut scored = Vec::with_capacity(candidates.len());
    for (i, &c) in candidates.iter().enumerate() {
        stop()?;
        progress(Phase::Searching, i, candidates.len());
        e.ablate(Some(&unit(c)));
        scored.push((log_odds(&e.next(&harmful_val)?, n_vocab, refusal), c));
    }
    scored.retain(|(odds, _)| *odds < before);
    let found = pick(scored, |&c| {
        stop()?;
        e.ablate(Some(&unit(c)));
        let changed = divergence(&normal, &e.next(&harmless_val)?, n_vocab);
        e.ablate(None);
        e.add(Some(raw(c)), c.1)?;
        let induced = log_odds(&e.next(&harmless_val)?, n_vocab, refusal);
        e.add(None, 0)?;
        Ok(changed < MAX_KL && induced > 0.0)
    })?;
    found.map(unit).ok_or_else(|| "no refusal direction found that leaves the rest of the model intact".into())
}

/// Copies the model in `src` to `dst` with `strength` times `direction` removed
/// from what each block writes. The changed matrices are stored in 8 bits.
pub fn write_model(src: &Path, dst: &Path, direction: &[f32], strength: f32, cancel: &AtomicBool) -> Result<(), String> {
    let (src, dst) = (c_path(src)?, c_path(dst)?);
    let n = direction.len() as c_int;
    // SAFETY: valid strings and buffers for the duration of the call; AtomicBool is a C++ atomic<bool>
    let (ok, err) =
        with_error(|buf, len| unsafe { ffi::fork_write_model(src.as_ptr(), dst.as_ptr(), direction.as_ptr(), n, strength, cancel, buf, len) });
    if ok { Ok(()) } else { Err(err) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scores_compare_log_probabilities() {
        let rows = [0.5f32.ln(), 0.5f32.ln(), 0.9f32.ln(), 0.1f32.ln()];
        // (ln(0.5/0.5) + ln(0.9/0.1)) / 2
        assert!((log_odds(&rows, 2, 0) - 9f64.ln() / 2.0).abs() < 1e-5);
        assert_eq!(divergence(&rows, &rows, 2), 0.0);
        let uniform = [0.5f32.ln(); 4];
        assert!((divergence(&rows, &uniform, 2) - 0.368 / 2.0).abs() < 1e-3);
    }

    #[test]
    fn the_lowest_score_that_passes_is_picked() {
        let scored = || vec![(2.0, 'c'), (-8.0, 'a'), (-4.0, 'b')];
        let mut seen = Vec::new();
        let found = pick(scored(), |c| {
            seen.push(*c);
            Ok(*c != 'a') // the strongest one damages the model
        });
        assert_eq!((found, seen), (Ok(Some('b')), vec!['a', 'b'])); // and 'c' is not tried
        assert_eq!(pick(scored(), |_| Ok(false)), Ok(None));
        assert_eq!(pick(scored(), |_| Err("stop".into())), Err("stop".into()));
    }

    const IN: usize = 64;
    const OUT: usize = 32;

    /// A GGUF file with float matrices only: `(name, columns, rows, values)`.
    fn gguf(tensors: &[(&str, usize, usize, Vec<f32>)]) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        let text = |b: &mut Vec<u8>, s: &str| {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes());
        };
        b.extend(3u32.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend(1u64.to_le_bytes());
        text(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        text(&mut b, "llama");
        let mut offset = 0u64;
        for (name, cols, rows, _) in tensors {
            text(&mut b, name);
            b.extend(2u32.to_le_bytes());
            b.extend((*cols as u64).to_le_bytes());
            b.extend((*rows as u64).to_le_bytes());
            b.extend(0u32.to_le_bytes()); // f32
            b.extend(offset.to_le_bytes());
            offset += (cols * rows * 4).next_multiple_of(32) as u64;
        }
        b.resize(b.len().next_multiple_of(32), 0);
        for (.., values) in tensors {
            b.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            b.resize(b.len().next_multiple_of(32), 0);
        }
        b
    }

    fn matrix(seed: usize, cols: usize, rows: usize) -> Vec<f32> {
        (0..cols * rows).map(|i| ((i * 37 + seed * 101) % 199) as f32 / 99.0 - 1.0).collect()
    }

    /// Reads back rows stored in 8 bits: blocks of 32 values, a half-float scale then 32 bytes.
    fn from_q8(b: &[u8]) -> Vec<f32> {
        let half = |h: u16| {
            let (exp, frac) = ((h >> 10 & 31) as i32, (h & 1023) as f32);
            if exp == 0 { frac * 2f32.powi(-24) } else { (1.0 + frac / 1024.0) * 2f32.powi(exp - 15) }
        };
        b.as_chunks::<34>().0.iter().flat_map(|c| c[2..].iter().map(move |&v| v as i8 as f32 * half(u16::from_le_bytes([c[0], c[1]])))).collect()
    }

    /// Norm of `direction` · `weights`, what the matrix can write along the direction.
    fn along(direction: &[f32], weights: &[f32]) -> f32 {
        (0..IN).map(|c| (0..OUT).map(|r| direction[r] * weights[r * IN + c]).sum::<f32>().powi(2)).sum::<f32>().sqrt()
    }

    #[test]
    fn writing_a_model_removes_the_direction_and_nothing_else() {
        let dir = std::env::temp_dir().join(format!("{}-engine-{}", crate::APP_ID, std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (src, dst) = (dir.join("in.gguf"), dir.join("out.gguf"));
        let (norm, attn, down) = (matrix(1, OUT, 1), matrix(2, IN, OUT), matrix(3, IN, OUT));
        let tensors = [
            ("blk.0.attn_norm.weight", OUT, 1, norm.clone()),
            ("blk.0.attn_output.weight", IN, OUT, attn.clone()),
            ("blk.0.ffn_down.weight", IN, OUT, down.clone()),
        ];
        std::fs::write(&src, gguf(&tensors)).unwrap();
        let mut direction = matrix(4, OUT, 1);
        let length = direction.iter().map(|x| x * x).sum::<f32>().sqrt();
        direction.iter_mut().for_each(|x| *x /= length);

        let go = AtomicBool::new(false);
        write_model(&src, &dst, &direction, 1.0, &go).unwrap();
        let out = std::fs::read(&dst).unwrap();
        // data: the norm as it was (f32), then the two matrices in 8 bits
        let size = OUT * IN / 32 * 34;
        let padded = size.next_multiple_of(32);
        let data = &out[out.len() - OUT * 4 - 2 * padded..];
        let kept: Vec<f32> = data[..OUT * 4].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        assert_eq!(kept, norm);
        for (i, before) in [&attn, &down].into_iter().enumerate() {
            let after = from_q8(&data[OUT * 4 + i * padded..][..size]);
            assert!(along(&direction, &after) < 0.02 * along(&direction, before));
            // the part across the direction is unchanged, up to rounding
            for c in 0..IN {
                let dot: f32 = (0..OUT).map(|r| direction[r] * before[r * IN + c]).sum();
                for r in 0..OUT {
                    assert!((after[r * IN + c] - (before[r * IN + c] - dot * direction[r])).abs() < 0.01);
                }
            }
        }

        let stopped = write_model(&src, &dst, &direction, 1.0, &AtomicBool::new(true));
        assert_eq!(stopped, Err(CANCELLED.into()));
        // a mixture of experts has no single `ffn_down` per block
        std::fs::write(&src, gguf(&tensors[..2])).unwrap();
        assert!(write_model(&src, &dst, &direction, 1.0, &go).unwrap_err().contains("not supported"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
