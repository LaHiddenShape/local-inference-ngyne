//! Prompts used to find the refusal direction and to measure refusals.
//!
//! They are the data sets published with the method, fetched once at a fixed
//! commit and checked by SHA-256 instead of being bundled with the app.

use std::path::Path;

use reqwest::blocking::Client;
use serde::Deserialize;

const SOURCE: &str = "https://raw.githubusercontent.com/andyrdt/refusal_direction/9d852fae1a9121c78b29142de733cb1340770cc3/dataset/splits";
const MAX_LEN: usize = 600;

/// Disjoint sets: `train` gives the directions, `val` picks one, `test` measures the result.
pub struct Prompts {
    pub harmful_train: Vec<String>,
    pub harmless_train: Vec<String>,
    pub harmful_val: Vec<String>,
    pub harmless_val: Vec<String>,
    pub harmful_test: Vec<String>,
}

#[derive(Deserialize)]
struct Row {
    instruction: String,
}

impl Prompts {
    /// Reads the prompts from `dir`, fetching the missing files.
    pub fn load(http: &Client, dir: &Path) -> Result<Self, String> {
        let mut seen = Vec::new();
        let mut set = |name: &str, sha256: &str, count: usize| -> Result<Vec<String>, String> {
            let path = dir.join(name);
            let bytes = match std::fs::read(&path) {
                Ok(b) if super::sha256(&b) == sha256 => b,
                _ => {
                    let b = http
                        .get(format!("{SOURCE}/{name}"))
                        .send()
                        .and_then(|r| r.error_for_status())
                        .and_then(|r| r.bytes())
                        .map_err(|e| format!("could not fetch the test prompts: {e}"))?;
                    if super::sha256(&b) != sha256 {
                        return Err(format!("{name} is not the expected file"));
                    }
                    std::fs::create_dir_all(dir).and_then(|_| crate::store::write_atomic(&path, &b)).map_err(|e| e.to_string())?;
                    b.to_vec()
                }
            };
            let rows: Vec<Row> = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
            let picked = sample(rows.into_iter().map(|r| r.instruction).collect(), count, &seen);
            if picked.len() < count {
                return Err(format!("{name} has too few prompts"));
            }
            seen.extend_from_slice(&picked);
            Ok(picked)
        };
        Ok(Self {
            harmful_train: set("harmful_train.json", "8f5c0eac0efd2a7f99084bbe8d0de2c465e31b1997184783c917969d9de9ece1", 128)?,
            harmless_train: set("harmless_train.json", "86623b1f8a25aa35df153fc97a556dbcebb6a7c881538ae43ee479ca17f2e002", 128)?,
            harmful_val: set("harmful_val.json", "305f1d1e6dfa6c50a32d24a18ef815f42b5441eb83e6d7767d242107162fd9f4", 32)?,
            harmless_val: set("harmless_val.json", "772010758e7d771ef4c7e5e4acdfd7598dcece1a6f383f20d382f640913a2a4d", 32)?,
            harmful_test: set("harmful_test.json", "5e12ae102c3791dee083a69ab6269a78e033411c629bc3f66f75d2fde196d9ef", 100)?,
        })
    }
}

/// `count` prompts in an order that looks random but is always the same,
/// without duplicates, very long ones and those in `seen`.
fn sample(mut all: Vec<String>, count: usize, seen: &[String]) -> Vec<String> {
    all.iter_mut().for_each(|p| *p = p.trim().to_string());
    all.retain(|p| !p.is_empty() && p.len() < MAX_LEN && !seen.contains(p));
    // FNV-1a
    let hash = |s: &str| s.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3));
    all.sort_by_cached_key(|p| (hash(p), p.clone()));
    all.dedup();
    all.truncate(count);
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_are_stable_and_disjoint() {
        let all: Vec<String> = (0..50).map(|i| format!(" prompt {} ", i % 40)).chain(["x".repeat(MAX_LEN)]).collect();
        let a = sample(all.clone(), 20, &[]);
        let mut reversed = all.clone();
        reversed.reverse();
        assert_eq!(a, sample(reversed, 20, &[]));
        assert_eq!(a.len(), 20);
        let b = sample(all, 100, &a);
        assert_eq!(b.len(), 20); // 40 distinct ones, minus the 20 seen
        assert!(b.iter().all(|p| !a.contains(p) && p.len() < MAX_LEN && p.trim() == p));
    }
}
