use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
struct Cached {
    text: String,
    confidence: f32,
}

pub fn cache_dir() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))?;
    Some(base.join("rustitles"))
}

fn key_for(language: &str, data: &[u8], width: u32, height: u32) -> String {
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(language.as_bytes());
    hasher.update(&width.to_le_bytes());
    hasher.update(&height.to_le_bytes());
    hasher.update(b"psm76-v1");
    hasher.update(data);
    format!("{:08x}", hasher.finalize())
}

pub fn get(language: &str, data: &[u8], width: u32, height: u32) -> Option<(String, f32)> {
    let dir = cache_dir()?;
    let path = dir.join(key_for(language, data, width, height));
    let s = std::fs::read_to_string(&path).ok()?;
    let v: Cached = serde_json::from_str(&s).ok()?;
    Some((v.text, v.confidence))
}

pub fn put(language: &str, data: &[u8], width: u32, height: u32, text: &str, confidence: f32) {
    let Some(dir) = cache_dir() else {
        return;
    };
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let v = Cached {
        text: text.to_string(),
        confidence,
    };
    let Ok(s) = serde_json::to_string(&v) else {
        return;
    };
    let path = dir.join(key_for(language, data, width, height));
    let _ = std::fs::write(&path, s);
}

/// Removes all cached entries. Returns number of files removed.
pub fn clear() -> u64 {
    let Some(dir) = cache_dir() else {
        return 0;
    };
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return 0;
    };
    let mut count = 0;
    for e in entries.flatten() {
        if e.path().extension().is_some_and(|x| x == "json")
            && std::fs::remove_file(e.path()).is_ok()
        {
            count += 1;
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_is_stable() {
        let a = key_for("eng", b"hello", 10, 20);
        let b = key_for("eng", b"hello", 10, 20);
        let c = key_for("eng", b"hello!", 10, 20);
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn get_missing_returns_none() {
        assert!(get("eng", b"nonexistent-key-data", 1, 1).is_none());
    }
}
