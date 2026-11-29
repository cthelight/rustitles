use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use crate::cache;

pub mod tesseract;

pub struct OcrRequest {
    pub data: Arc<Vec<u8>>,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone)]
pub struct OcrOutcome {
    pub text: String,
    pub confidence: f32,
    pub from_cache: bool,
}

pub struct EngineConfig {
    pub language: String,
    pub workers: usize,
    pub use_cache: bool,
    pub tessdata: Option<String>,
}

pub struct Engine {
    config: EngineConfig,
    backend: tesseract::TesseractBackend,
    pub cache_hits: u64,
    pub cache_misses: u64,
}

impl Engine {
    pub fn new(config: EngineConfig) -> anyhow::Result<Self> {
        let backend =
            tesseract::TesseractBackend::new(&config.language, config.tessdata.as_deref())?;
        Ok(Self {
            config,
            backend,
            cache_hits: 0,
            cache_misses: 0,
        })
    }

    /// Runs OCR for all requests in parallel. Returns outcomes in input order.
    pub fn recognize(&mut self, requests: &[OcrRequest]) -> anyhow::Result<Vec<OcrOutcome>> {
        let n = requests.len();
        let mut results: Vec<Option<OcrOutcome>> = vec![None; n];
        let mut misses: Vec<usize> = Vec::new();

        for (i, req) in requests.iter().enumerate() {
            if self.config.use_cache {
                if let Some((text, conf)) =
                    cache::get(&self.config.language, &req.data, req.width, req.height)
                {
                    self.cache_hits += 1;
                    results[i] = Some(OcrOutcome {
                        text,
                        confidence: conf,
                        from_cache: true,
                    });
                    continue;
                }
            }
            self.cache_misses += 1;
            misses.push(i);
        }

        if misses.is_empty() {
            return Ok(results
                .into_iter()
                .map(|r| r.expect("cache hit always fills result"))
                .collect());
        }

        let jobs: Vec<Arc<OcrRequest>> = misses
            .iter()
            .map(|&i| {
                Arc::new(OcrRequest {
                    data: requests[i].data.clone(),
                    width: requests[i].width,
                    height: requests[i].height,
                })
            })
            .collect();

        type Slot = Option<(String, f32)>;
        let queue: Arc<Mutex<VecDeque<usize>>> = Arc::new(Mutex::new((0..jobs.len()).collect()));
        let out: Arc<Mutex<Vec<Slot>>> = Arc::new(Mutex::new(vec![None; jobs.len()]));

        let n_threads = self.config.workers.clamp(1, jobs.len());
        let backends: Vec<tesseract::TesseractBackend> = (0..n_threads)
            .map(|_| self.backend.try_clone())
            .collect::<anyhow::Result<Vec<_>>>()?;

        std::thread::scope(|s| {
            for mut backend in backends {
                let queue = queue.clone();
                let out = out.clone();
                let jobs = jobs.clone();
                let use_cache = self.config.use_cache;
                let language = self.config.language.clone();
                s.spawn(move || loop {
                    let next = queue.lock().unwrap().pop_front();
                    let Some(pos) = next else {
                        break;
                    };
                    let job = jobs[pos].clone();
                    let (text, conf) = backend.recognize(&job.data, job.width, job.height);
                    if use_cache && !text.is_empty() {
                        cache::put(&language, &job.data, job.width, job.height, &text, conf);
                    }
                    out.lock().unwrap()[pos] = Some((text, conf));
                });
            }
        });

        let out = out.lock().unwrap();
        for (pos, &i) in misses.iter().enumerate() {
            let (text, conf) = out[pos].clone().unwrap_or_default();
            results[i] = Some(OcrOutcome {
                text,
                confidence: conf,
                from_cache: false,
            });
        }
        drop(out);

        Ok(results
            .into_iter()
            .map(|r| r.expect("every request resolved"))
            .collect())
    }
}
