use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use anyhow::{anyhow, Result};

pub mod tesseract;

pub struct OcrRequest {
    pub data: Arc<Vec<u8>>,
    pub width: u32,
    pub height: u32,
}

pub struct OcrOutcome {
    pub text: String,
    pub confidence: f32,
}

pub struct EngineConfig {
    pub language: String,
    pub workers: usize,
    pub tessdata: Option<String>,
}

struct Job {
    req: OcrRequest,
    done: Sender<(String, f32)>,
}

/// A batch of submitted OCR jobs. Results are retrieved with `Engine::collect`.
///
/// `submit` is non-blocking: the main thread can keep rendering the next
/// batch while workers process this one.
pub struct Batch {
    rxes: Vec<Receiver<(String, f32)>>,
}

/// Pool of persistent Tesseract workers. Each worker owns its own engine
/// (initialized exactly once) and pulls jobs off a shared channel, so no
/// re-initialization happens between batches.
pub struct Engine {
    #[allow(dead_code)]
    config: EngineConfig,
    pool_tx: Option<Sender<Job>>,
    workers: Vec<JoinHandle<()>>,
}

impl Engine {
    pub fn new(config: EngineConfig) -> Result<Self> {
        let prototype =
            tesseract::TesseractBackend::new(&config.language, config.tessdata.as_deref())?;
        let n_workers = config.workers.clamp(1, 64);
        let (pool_tx, pool_rx) = channel();
        let shared_rx = Arc::new(Mutex::new(pool_rx));
        let mut workers = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let backend = prototype.try_clone()?;
            let shared_rx = shared_rx.clone();
            workers.push(thread::spawn(move || worker_loop(shared_rx, backend)));
        }
        Ok(Self {
            config,
            pool_tx: Some(pool_tx),
            workers,
        })
    }

    /// Submit a batch of OCR jobs without waiting for recognition.
    pub fn submit(&self, requests: &[OcrRequest]) -> Result<Batch> {
        if requests.is_empty() {
            return Ok(Batch { rxes: Vec::new() });
        }
        let pool_tx = self
            .pool_tx
            .as_ref()
            .ok_or_else(|| anyhow!("ocr engine is shutting down"))?;
        let mut rxes = Vec::with_capacity(requests.len());
        for req in requests {
            let (done, rx) = channel();
            pool_tx
                .send(Job {
                    req: OcrRequest {
                        data: req.data.clone(),
                        width: req.width,
                        height: req.height,
                    },
                    done,
                })
                .map_err(|_| anyhow!("ocr worker pool is gone"))?;
            rxes.push(rx);
        }
        Ok(Batch { rxes })
    }

    /// Block until every job in the batch has been recognized.
    /// Returns outcomes in submission order.
    pub fn collect(&self, batch: Batch) -> Result<Vec<OcrOutcome>> {
        batch
            .rxes
            .into_iter()
            .map(|rx| {
                rx.recv()
                    .map(|(text, confidence)| OcrOutcome { text, confidence })
                    .map_err(|_| anyhow!("ocr worker exited unexpectedly"))
            })
            .collect()
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // Dropping the pool sender makes every worker's recv() fail, which
        // ends its loop; then join so no worker outlives the engine.
        self.pool_tx = None;
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

fn worker_loop(rx: Arc<Mutex<Receiver<Job>>>, mut backend: tesseract::TesseractBackend) {
    loop {
        // The mutex is only held across the blocking recv (not the whole
        // job), so workers hand off to each other with negligible contention.
        let job = match rx
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .recv()
        {
            Ok(job) => job,
            Err(_) => break,
        };
        // A panic in one job must not kill the worker (and thus the batch).
        let recognized = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            backend.recognize(&job.req.data, job.req.width, job.req.height)
        }));
        let (text, confidence) = match recognized {
            Ok(result) => result,
            Err(_) => (String::new(), 0.0),
        };
        let _ = job.done.send((text, confidence));
    }
}
