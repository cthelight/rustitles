use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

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

pub struct Engine {
    config: EngineConfig,
    backend: tesseract::TesseractBackend,
}

impl Engine {
    pub fn new(config: EngineConfig) -> anyhow::Result<Self> {
        let backend =
            tesseract::TesseractBackend::new(&config.language, config.tessdata.as_deref())?;
        Ok(Self { config, backend })
    }

    /// Runs OCR for all requests in parallel. Returns outcomes in input order.
    pub fn recognize(&mut self, requests: &[OcrRequest]) -> anyhow::Result<Vec<OcrOutcome>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }

        let jobs: Vec<Arc<OcrRequest>> = requests
            .iter()
            .map(|r| {
                Arc::new(OcrRequest {
                    data: r.data.clone(),
                    width: r.width,
                    height: r.height,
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
                s.spawn(move || loop {
                    let Some(pos) = queue.lock().unwrap().pop_front() else {
                        break;
                    };
                    let job = jobs[pos].clone();
                    let (text, conf) = backend.recognize(&job.data, job.width, job.height);
                    out.lock().unwrap()[pos] = Some((text, conf));
                });
            }
        });

        let out = out.lock().unwrap();
        Ok(out
            .iter()
            .map(|slot| {
                let (text, confidence) = slot.clone().unwrap_or_default();
                OcrOutcome { text, confidence }
            })
            .collect())
    }
}
