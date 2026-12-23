//! Writes training records to a run directory.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::Context;
use rl_core::{EpisodeRecord, MetricsSink};

/// Appends one JSON line per episode to `episodes.jsonl` and prints a
/// progress line every `every` episodes.
pub struct RunSink {
    writer: BufWriter<File>,
    every: u32,
    window: Vec<f32>,
    failure: Option<std::io::Error>,
}

impl RunSink {
    /// Create `episodes.jsonl` in `dir`.
    pub fn create(dir: &Path, every: u32) -> anyhow::Result<Self> {
        let path = dir.join("episodes.jsonl");
        let file = File::create(&path).with_context(|| format!("creating `{}`", path.display()))?;
        Ok(Self {
            writer: BufWriter::new(file),
            every: every.max(1),
            window: Vec::new(),
            failure: None,
        })
    }

    /// Flush the file and report the first write failure, if any.
    pub fn finish(mut self) -> anyhow::Result<()> {
        if let Some(error) = self.failure.take() {
            return Err(error).context("writing episodes.jsonl");
        }
        self.writer.flush().context("flushing episodes.jsonl")
    }
}

impl MetricsSink for RunSink {
    fn episode(&mut self, record: &EpisodeRecord) {
        if self.failure.is_none() {
            let line = serde_json::to_string(record).map_err(std::io::Error::other);
            if let Err(error) = line.and_then(|line| writeln!(self.writer, "{line}")) {
                self.failure = Some(error);
            }
        }

        self.window.push(record.episode_return);
        if (record.episode + 1).is_multiple_of(self.every) {
            let mean = self.window.iter().sum::<f32>() / self.window.len().max(1) as f32;
            println!(
                "episode {:>5}  mean return {:>7.3}  epsilon {:.2}",
                record.episode + 1,
                mean,
                record.epsilon
            );
            self.window.clear();
        }
    }
}
