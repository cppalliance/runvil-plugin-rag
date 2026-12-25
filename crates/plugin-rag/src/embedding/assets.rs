//! Immutable cache entries. The model always opens the exact bytes verified here.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;
use std::time::Duration;

use futures_channel::oneshot;
use reqwest::header::{CONTENT_RANGE, LOCATION, RANGE};
use reqwest::{Client, Response};
use reqwest::{Url, redirect};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::model::{Artifact, Manifest};

#[cfg(test)]
mod tests;

pub(super) struct Files {
    pub graph: Vec<u8>,
    pub tokenizer: Vec<u8>,
}

// Do not derive Debug. Neither the origin nor the token belongs in diagnostics.
#[derive(Deserialize)]
pub(super) struct Hub {
    base_url: String,
    token: Option<String>,
}

impl Hub {
    pub fn from_credentials(resources: &Value) -> Result<Self, String> {
        match resources.get("rag") {
            Some(value) => serde_json::from_value(value.clone())
                .map_err(|_| "invalid Hub download credentials".to_owned()),
            None => Ok(Self {
                base_url: "https://huggingface.co".into(),
                token: None,
            }),
        }
    }

    fn root(&self) -> Result<Url, String> {
        let url = Url::parse(&format!("{}/", self.base_url.trim_end_matches('/')))
            .map_err(|_| "invalid Hub root")?;
        if !safe_target(&url, true) || url.query().is_some() {
            return Err("use an HTTPS Hub root without credentials, query or fragment".into());
        }
        Ok(url)
    }

    async fn fetch(
        &self,
        client: &Client,
        spec: &Manifest,
        file: &Artifact,
        offset: usize,
    ) -> Result<Response, String> {
        let root = self.root()?;
        let mut url = root
            .join(&format!(
                "{}/resolve/{}/{}",
                spec.repository, spec.revision, file.path
            ))
            .map_err(|_| "invalid Hub model URL")?;
        let mut token = self.token.as_deref();
        for _ in 0..=5 {
            let mut request = client.get(url.clone());
            if offset > 0 {
                request = request.header(RANGE, format!("bytes={offset}-"));
            }
            if let Some(secret) = token {
                request = request.bearer_auth(secret);
            }
            let response = request
                .send()
                .await
                .map_err(|_| "could not reach Hub to download embedding files")?;
            match response.status().as_u16() {
                200 => return Ok(response),
                206 | 416 if offset > 0 => return Ok(response),
                301 | 302 | 303 | 307 | 308 => {
                    url = response
                        .headers()
                        .get(LOCATION)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|v| url.join(v).ok())
                        .filter(|next| safe_target(next, root.scheme() == "http"))
                        .ok_or("invalid or insecure Hub redirect")?;
                    // Do not reattach a token after leaving the approved mirror,
                    // even if a second redirect returns to the original origin.
                    if url.origin() != root.origin() || !url.path().starts_with(root.path()) {
                        token = None;
                    }
                }
                401 | 403 => {
                    return Err("Hub denied access. Check the read token in runvil auth.".into());
                }
                429 => {
                    return Err(
                        "Hub rate limit reached. Retry later or configure a read token.".into(),
                    );
                }
                status => return Err(format!("embedding download failed with HTTP {status}")),
            }
        }
        Err("too many Hub redirects".into())
    }
}

fn safe_target(url: &Url, allow_loopback: bool) -> bool {
    let loopback = url.host_str().is_some_and(|name| {
        name == "localhost"
            || name
                .trim_matches(['[', ']'])
                .parse::<std::net::IpAddr>()
                .is_ok_and(|ip| ip.is_loopback())
    });
    url.has_host()
        && url.username().is_empty()
        && url.password().is_none()
        && url.fragment().is_none()
        && (url.scheme() == "https" || (allow_loopback && url.scheme() == "http" && loopback))
}

fn verified(dir: &Path, file: &Artifact) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    File::open(dir.join(file.path))
        .and_then(|f| f.take(file.bytes as u64 + 1).read_to_end(&mut bytes))
        .map_err(|_| format!("{} is missing or unreadable", file.path))?;
    let mut digest = String::with_capacity(64);
    for byte in Sha256::digest(&bytes) {
        let _ = write!(digest, "{byte:02x}");
    }
    if bytes.len() != file.bytes || digest != file.sha256 {
        return Err(format!("{} failed size or SHA-256 verification", file.path));
    }
    Ok(bytes)
}

fn read_pair(dir: &Path, spec: &Manifest) -> Result<Files, String> {
    Ok(Files {
        tokenizer: verified(dir, &spec.tokenizer)?,
        graph: verified(dir, &spec.graph)?,
    })
}

pub(super) fn read(cache: &Path, spec: &Manifest) -> Result<Files, String> {
    read_pair(&cache.join(spec.name).join(spec.revision), spec).map_err(|why| {
        format!(
            "{} at {}: {why}. Preinstall the verified files or allow downloads on a live run.",
            spec.name, spec.revision
        )
    })
}

async fn download(stage: &Path, spec: &Manifest, hub: &Hub) -> Result<Files, String> {
    let mut builder = Client::builder()
        .redirect(redirect::Policy::none())
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(120));
    if hub.root()?.scheme() == "http" {
        builder = builder.no_proxy();
    }
    let client = builder
        .build()
        .map_err(|_| "could not initialize Hub client")?;
    Ok(Files {
        tokenizer: acquire(stage, spec, hub, &client, &spec.tokenizer).await?,
        graph: acquire(stage, spec, hub, &client, &spec.graph).await?,
    })
}

async fn acquire(
    stage: &Path,
    spec: &Manifest,
    hub: &Hub,
    client: &Client,
    file: &Artifact,
) -> Result<Vec<u8>, String> {
    let path = stage.join(file.path);
    let mut offset = fs::symlink_metadata(&path)
        .ok()
        .filter(|info| info.is_file() && info.len() <= file.bytes as u64)
        .map_or(0, |info| info.len() as usize);
    if offset == file.bytes {
        if let Ok(bytes) = verified(stage, file) {
            return Ok(bytes);
        }
        offset = 0;
    }
    loop {
        let response = hub.fetch(client, spec, file, offset).await?;
        if response.status() == 200 {
            // A mirror may ignore Range. Replace the partial file from byte zero.
            offset = 0;
        } else {
            let range = format!("bytes {offset}-{}/{}", file.bytes - 1, file.bytes);
            if response.status() != 206
                || response
                    .headers()
                    .get(CONTENT_RANGE)
                    .and_then(|v| v.to_str().ok())
                    != Some(&range)
            {
                offset = 0;
                continue;
            }
        }
        receive(&path, file, offset, response).await?;
        match verified(stage, file) {
            // A stale or damaged prefix merits one clean retry.
            Err(_) if offset > 0 => offset = 0,
            result => return result,
        }
    }
}

// Replace the checkpoint with a fresh regular file before writing. Never
// append through a link or modify another file sharing the checkpoint inode.
fn checkpoint(path: &Path, offset: usize) -> std::io::Result<File> {
    let parent = path.parent().ok_or(std::io::ErrorKind::InvalidInput)?;
    fs::create_dir_all(parent)?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    if offset > 0 {
        let mut prefix = File::open(path)?.take(offset as u64);
        if std::io::copy(&mut prefix, &mut tmp)? != offset as u64 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
    }
    Ok(tmp.persist(path)?)
}

async fn receive(
    path: &Path,
    file: &Artifact,
    offset: usize,
    mut response: Response,
) -> Result<(), String> {
    let mut remaining = file.bytes - offset;
    if response
        .content_length()
        .is_some_and(|n| n != remaining as u64)
    {
        return Err(format!("{} has unexpected length", file.path));
    }
    let mut output = checkpoint(path, offset).map_err(|_| "unable to stage embedding assets")?;
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| "incomplete embedding download")?
    {
        remaining = remaining
            .checked_sub(chunk.len())
            .ok_or_else(|| format!("{} has unexpected length", file.path))?;
        output
            .write_all(&chunk)
            .map_err(|_| "unable to stage embedding assets")?;
    }
    if remaining != 0 {
        return Err(format!("{} has unexpected length", file.path));
    }
    Ok(())
}

pub(super) fn provision(cache: &Path, spec: &Manifest, hub: &Hub) -> Result<Files, String> {
    let (_keep, stop) = oneshot::channel();
    provision_until(cache, spec, hub, stop)
}

// Run on a dedicated worker. Plugin unload must be able to interrupt a
// stalled response or another process's cache install, even for a short CLI run.
pub(super) fn provision_until(
    cache: &Path,
    spec: &Manifest,
    hub: &Hub,
    stop: oneshot::Receiver<()>,
) -> Result<Files, String> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|_| "could not start the embedding download runtime")?;
    runtime.block_on(async {
        tokio::select! {
            biased;
            _ = stop => Err("embedding download canceled".into()),
            result = install(cache, spec, hub) => result,
        }
    })
}

async fn install(cache: &Path, spec: &Manifest, hub: &Hub) -> Result<Files, String> {
    // A preinstalled read-only cache must work without even opening the lock.
    if let Ok(files) = read(cache, spec) {
        return Ok(files);
    }
    let parent = cache.join(spec.name);
    let path = parent.join(spec.revision);
    let lock = fs::create_dir_all(&parent)
        .and_then(|()| {
            File::options()
                .create(true)
                .truncate(false)
                .write(true)
                .open(parent.join(".install.lock"))
        })
        .map_err(|_| "embedding cache needs a writable installation directory")?;
    loop {
        match lock.try_lock() {
            Ok(()) => break,
            Err(fs::TryLockError::WouldBlock) => {
                tokio::time::sleep(Duration::from_millis(50)).await
            }
            Err(_) => return Err("unable to lock embedding cache".into()),
        }
    }
    if let Ok(files) = read_pair(&path, spec) {
        return Ok(files);
    }
    let stage = parent.join(format!(".{}.partial", spec.revision));
    let files = download(&stage, spec, hub).await?;
    // An invalid pair is never visible as a partial replacement. If publication
    // is interrupted, the next install can start from a missing revision.
    let displaced = tempfile::tempdir_in(&parent).map_err(|_| "unable to stage cache repair")?;
    if path.exists() {
        fs::rename(&path, displaced.path().join("invalid"))
            .map_err(|_| "could not replace invalid embedding cache")?;
    }
    fs::rename(stage, path).map_err(|_| "unable to publish verified embeddings")?;
    Ok(files)
}
