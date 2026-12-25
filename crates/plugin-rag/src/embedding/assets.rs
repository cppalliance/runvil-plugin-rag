//! Immutable cache entries. The model always opens the exact bytes verified here.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::Path;
use std::time::Duration;

use reqwest::blocking::{Client, Response};
use reqwest::header::LOCATION;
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

    fn fetch(&self, client: &Client, spec: &Manifest, file: &Artifact) -> Result<Response, String> {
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
            if let Some(secret) = token {
                request = request.bearer_auth(secret);
            }
            let response = request
                .send()
                .map_err(|_| "could not reach Hub to download embedding files")?;
            match response.status().as_u16() {
                200 => return Ok(response),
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

fn download(stage: &Path, spec: &Manifest, hub: &Hub) -> Result<Files, String> {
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
    for file in [&spec.tokenizer, &spec.graph] {
        let response = hub.fetch(&client, spec, file)?;
        if response
            .content_length()
            .is_some_and(|n| n != file.bytes as u64)
        {
            return Err(format!("{} has unexpected length", file.path));
        }
        let path = stage.join(file.path);
        let mut output = fs::create_dir_all(path.parent().ok_or("invalid model manifest")?)
            .and_then(|()| File::create_new(path))
            .map_err(|_| "unable to stage embedding assets")?;
        let size = io::copy(&mut response.take(file.bytes as u64 + 1), &mut output)
            .map_err(|_| "incomplete embedding download")?;
        if size != file.bytes as u64 {
            return Err(format!("{} has unexpected length", file.path));
        }
    }
    read_pair(stage, spec)
}

pub(super) fn provision(cache: &Path, spec: &Manifest, hub: &Hub) -> Result<Files, String> {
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
    lock.lock().map_err(|_| "unable to lock embedding cache")?;
    if let Ok(files) = read_pair(&path, spec) {
        return Ok(files);
    }
    let stage = tempfile::tempdir_in(&parent).map_err(|_| "unable to stage embeddings")?;
    let files = download(stage.path(), spec, hub)?;
    // An invalid pair is never visible as a partial replacement. If publication
    // is interrupted, the next install can start from a missing revision.
    let displaced = tempfile::tempdir_in(&parent).map_err(|_| "unable to stage cache repair")?;
    if path.exists() {
        fs::rename(&path, displaced.path().join("invalid"))
            .map_err(|_| "could not replace invalid embedding cache")?;
    }
    fs::rename(stage.path(), path).map_err(|_| "unable to publish verified embeddings")?;
    Ok(files)
}
