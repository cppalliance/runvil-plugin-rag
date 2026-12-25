use super::*;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;

const SPEC: Manifest = Manifest {
    name: "test",
    repository: "org/test",
    revision: "abcdef",
    tokenizer: Artifact {
        path: "tokenizer.json",
        bytes: 3,
        sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    },
    graph: Artifact {
        path: "onnx/model_quantized.onnx",
        bytes: 5,
        sha256: "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824",
    },
};

type CapturedRequests = Arc<Mutex<Vec<(String, Option<String>)>>>;

struct Server {
    addr: std::net::SocketAddr,
    requests: CapturedRequests,
    task: Option<thread::JoinHandle<()>>,
}

impl Server {
    fn start(response: impl Fn(&str) -> String + Send + 'static) -> Self {
        Self::ranged(move |path, _| response(path))
    }

    fn ranged(response: impl Fn(&str, Option<&str>) -> String + Send + 'static) -> Self {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&requests);
        let task = thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut lines = BufReader::new(&stream).lines();
                let Some(Ok(first)) = lines.next() else { break };
                let path = first.split_whitespace().nth(1).unwrap().to_owned();
                let mut range = None;
                let mut token = None;
                for line in lines
                    .map_while(Result::ok)
                    .take_while(|line| !line.is_empty())
                {
                    let (name, value) = line.split_once(':').unwrap();
                    if name.eq_ignore_ascii_case("authorization") {
                        token = Some(value.trim().to_owned());
                    } else if name.eq_ignore_ascii_case("range") {
                        range = Some(value.trim().to_owned());
                    }
                }
                captured.lock().unwrap().push((path.clone(), token));
                let _ = stream.write_all(response(&path, range.as_deref()).as_bytes());
            }
        });
        Self {
            addr,
            requests,
            task: Some(task),
        }
    }

    fn hub(&self) -> Hub {
        Hub {
            base_url: format!("http://{}/mirror/", self.addr),
            token: Some("fixture-only".into()),
        }
    }
}

#[test]
fn resumes_interrupted_graph_and_reuses_only_verified_files() {
    let tmp = tempfile::tempdir().unwrap();
    let interrupted = Server::start(|path| {
        if path.ends_with("tokenizer.json") {
            ok(path)
        } else {
            "HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhe".into()
        }
    });
    assert!(provision(tmp.path(), &SPEC, &interrupted.hub()).is_err());
    assert!(read(tmp.path(), &SPEC).is_err());
    let mirror = Server::ranged(|path, range| {
        assert!(path.ends_with("model_quantized.onnx"));
        assert_eq!(range, Some("bytes=2-"));
        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 2-4/5\r\nContent-Length: 3\r\nConnection: close\r\n\r\nllo".into()
    });
    let files = provision(tmp.path(), &SPEC, &mirror.hub()).unwrap();
    assert_eq!(files.graph, b"hello");
    assert_eq!(mirror.requests.lock().unwrap().len(), 1);
    assert!(!tmp.path().join("test/.abcdef.partial").exists());
}

#[test]
fn ignored_invalid_and_corrupt_ranges_recover_with_a_verified_whole_file() {
    for reply in [
        "HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello",
        "HTTP/1.1 416 Range Not Satisfiable\r\n\r\n",
        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-2/5\r\n\r\nllo",
        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 2-4/5\r\n\r\nllo",
    ] {
        let tmp = tempfile::tempdir().unwrap();
        let stage = tmp.path().join("test/.abcdef.partial");
        fs::create_dir_all(stage.join("onnx")).unwrap();
        fs::write(stage.join(SPEC.tokenizer.path), b"bad").unwrap();
        fs::write(stage.join(SPEC.graph.path), b"XX").unwrap();
        let mirror = Server::ranged(move |path, range| {
            if let Some(range) = range {
                assert_eq!(range, "bytes=2-");
                reply.into()
            } else {
                ok(path)
            }
        });
        let files = provision(tmp.path(), &SPEC, &mirror.hub()).unwrap();
        assert_eq!(files.tokenizer, b"abc");
        assert_eq!(files.graph, b"hello");
        assert_eq!(
            mirror.requests.lock().unwrap().len(),
            if reply.contains("200 OK") { 2 } else { 3 }
        );
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = TcpStream::connect(self.addr);
        if let Some(task) = self.task.take() {
            task.join().unwrap();
        }
    }
}

fn ok(path: &str) -> String {
    let body = if path.ends_with("tokenizer.json") {
        "abc"
    } else {
        "hello"
    };
    format!(
        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
}

#[test]
fn concurrent_first_use_installs_exactly_once_and_preinstalled_cache_requires_no_writes() {
    let tmp = tempfile::tempdir().unwrap();
    let mirror = Server::start(ok);
    let hub = mirror.hub();
    thread::scope(|scope| {
        for _ in 0..5 {
            scope.spawn(|| {
                let files = provision(tmp.path(), &SPEC, &hub).unwrap();
                assert_eq!(files.graph, b"hello");
                assert_eq!(files.tokenizer, b"abc");
            });
        }
    });
    let lock = tmp.path().join("test/.install.lock");
    fs::remove_file(&lock).unwrap();
    fs::create_dir(lock).unwrap();
    assert!(provision(tmp.path(), &SPEC, &hub).is_ok());
    let calls = mirror.requests.lock().unwrap();
    assert_eq!(calls.len(), 2);
    assert!(calls.iter().all(
        |(p, token)| p.starts_with("/mirror/org/test/resolve/abcdef/")
            && token.as_deref() == Some("Bearer fixture-only")
    ));
}

#[test]
fn anonymous_mirror_repairs_corrupt_pair_after_integrity_check() {
    let tmp = tempfile::tempdir().unwrap();
    let mirror = Server::start(ok);
    let hub = Hub {
        token: None,
        ..mirror.hub()
    };
    let dir = tmp.path().join("test/abcdef");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("tokenizer.json"), b"bad").unwrap();
    assert!(read(tmp.path(), &SPEC).is_err());
    provision(tmp.path(), &SPEC, &hub).unwrap();
    assert_eq!(read(tmp.path(), &SPEC).unwrap().tokenizer, b"abc");
    assert!(
        mirror
            .requests
            .lock()
            .unwrap()
            .iter()
            .all(|(_, token)| token.is_none())
    );
}

#[test]
fn redirects_leave_bearer_behind_outside_approved_path_or_origin() {
    let tmp = tempfile::tempdir().unwrap();
    let storage = Server::start(ok);
    let addr = storage.addr;
    let mirror = Server::start(move |path| {
        if path == "/outside/tokenizer.json" {
            return ok(path);
        }
        let location = if path.ends_with("tokenizer.json") {
            "/outside/tokenizer.json".to_owned()
        } else {
            format!("http://{addr}/mirror/model.onnx")
        };
        format!("HTTP/1.1 302 Found\r\nLocation: {location}\r\nConnection: close\r\n\r\n")
    });
    provision(tmp.path(), &SPEC, &mirror.hub()).unwrap();
    let calls = mirror.requests.lock().unwrap();
    assert_eq!(calls.len(), 3);
    assert!(calls[0].1.is_some() && calls[1].1.is_none() && calls[2].1.is_some());
    let downloads = storage.requests.lock().unwrap();
    assert_eq!(downloads.len(), 1);
    assert!(downloads[0].1.is_none());
}

#[test]
fn rate_limit_rejection_corruption_and_interruption_publish_nothing() {
    for response in [
        "HTTP/1.1 401 Unauthorized\r\nConnection: close\r\n\r\nfixture-only",
        "HTTP/1.1 429 Limited\r\nConnection: close\r\n\r\n",
        "HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nh",
        "HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nWRONG",
        "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\noverlong",
    ] {
        let tmp = tempfile::tempdir().unwrap();
        let mirror = Server::start(move |path| {
            if path.ends_with("tokenizer.json") {
                ok(path)
            } else {
                response.to_owned()
            }
        });
        let err = provision(tmp.path(), &SPEC, &mirror.hub()).err().unwrap();
        assert!(!err.contains("fixture-only") && !err.contains("/mirror"));
        assert!(!tmp.path().join("test/abcdef").exists());
    }
}

#[test]
fn invalid_overrides_are_never_replaced_with_the_public_hub() {
    for url in [
        "",
        "http://mirror.invalid",
        "https://host.test?a=key",
        "https://user:pass@host.test",
    ] {
        let hub = Hub {
            base_url: url.to_owned(),
            token: None,
        };
        assert!(hub.root().is_err());
    }
}
