//! `gate fetch` against a local server that answers like the GitHub REST API
//! from the fixtures in tests/fixtures/github: rate-limit retry, name to
//! workflow id, trimmed rows, and resuming without duplicates.

use gate::actions::{fetch, read_jsonl, Api, Job, Run};
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

struct Server {
    base: String,
    /// The run still in progress has finished.
    finished: Arc<AtomicBool>,
    /// (path, authorization header) of every request.
    seen: Arc<Mutex<Vec<(String, String)>>>,
}

fn fixture(name: &str) -> serde_json::Value {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/github").join(name);
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn serve() -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let finished = Arc::new(AtomicBool::new(false));
    let seen: Arc<Mutex<Vec<(String, String)>>> = Arc::default();
    let (f, s) = (finished.clone(), seen.clone());
    std::thread::spawn(move || {
        let (runs, jobs, workflows) = (fixture("runs.json"), fixture("jobs.json"), fixture("workflows.json"));
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let path = line.split_whitespace().nth(1).unwrap_or("").to_string();
            let mut auth = String::new();
            loop {
                let mut h = String::new();
                reader.read_line(&mut h).unwrap();
                if h.trim().is_empty() {
                    break;
                }
                if let Some(v) = h.strip_prefix("Authorization: ") {
                    auth = v.trim().to_string();
                }
            }
            let first = s.lock().unwrap().is_empty();
            s.lock().unwrap().push((path.clone(), auth));
            let (status, body) = if first {
                ("403 Forbidden\r\nretry-after: 0\r\nx-ratelimit-remaining: 0", r#"{"message":"API rate limit exceeded"}"#.to_string())
            } else if path.contains("/actions/workflows?") {
                ("200 OK", workflows.to_string())
            } else if let Some(rest) = path.split("/actions/workflows/42/runs?created=").nth(1) {
                // Only the runs created inside the requested window, on page 1.
                let range = rest.split('&').next().unwrap();
                let (from, to) = range.split_once("..").unwrap();
                let mut page = runs.clone();
                let list = page["workflow_runs"].as_array_mut().unwrap();
                list.retain(|r| {
                    let at = r["created_at"].as_str().unwrap();
                    at >= from && at <= to && path.contains("page=1")
                });
                if f.load(Ordering::SeqCst) {
                    for r in list.iter_mut() {
                        r["status"] = "completed".into();
                        r["conclusion"] = r["conclusion"].as_str().unwrap_or("failure").into();
                    }
                }
                ("200 OK", page.to_string())
            } else if let Some(rest) = path.split("/actions/runs/").nth(1) {
                ("200 OK", jobs[rest.split('/').next().unwrap()].to_string())
            } else {
                ("404 Not Found", r#"{"message":"Not Found"}"#.to_string())
            };
            let _ = write!(stream, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
        }
    });
    Server { base, finished, seen }
}

#[test]
fn fetch_trims_rows_and_resumes_without_duplicates() {
    let server = serve();
    let out = tempfile::tempdir().unwrap();
    let api = Api { base: server.base.clone(), token: Some("t0ken".into()) };
    let run = |api: &Api| fetch(api, "o/r", Some("CI"), "2026-11-01", Some("2026-11-03"), 24, &[], out.path()).unwrap();
    let rows = || -> (Vec<Run>, Vec<Job>) { (read_jsonl(&out.path().join("runs.jsonl")).unwrap(), read_jsonl(&out.path().join("jobs.jsonl")).unwrap()) };
    let progress = || -> serde_json::Value { serde_json::from_str(&std::fs::read_to_string(out.path().join("fetch-progress.json")).unwrap()).unwrap() };

    run(&api);
    let (runs, jobs) = rows();
    // The run still in progress is left out, so its outcome is not frozen as unknown.
    assert_eq!(runs.iter().map(|r| r.id).collect::<Vec<_>>(), [101, 102]);
    assert_eq!(runs[0].pull_requests[0].base, "main");
    assert_eq!(runs[0].pull_requests[0].base_sha, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
    // Every attempt's jobs are kept: a failure then a pass on rerun is how flakiness shows.
    assert_eq!(jobs.iter().map(|j| (j.id, j.run_attempt)).collect::<Vec<_>>(), [(1001, Some(1)), (1002, Some(1)), (1003, Some(1)), (1004, Some(2))]);
    assert_eq!(jobs[0].steps.len(), 2);
    assert_eq!(jobs[2].seconds(), 240);
    // Only the fields replay and cost read are stored.
    let raw = std::fs::read_to_string(out.path().join("runs.jsonl")).unwrap();
    assert!(!raw.contains("actor") && !raw.contains("node_id"));
    // The first window is done; the second still has a run in progress.
    assert_eq!(progress()["next"].as_i64(), gate::actions::epoch("2026-11-02T00:00:00Z"));
    {
        let seen = server.seen.lock().unwrap();
        // The rate-limited first request was retried, and the token went in a header.
        assert_eq!(seen[0].0, seen[1].0);
        assert!(seen.iter().all(|(_, auth)| auth == "Bearer t0ken"));
    }

    // Nothing new: nothing is written twice.
    run(&api);
    assert_eq!(rows().0.len(), 2);
    assert_eq!(rows().1.len(), 4);

    // The run finished: the resumed fetch adds it and its jobs, and the window closes.
    server.finished.store(true, Ordering::SeqCst);
    let before = server.seen.lock().unwrap().len();
    run(&Api { base: server.base.clone(), token: None });
    let (runs, jobs) = rows();
    assert_eq!(runs.iter().map(|r| r.id).collect::<Vec<_>>(), [101, 102, 103]);
    assert_eq!(jobs.last().unwrap().id, 1005);
    assert_eq!(progress()["next"].as_i64(), gate::actions::epoch("2026-11-03T00:00:00Z"));
    // Resuming re-lists only the open window: name lookup, one page, one run's jobs.
    let seen = server.seen.lock().unwrap();
    assert_eq!(seen.len() - before, 3, "{:?}", &seen[before..]);
    assert!(seen[before..].iter().all(|(_, auth)| auth.is_empty()));
}
