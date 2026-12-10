//! GitHub Actions history: the trimmed run and job rows the cost report and
//! the replay read, and the fetcher that writes them from the REST API through curl.
//! The engine itself never calls this; it is an adapter.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, Write};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PullRef {
    pub number: u64,
    #[serde(default)]
    pub base: String,
    #[serde(default)]
    pub base_sha: String,
    #[serde(default)]
    pub head_ref: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Run {
    pub id: u64,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub event: String,
    #[serde(default)]
    pub conclusion: Option<String>,
    pub head_sha: String,
    #[serde(default)]
    pub head_branch: Option<String>,
    #[serde(default)]
    pub run_attempt: Option<u32>,
    #[serde(default)]
    pub created_at: String,
    #[serde(default)]
    pub pull_requests: Vec<PullRef>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Step {
    pub name: String,
    #[serde(default)]
    pub conclusion: Option<String>,
    #[serde(default)]
    pub started_at: Option<String>,
    #[serde(default)]
    pub completed_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Job {
    pub run_id: u64,
    pub id: u64,
    pub name: String,
    #[serde(default)]
    pub conclusion: Option<String>,
    #[serde(default)]
    pub started_at: Option<String>,
    #[serde(default)]
    pub completed_at: Option<String>,
    #[serde(default)]
    pub labels: Vec<String>,
    #[serde(default)]
    pub run_attempt: Option<u32>,
    pub head_sha: String,
    #[serde(default)]
    pub steps: Vec<Step>,
}

impl Job {
    pub fn seconds(&self) -> u64 {
        match (self.started_at.as_deref().and_then(epoch), self.completed_at.as_deref().and_then(epoch)) {
            (Some(a), Some(b)) if b >= a => (b - a) as u64,
            _ => 0,
        }
    }
}

pub fn read_jsonl<T: for<'a> Deserialize<'a>>(path: &Path) -> Result<Vec<T>> {
    let f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut out = Vec::new();
    for line in std::io::BufReader::new(f).lines() {
        let line = line?;
        if !line.trim().is_empty() {
            out.push(serde_json::from_str(&line).with_context(|| format!("bad row in {}", path.display()))?);
        }
    }
    Ok(out)
}

/// Seconds since 1970 for `YYYY-MM-DDTHH:MM:SSZ`.
pub fn epoch(ts: &str) -> Option<i64> {
    let b = ts.as_bytes();
    if b.len() < 19 {
        return None;
    }
    let n = |r: std::ops::Range<usize>| ts.get(r)?.parse::<i64>().ok();
    let (y, m, d) = (n(0..4)?, n(5..7)?, n(8..10)?);
    let (hh, mm, ss) = (n(11..13)?, n(14..16)?, n(17..19)?);
    let y2 = if m <= 2 { y - 1 } else { y };
    let era = y2.div_euclid(400);
    let yoe = y2 - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some((era * 146097 + doe - 719468) * 86400 + hh * 3600 + mm * 60 + ss)
}

/// Seconds to wait before retrying a GitHub API answer, or `None` when retrying
/// cannot help. `now` is epoch seconds; `headers` are lowercase names.
pub fn retry_after(status: u32, headers: &[(String, String)], body: &str, now: i64) -> Option<u64> {
    let h = |k: &str| headers.iter().find(|(n, _)| n == k).map(|(_, v)| v.trim());
    let until_reset = || h("x-ratelimit-reset").and_then(|r| r.parse::<i64>().ok()).map(|r| (r - now).max(0) as u64 + 1);
    match status {
        403 | 429 => {
            if let Some(s) = h("retry-after").and_then(|s| s.parse().ok()) {
                Some(s)
            } else if h("x-ratelimit-remaining") == Some("0") {
                Some(until_reset().unwrap_or(60))
            } else if body.to_lowercase().contains("rate limit") {
                // The secondary limit names no reset time; GitHub asks for at least a minute.
                Some(60)
            } else {
                None
            }
        }
        0 | 500..=599 => Some(10),
        _ => None,
    }
}

/// Status, lowercase headers and body of a `curl -i` answer. Redirects add a
/// header block each; the last one is the answer's.
fn split_response(raw: &[u8]) -> (u32, Vec<(String, String)>, &[u8]) {
    let (mut rest, mut status, mut headers) = (raw, 0, Vec::new());
    while rest.starts_with(b"HTTP/") {
        let end = rest.windows(4).position(|w| w == b"\r\n\r\n").map(|i| i + 4).unwrap_or(rest.len());
        let block = String::from_utf8_lossy(&rest[..end]);
        let mut lines = block.lines();
        status = lines.next().and_then(|l| l.split_whitespace().nth(1)).and_then(|c| c.parse().ok()).unwrap_or(0);
        headers = lines.filter_map(|l| l.split_once(':')).map(|(k, v)| (k.trim().to_lowercase(), v.trim().to_string())).collect();
        rest = &rest[end..];
    }
    (status, headers, rest)
}

/// Where and as whom to call the GitHub REST API.
pub struct Api {
    /// `https://api.github.com`, or `GITHUB_API_URL` for GitHub Enterprise.
    pub base: String,
    /// None calls anonymously: 60 requests an hour, enough for public repos in small steps.
    pub token: Option<String>,
}

impl Api {
    /// GET a path through curl. Waits out rate limits (the token is sent on
    /// stdin, never in the process list) and pauses when the hourly budget is spent.
    fn get(&self, path: &str) -> Result<serde_json::Value> {
        let url = format!("{}/{path}", self.base.trim_end_matches('/'));
        for _ in 0..10 {
            let mut cmd = std::process::Command::new("curl");
            cmd.args(["-sS", "-i", "-L", "--compressed", "--suppress-connect-headers", "--max-time", "120"])
                .args(["-H", "Accept: application/vnd.github+json", "-H", "X-GitHub-Api-Version: 2022-11-28", "-H", "User-Agent: gate-fetch"]);
            if self.token.is_some() {
                cmd.args(["-H", "@-"]);
            }
            let mut child = cmd.arg(&url).stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).spawn().context("running curl")?;
            let mut stdin = child.stdin.take().expect("stdin is piped");
            if let Some(t) = &self.token {
                writeln!(stdin, "Authorization: Bearer {t}")?;
            }
            drop(stdin);
            let out = child.wait_with_output()?;
            let (status, headers, body) = split_response(&out.stdout);
            let body_text = String::from_utf8_lossy(body);
            let now = epoch_now();
            if status == 200 {
                // Spend the last request of the hour, then wait for the budget to come back.
                if headers.iter().any(|(k, v)| k == "x-ratelimit-remaining" && v == "0") {
                    if let Some(wait) = retry_after(403, &headers, "", now) {
                        eprintln!("gate: hourly API budget spent; waiting {wait}s (set GH_TOKEN for 5,000 an hour)");
                        std::thread::sleep(std::time::Duration::from_secs(wait));
                    }
                }
                return serde_json::from_slice(body).with_context(|| format!("bad JSON from {url}"));
            }
            let why = if status == 0 { String::from_utf8_lossy(&out.stderr).trim().to_string() } else { format!("HTTP {status}: {}", body_text.chars().take(300).collect::<String>()) };
            match retry_after(status, &headers, &body_text, now) {
                Some(wait) => {
                    eprintln!("gate: {url}: {why}; retrying in {wait}s");
                    std::thread::sleep(std::time::Duration::from_secs(wait));
                }
                None => bail!("{url}: {why}"),
            }
        }
        bail!("{url}: still failing after 10 attempts; rerun to resume")
    }
}

impl Api {
    /// Download `path` (following redirects) into `dest`. Returns the HTTP
    /// status; waits out rate limits like `get`.
    fn download(&self, path: &str, dest: &Path) -> Result<u32> {
        let url = format!("{}/{path}", self.base.trim_end_matches('/'));
        for _ in 0..10 {
            let mut cmd = std::process::Command::new("curl");
            cmd.args(["-sS", "-L", "--compressed", "--max-time", "900", "-o"]).arg(dest).args(["-D", "-", "-w", "\n%{http_code}"]);
            cmd.args(["-H", "Accept: application/vnd.github+json", "-H", "X-GitHub-Api-Version: 2022-11-28", "-H", "User-Agent: gate-fetch"]);
            if self.token.is_some() {
                cmd.args(["-H", "@-"]);
            }
            let mut child = cmd.arg(&url).stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).spawn().context("running curl")?;
            let mut stdin = child.stdin.take().expect("stdin is piped");
            if let Some(t) = &self.token {
                writeln!(stdin, "Authorization: Bearer {t}")?;
            }
            drop(stdin);
            let out = child.wait_with_output()?;
            let text = String::from_utf8_lossy(&out.stdout);
            let status: u32 = text.lines().last().and_then(|l| l.trim().parse().ok()).unwrap_or(0);
            // On an error there is no redirect, so the last header block is GitHub's.
            let (_, headers, _) = split_response(text.as_bytes());
            let body = if status >= 400 { std::fs::read_to_string(dest).unwrap_or_default() } else { String::new() };
            match status {
                200..=299 => return Ok(status),
                _ => match retry_after(status, &headers, &body, epoch_now()) {
                    Some(wait) => {
                        eprintln!("gate: {url}: HTTP {status}; retrying in {wait}s");
                        std::thread::sleep(std::time::Duration::from_secs(wait));
                    }
                    None => return Ok(status),
                },
            }
        }
        bail!("{url}: still failing after 10 attempts; rerun to resume")
    }
}

/// Whether a job is one `--logs-for` names: a glob over the whole name or its
/// last `a / b` segment.
fn names_job(patterns: &globset::GlobSet, name: &str) -> bool {
    patterns.is_match(name) || patterns.is_match(name.rsplit(" / ").next().unwrap_or(name))
}

/// Download the logs of the jobs in `out/jobs.jsonl` whose name matches one of
/// `patterns`, and append what they say per test file to `out/tests.jsonl`.
/// Every failed job is fetched; of the rest, every job of one run in `sample`
/// (all shards of a run together, so a run's suite is complete). Resumable:
/// jobs already in `tests.jsonl` are skipped. A log GitHub no longer has
/// (HTTP 404 or 410) leaves an `expired` row so it is not asked for again.
pub fn fetch_logs(api: &Api, repo: &str, out: &Path, patterns: &[String], sample: u64, parallel: usize) -> Result<()> {
    // Job names hold `/` ("Jest (1/3)"), so `*` crosses it here.
    let mut b = globset::GlobSetBuilder::new();
    for p in patterns {
        b.add(globset::Glob::new(p).with_context(|| format!("bad --logs-for glob '{p}'"))?);
    }
    let set = b.build()?;
    let jobs: Vec<Job> = read_jsonl(&out.join("jobs.jsonl"))?;
    let tests_path = out.join("tests.jsonl");
    let done = ids(&tests_path, "job")?;
    let hash = |id: u64| id.to_string().bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3));
    let mut todo: Vec<&Job> = jobs
        .iter()
        .filter(|j| names_job(&set, &j.name) && !done.contains(&j.id))
        .filter(|j| match j.conclusion.as_deref() {
            Some("failure") => true,
            Some("success") => sample <= 1 || hash(j.run_id) % sample == 0,
            _ => false,
        })
        .collect();
    todo.sort_by_key(|j| (j.run_id, j.id));
    todo.dedup_by_key(|j| j.id);
    eprintln!("gate: {} job logs to fetch", todo.len());
    let file = std::sync::Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&tests_path)?);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let counts = std::sync::Mutex::new((0usize, 0usize, 0usize));
    std::thread::scope(|s| -> Result<()> {
        let workers: Vec<_> = (0..parallel.max(1))
            .map(|w| {
                let (todo, file, next, counts) = (&todo, &file, &next, &counts);
                s.spawn(move || -> Result<()> {
                    let tmp = out.join(format!(".log-{w}.tmp"));
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        let Some(j) = todo.get(i) else { break };
                        let status = api.download(&format!("repos/{repo}/actions/jobs/{}/logs", j.id), &tmp)?;
                        let rows = match status {
                            200..=299 => {
                                let f = std::fs::File::open(&tmp)?;
                                crate::testlog::parse(std::io::BufReader::new(f)).rows(j.id)
                            }
                            404 | 410 => vec![crate::testlog::Row { job: j.id, expired: true, ..Default::default() }],
                            other => bail!("job {} logs: HTTP {other}", j.id),
                        };
                        let _ = std::fs::remove_file(&tmp);
                        let mut c = counts.lock().unwrap();
                        if rows[0].expired {
                            c.1 += 1;
                        } else {
                            c.0 += 1;
                            c.2 += rows.len() - 1;
                        }
                        let mut text = String::new();
                        for r in &rows {
                            text.push_str(&serde_json::to_string(r)?);
                            text.push('\n');
                        }
                        file.lock().unwrap().write_all(text.as_bytes())?;
                        if (c.0 + c.1) % 20 == 0 {
                            eprintln!("gate: {} of {} logs ({} gone)", c.0 + c.1, todo.len(), c.1);
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        for w in workers {
            w.join().expect("log worker finishes")?;
        }
        Ok(())
    })?;
    let c = counts.into_inner().unwrap();
    eprintln!("gate: read {} job logs ({} test files); {} were no longer available", c.0, c.2, c.1);
    Ok(())
}

fn epoch_now() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

/// `YYYY-MM-DD` or a full timestamp, as epoch seconds.
fn day_or_time(s: &str) -> Option<i64> {
    epoch(s).or_else(|| epoch(&format!("{s}T00:00:00Z")))
}

fn ids(path: &Path, key: &str) -> Result<std::collections::HashSet<u64>> {
    if !path.exists() {
        return Ok(Default::default());
    }
    let rows: Vec<serde_json::Value> = read_jsonl(path)?;
    Ok(rows.iter().filter_map(|r| r[key].as_u64()).collect())
}

/// Fetch runs created in [since, until) into `out`, and the jobs of the runs
/// that replay reads: those of `workflow` (a file name, id or display name)
/// when given, else those of the workflows named in `job_workflows`.
///
/// The list API returns at most 1,000 runs per query, so the range is walked
/// in `window_hours` slices. It resumes: rows already in `out` are kept, runs
/// still in progress are left for the next fetch, and `fetch-progress.json`
/// records the first window not yet complete.
#[allow(clippy::too_many_arguments)]
pub fn fetch(api: &Api, repo: &str, workflow: Option<&str>, since: &str, until: Option<&str>, window_hours: i64, job_workflows: &[String], out: &Path) -> Result<()> {
    std::fs::create_dir_all(out)?;
    let since = day_or_time(since).context("bad --since: use YYYY-MM-DD or YYYY-MM-DDTHH:MM:SSZ")?;
    let end = match until {
        Some(u) => day_or_time(u).context("bad --until")?,
        None => epoch_now(),
    };
    let list = match workflow {
        None => format!("repos/{repo}/actions/runs"),
        Some(w) if w.ends_with(".yml") || w.ends_with(".yaml") || w.chars().all(|c| c.is_ascii_digit()) => format!("repos/{repo}/actions/workflows/{w}/runs"),
        Some(w) => {
            let v = api.get(&format!("repos/{repo}/actions/workflows?per_page=100"))?;
            let found = v["workflows"].as_array().into_iter().flatten().find(|x| x["name"].as_str() == Some(w));
            let id = found.and_then(|x| x["id"].as_u64()).with_context(|| format!("no workflow named '{w}' in {repo}; pass its file name, such as ci.yml"))?;
            format!("repos/{repo}/actions/workflows/{id}/runs")
        }
    };
    let progress_path = out.join("fetch-progress.json");
    let key = format!("{repo} {list}");
    let progress: serde_json::Value = std::fs::read_to_string(&progress_path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    let mut t = match progress["next"].as_i64() {
        Some(next) if progress["key"].as_str() == Some(key.as_str()) && next > since => next,
        _ => since,
    };
    let mut have_runs = ids(&out.join("runs.jsonl"), "id")?;
    let mut have_jobs = ids(&out.join("jobs.jsonl"), "id")?;
    let append = |name: &str| std::fs::OpenOptions::new().create(true).append(true).open(out.join(name));
    let (mut runs_file, mut jobs_file) = (append("runs.jsonl")?, append("jobs.jsonl")?);
    let (mut n_runs, mut n_jobs, mut advancing) = (0, 0, true);
    while t < end {
        let next = (t + window_hours * 3600).min(end);
        let mut complete = true;
        for page in 1..=10 {
            let v = api.get(&format!("{list}?created={}..{}&per_page=100&page={page}", iso(t), iso(next - 1)))?;
            let rows = v["workflow_runs"].as_array().cloned().unwrap_or_default();
            for r in &rows {
                // A run still in progress has no outcome yet; the next fetch picks it up.
                if r["status"].as_str() != Some("completed") {
                    complete = false;
                    continue;
                }
                let run = Run {
                    id: r["id"].as_u64().unwrap_or(0),
                    name: r["name"].as_str().map(str::to_string),
                    event: r["event"].as_str().unwrap_or("").to_string(),
                    conclusion: r["conclusion"].as_str().map(str::to_string),
                    head_sha: r["head_sha"].as_str().unwrap_or("").to_string(),
                    head_branch: r["head_branch"].as_str().map(str::to_string),
                    run_attempt: r["run_attempt"].as_u64().map(|n| n as u32),
                    created_at: r["created_at"].as_str().unwrap_or("").to_string(),
                    pull_requests: r["pull_requests"]
                        .as_array()
                        .map(|a| {
                            a.iter()
                                .map(|p| PullRef {
                                    number: p["number"].as_u64().unwrap_or(0),
                                    base: p["base"]["ref"].as_str().unwrap_or("").to_string(),
                                    base_sha: p["base"]["sha"].as_str().unwrap_or("").to_string(),
                                    head_ref: p["head"]["ref"].as_str().unwrap_or("").to_string(),
                                })
                                .collect()
                        })
                        .unwrap_or_default(),
                };
                if have_runs.contains(&run.id) {
                    continue;
                }
                let wanted = (workflow.is_some() || run.name.as_ref().is_some_and(|n| job_workflows.contains(n))) && matches!(run.conclusion.as_deref(), Some("success" | "failure"));
                // Jobs first: a run row on disk means its jobs are too.
                if wanted {
                    n_jobs += fetch_jobs(api, repo, run.id, &mut have_jobs, &mut jobs_file)?;
                }
                writeln!(runs_file, "{}", serde_json::to_string(&run)?)?;
                have_runs.insert(run.id);
                n_runs += 1;
            }
            if rows.len() < 100 {
                break;
            }
            if page == 10 {
                eprintln!("gate: more than 1,000 runs in the window starting {}; rerun with a smaller --window-hours", iso(t));
            }
        }
        advancing &= complete;
        if advancing {
            std::fs::write(&progress_path, serde_json::json!({ "key": key, "next": next }).to_string() + "\n")?;
        }
        t = next;
    }
    eprintln!("gate: wrote {n_runs} new runs and {n_jobs} jobs to {}", out.display());
    Ok(())
}

fn fetch_jobs(api: &Api, repo: &str, run_id: u64, have: &mut std::collections::HashSet<u64>, out: &mut std::fs::File) -> Result<usize> {
    let mut n = 0;
    for page in 1..=5 {
        let v = api.get(&format!("repos/{repo}/actions/runs/{run_id}/jobs?filter=all&per_page=100&page={page}"))?;
        let rows = v["jobs"].as_array().cloned().unwrap_or_default();
        for j in &rows {
            let s = |k: &str| j[k].as_str().map(str::to_string);
            let job = Job {
                run_id,
                id: j["id"].as_u64().unwrap_or(0),
                name: s("name").unwrap_or_default(),
                conclusion: s("conclusion"),
                started_at: s("started_at"),
                completed_at: s("completed_at"),
                labels: j["labels"].as_array().map(|a| a.iter().filter_map(|l| l.as_str().map(str::to_string)).collect()).unwrap_or_default(),
                run_attempt: j["run_attempt"].as_u64().map(|n| n as u32),
                head_sha: s("head_sha").unwrap_or_default(),
                steps: j["steps"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .map(|st| Step {
                                name: st["name"].as_str().unwrap_or("").to_string(),
                                conclusion: st["conclusion"].as_str().map(str::to_string),
                                started_at: st["started_at"].as_str().map(str::to_string),
                                completed_at: st["completed_at"].as_str().map(str::to_string),
                            })
                            .collect()
                    })
                    .unwrap_or_default(),
            };
            if have.insert(job.id) {
                writeln!(out, "{}", serde_json::to_string(&job)?)?;
                n += 1;
            }
        }
        if rows.len() < 100 {
            break;
        }
    }
    Ok(n)
}

pub fn iso(t: i64) -> String {
    let days = t.div_euclid(86400);
    let secs = t.rem_euclid(86400);
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", secs / 3600, secs % 3600 / 60, secs % 60)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rate_limits_wait_for_the_reset_and_other_refusals_fail() {
        let h = |kv: &[(&str, &str)]| kv.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect::<Vec<_>>();
        let now = 1_000;
        assert_eq!(retry_after(403, &h(&[("x-ratelimit-remaining", "0"), ("x-ratelimit-reset", "1030")]), "", now), Some(31));
        assert_eq!(retry_after(429, &h(&[("retry-after", "7")]), "", now), Some(7));
        assert_eq!(retry_after(403, &h(&[("x-ratelimit-remaining", "12")]), "You have exceeded a secondary rate limit", now), Some(60));
        assert_eq!(retry_after(502, &[], "", now), Some(10));
        // A refusal that is not a rate limit will not change on retry.
        assert_eq!(retry_after(403, &h(&[("x-ratelimit-remaining", "12")]), "Resource not accessible", now), None);
        assert_eq!(retry_after(404, &[], "Not Found", now), None);
    }

    #[test]
    fn the_last_header_block_is_the_answer() {
        let raw = b"HTTP/1.1 301 Moved\r\nLocation: x\r\n\r\nHTTP/2 200\r\nX-RateLimit-Remaining: 59\r\n\r\n{\"a\":1}";
        let (status, headers, body) = split_response(raw);
        assert_eq!(status, 200);
        assert_eq!(headers, [("x-ratelimit-remaining".to_string(), "59".to_string())]);
        assert_eq!(body, b"{\"a\":1}");
    }

    #[test]
    fn epoch_round_trips() {
        for ts in ["2026-12-09T10:26:11Z", "2024-02-29T23:59:59Z", "1970-01-01T00:00:00Z"] {
            assert_eq!(iso(epoch(ts).unwrap()), ts);
        }
        assert_eq!(epoch("2026-12-09T10:26:11Z").unwrap() - epoch("2026-12-09T10:25:11Z").unwrap(), 60);
    }
}
