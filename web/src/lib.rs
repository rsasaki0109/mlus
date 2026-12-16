//! WebAssembly bridge for the GitHub Pages playground.
//!
//! The browser owns a *simulated* clock, GPUs and workers. Every admission
//! decision, reservation size and profile update is delegated to the same
//! `mlus` library functions the daemon uses. Nothing here touches real GPUs.
//!
//! ABI (no wasm-bindgen): the host writes UTF-8 JSON into memory obtained from
//! `mlus_alloc`, calls `mlus_call(ptr, len)`, and reads the JSON answer at the
//! returned pointer with length `mlus_result_len()`.
use mlus::checkpoint::{accept_handoff, scheduling_request, CheckpointReport};
use mlus::profiles::{choose_profiled_gpu, demand, MemoryReport, Profiles, PROFILE_HEADROOM_MIB};
use mlus::{available_mib, queue_order, Gpu, Job};
use serde::Deserialize;
use serde_json::{json, Value};
use std::cell::RefCell;

#[derive(Deserialize)]
struct World {
    gpus: Vec<Gpu>,
    jobs: Vec<Job>,
    #[serde(default)]
    profiles: Profiles,
    margin_mib: u64,
}

/// One pass of the daemon's admission loop (see `serve` in src/main.rs),
/// minus process spawning and persistence.
fn schedule(mut w: World) -> Value {
    let mut started = vec![];
    for i in queue_order(&w.jobs) {
        let is_resume = w.jobs[i].state == "waiting_resume";
        let request = scheduling_request(&w.jobs[i]);
        let candidates: Vec<Gpu> = w
            .gpus
            .iter()
            .filter(|g| !is_resume || Some(&g.uuid) == w.jobs[i].gpu.as_ref())
            .cloned()
            .collect();
        if candidates.is_empty() {
            w.jobs[i].message =
                "waiting for previously assigned GPU UUID to become available".into();
            continue;
        }
        if !candidates
            .iter()
            .any(|g| demand(&request, g, &w.profiles) <= g.total_mib.saturating_sub(w.margin_mib))
        {
            w.jobs[i].state = "rejected".into();
            w.jobs[i].message = "updated profile exceeds every GPU capacity minus margin".into();
            continue;
        }
        match choose_profiled_gpu(&candidates, &w.jobs, &request, &w.profiles, w.margin_mib) {
            Some(p) => {
                let uuid = candidates[p.gpu_index].uuid.clone();
                let job = &mut w.jobs[i];
                job.state = "running".into();
                job.attempts += 1;
                job.exit_code = None;
                job.memory_report = None;
                job.report_error = None;
                job.reservation_mib = p.reservation_mib;
                job.gpu = Some(uuid);
                job.message = "admitted; reservation is advisory".into();
                started.push(job.id);
            }
            None => {
                let need: Vec<u64> = candidates
                    .iter()
                    .map(|g| demand(&request, g, &w.profiles))
                    .collect();
                w.jobs[i].message = format!(
                    "waiting: needs {} MiB, free after reservations {} MiB",
                    need.iter().min().unwrap_or(&0),
                    candidates
                        .iter()
                        .map(|g| available_mib(g, &w.jobs, w.margin_mib))
                        .max()
                        .unwrap_or(0)
                );
            }
        }
    }
    let available: Vec<u64> = w
        .gpus
        .iter()
        .map(|g| available_mib(g, &w.jobs, w.margin_mib))
        .collect();
    let order: Vec<u64> = queue_order(&w.jobs).iter().map(|&i| w.jobs[i].id).collect();
    json!({"jobs": w.jobs, "started": started, "available_mib": available, "queue": order})
}

fn dispatch(input: &str) -> Result<Value, String> {
    let v: Value = serde_json::from_str(input).map_err(|e| e.to_string())?;
    let op = v["op"].as_str().ok_or("missing op")?;
    let arg = |k: &str| v.get(k).cloned().unwrap_or(Value::Null);
    let parse = |k: &str| -> Result<Value, String> { Ok(arg(k)) };
    match op {
        "schedule" => {
            let w: World = serde_json::from_value(parse("world")?).map_err(|e| e.to_string())?;
            Ok(schedule(w))
        }
        "observe" => {
            // Worker exited and wrote a cooperative memory report.
            let mut profiles: Profiles =
                serde_json::from_value(arg("profiles")).map_err(|e| e.to_string())?;
            let key = v["key"].as_str().ok_or("missing key")?;
            let gpu = v["gpu"].as_str().ok_or("missing gpu")?;
            let report: MemoryReport =
                serde_json::from_value(arg("report")).map_err(|e| e.to_string())?;
            let attempted = v["attempted_reservation_mib"].as_u64().unwrap_or(0);
            profiles
                .entry(key.into())
                .or_default()
                .entry(gpu.into())
                .or_default()
                .observe(&report, attempted);
            Ok(json!({"profiles": profiles}))
        }
        "checkpoint" => {
            // Worker exited with code 75 after saving state.
            let mut job: Job = serde_json::from_value(arg("job")).map_err(|e| e.to_string())?;
            let report: CheckpointReport =
                serde_json::from_value(arg("report")).map_err(|e| e.to_string())?;
            let ticket = v["ticket"].as_u64().unwrap_or(0);
            accept_handoff(&mut job, report, ticket);
            Ok(json!({"job": job}))
        }
        "info" => Ok(json!({
            "version": env!("CARGO_PKG_VERSION"),
            "profile_headroom_mib": PROFILE_HEADROOM_MIB,
            "checkpoint_exit_code": mlus::checkpoint::CHECKPOINT_EXIT_CODE,
        })),
        _ => Err(format!("unknown op {op}")),
    }
}

thread_local! {
    static RESULT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[no_mangle]
pub extern "C" fn mlus_alloc(len: usize) -> *mut u8 {
    let mut buf = Vec::<u8>::with_capacity(len);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

/// # Safety
/// `ptr`/`len` must come from a prior `mlus_alloc(len)` call.
#[no_mangle]
pub unsafe extern "C" fn mlus_free(ptr: *mut u8, len: usize) {
    drop(Vec::from_raw_parts(ptr, 0, len));
}

/// # Safety
/// `ptr` must point to `len` initialized bytes from `mlus_alloc`.
#[no_mangle]
pub unsafe extern "C" fn mlus_call(ptr: *const u8, len: usize) -> *const u8 {
    let input = std::str::from_utf8(std::slice::from_raw_parts(ptr, len)).unwrap_or("");
    let out = match dispatch(input) {
        Ok(v) => json!({"ok": v}),
        Err(e) => json!({"error": e}),
    };
    RESULT.with(|r| {
        let mut r = r.borrow_mut();
        *r = serde_json::to_vec(&out).unwrap_or_default();
        r.as_ptr()
    })
}

#[no_mangle]
pub extern "C" fn mlus_result_len() -> usize {
    RESULT.with(|r| r.borrow().len())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn job(id: u64, mib: u64, priority: i32) -> Value {
        json!({"id":id,"request":{"command":["sim"],"vram_mib":mib,"priority":priority,"profile":null,"cooperative":false},
        "state":"queued","gpu":null,"pid":null,"exit_code":null,"message":"","reservation_mib":0,
        "memory_report":null,"report_error":null,"attempts":0,"queue_ticket":id,"checkpoint":null})
    }
    #[test]
    fn schedules_like_the_daemon() {
        let input = json!({"op":"schedule","world":{"margin_mib":512,
            "gpus":[{"uuid":"A","total_mib":8192,"used_mib":0,"utilization":0},
                    {"uuid":"B","total_mib":12288,"used_mib":0,"utilization":0}],
            "jobs":[job(1,7000,0),job(2,11000,0),job(3,7000,5)]}});
        let out = dispatch(&input.to_string()).unwrap();
        // Priority 5 takes best-fit GPU A, FIFO job 1 then fits only on B,
        // so the 11000 MiB job waits for capacity.
        assert_eq!(out["started"], json!([3, 1]));
        assert_eq!(out["jobs"][1]["state"], "queued");
        assert_eq!(out["jobs"][2]["gpu"], "A");
    }
    #[test]
    fn profile_raises_reservation() {
        let out = dispatch(&json!({"op":"observe","profiles":{},"key":"m","gpu":"A",
            "attempted_reservation_mib":7000,
            "report":{"schema_version":1,"measurement":"simulation","outcome":"success","peak_allocated_mib":7400,"peak_reserved_mib":7500}}).to_string()).unwrap();
        assert_eq!(out["profiles"]["m"]["A"]["peak_reserved_mib"], 7500);
    }
}
