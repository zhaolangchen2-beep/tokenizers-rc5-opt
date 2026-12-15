"""Expose worker placement and Qwen shard size in the isolated benchmark source."""
from pathlib import Path
import sys

root = Path(sys.argv[1]) / "tokenizers/tk-encode/src"
parallel = root / "utils/parallelism.rs"
pipeline = root / "tokenizer/pipeline/parallel.rs"


def replace(path, old, new):
    source = path.read_text()
    if source.count(old) != 1:
        raise ValueError(f"Missing or repeated anchor in {path}: {old}")
    path.write_text(source.replace(old, new))


replace(parallel, "    let num_threads = num_threads();", """    let num_threads = std::env::var("HF_BENCH_WORKERS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&count| count >= 2)
        .unwrap_or_else(num_threads);""")
replace(parallel, """    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .thread_name(|i| format!("tk-encode-{i}"))
        .build()
        .ok()?;""", """    let mut builder = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .thread_name(|i| format!("tk-encode-{i}"));
    #[cfg(target_os = "linux")]
    if let Ok(order) = std::env::var("HF_BENCH_WORKER_CPUS") {
        let cpus: Vec<usize> = order.split(',').map(|cpu| cpu.parse().unwrap()).collect();
        assert!(num_threads <= cpus.len());
        // SAFETY: the destination is a properly sized cpu_set_t.
        let mut allowed: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        let size = std::mem::size_of::<libc::cpu_set_t>();
        assert_eq!(unsafe { libc::sched_getaffinity(0, size, &mut allowed) }, 0);
        for &cpu in &cpus[..num_threads] {
            assert!(cpu < libc::CPU_SETSIZE as usize);
            assert!(unsafe { libc::CPU_ISSET(cpu, &allowed) });
        }
        builder = builder.start_handler(move |worker| {
            let mut mask: libc::cpu_set_t = unsafe { std::mem::zeroed() };
            unsafe { libc::CPU_SET(cpus[worker], &mut mask) };
            assert_eq!(unsafe { libc::sched_setaffinity(0, size, &mask) }, 0);
        });
    }
    let pool = builder.build().ok()?;""")
replace(pipeline, "    let parts = (pool.current_num_threads() * 3).min(text.len().div_ceil(48 * 1024));",
        """    static SHARD_BYTES: OnceLock<usize> = OnceLock::new();
    let shard_bytes = *SHARD_BYTES.get_or_init(|| {
        std::env::var("HF_BENCH_QWEN_KIB")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|&kib| (16..=192).contains(&kib))
            .unwrap_or(48) * 1024
    });
    let parts = (pool.current_num_threads() * 3).min(text.len().div_ceil(shard_bytes));""")
