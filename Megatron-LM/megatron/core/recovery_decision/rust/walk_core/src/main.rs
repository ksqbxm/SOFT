// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

//! The measurement CLI over the walk_core lib (the lib is the single
//! implementation; this shell only parses the task document and prints the
//! emitted prefix — every byte the differential harness compares).

use std::process::exit;

use walk_core::{serde_hack, Tables, Stream};

fn factor_grid(document: &serde_hack::Value) -> (Vec<f64>, Vec<f64>) {
    // The credit-corrected factor arrives as the shared step grid
    // ("erl_q"/"erl_f"); a bare scalar "erl_lb" (the pre-credit task
    // format) degenerates to the constant grid, which reproduces the old
    // bound arithmetic bit-for-bit.
    let has_grid = match document {
        serde_hack::Value::Obj(map) => map.contains_key("erl_q"),
        _ => false,
    };
    if has_grid {
        let q: Vec<f64> = document
            .get_array("erl_q")
            .into_iter()
            .map(|v| v.as_f64())
            .collect();
        let f: Vec<f64> = document
            .get_array("erl_f")
            .into_iter()
            .map(|v| v.as_f64())
            .collect();
        return (q, f);
    }
    let constant = document.get_f64("erl_lb");
    (vec![0.0], vec![constant])
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 2 && args[1] == "--split" {
        // Debug probe: --split total c0 c1 ... -> largest-remainder split.
        let total: usize = args[2].parse().unwrap();
        let caps: Vec<f64> = args[3..].iter().map(|v| v.parse().unwrap()).collect();
        let sum: f64 = caps.iter().sum();
        let exact: Vec<f64> = caps.iter().map(|c| total as f64 * c / sum).collect();
        eprintln!("sum={:?} exact={:?} fracs={:?}", sum, exact, exact.iter().map(|e| e - e.floor()).collect::<Vec<_>>());
        let counts = walk_core::largest_remainder_split(&caps, total);
        println!("{:?}", counts);
        return;
    }
    if args.len() > 2 && args[1] == "--classes" {
        // Ledger pricing probe: walk the trie closing every class WITHOUT
        // member enumeration; one JSON line per class. The Python probe
        // (measure_ledger_pricing.py) compares these against the Python
        // class machinery bit-for-bit.
        let document: serde_hack::Value =
            match serde_hack::parse(&std::fs::read_to_string(&args[2]).unwrap()) {
                Ok(value) => value,
                Err(error) => {
                    eprintln!("bad task: {error}");
                    exit(2);
                }
            };
        let max_states: usize = std::env::args()
            .nth(3)
            .and_then(|v| v.parse().ok())
            .unwrap_or(50_000_000);
        let num_ranks = document.get_u64("num_ranks") as usize;
        let num_layers = document.get_u64("num_layers") as usize;
        let microbatches = document.get_u64("microbatches") as usize;
        let sizes: Vec<usize> = document
            .get_array("sizes")
            .into_iter()
            .map(|v| v.as_u64() as usize)
            .collect();
        let unit: Vec<f64> = document
            .get_array("unit")
            .into_iter()
            .map(|v| v.as_f64())
            .collect();
        let (erl_q, erl_f) = factor_grid(&document);
        let tables = Tables {
            unit,
            ceiling: document.get_f64("ceiling"),
            erl_q,
            erl_f,
            micro_batch_size: document.get_f64_opt("micro_batch_size").unwrap_or(1.0),
        };
        let mut stream = Stream::new(num_ranks, num_layers, microbatches, &sizes, tables);
        let mut stdout = std::io::BufWriter::new(std::io::stdout().lock());
        let mut closed = 0usize;
        let exhausted = stream.walk_classes(max_states, |node, info| {
            closed += 1;
            let keys: Vec<String> = node
                .iter()
                .map(|key| {
                    let pairs: Vec<String> = key
                        .1
                        .iter()
                        .map(|(size, layers)| format!("[{size},{layers}]"))
                        .collect();
                    format!("({},{})", key.0, pairs.join(","))
                })
                .map(|key| format!("{key:?}"))
                .collect();
            writeln!(
                stdout,
                "{{\"keys\":[{}],\"k\":{},\"count\":{},\"bound_bits\":\"{:016x}\",\"no_ties\":{},\"max_level\":{},\"sum_level\":{}}}",
                keys.join(","),
                info.k,
                info.count,
                info.class_bound.to_bits(),
                info.no_ties,
                info.max_level_tuples,
                info.sum_level_tuples
            )
            .is_ok()
        });
        use std::io::Write;
        let _ = writeln!(stdout, "{{\"walk_exhausted\":{exhausted},\"classes\":{closed}}}");
        eprintln!("states seen: {}", stream.states_seen());
        return;
    }
    if args.len() < 3 {
        eprintln!("usage: walk_core --drain <task.json> | --classes <task.json> [max_states]");
        exit(2);
    }
    let document: serde_hack::Value = match serde_hack::parse(&std::fs::read_to_string(&args[2]).unwrap()) {
        Ok(value) => value,
        Err(error) => {
            eprintln!("bad task: {error}");
            exit(2);
        }
    };
    let threads: usize = std::env::args()
        .nth(3)
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let num_ranks = document.get_u64("num_ranks") as usize;
    let num_layers = document.get_u64("num_layers") as usize;
    let microbatches = document.get_u64("microbatches") as usize;
    let theta = document.get_f64("theta");
    let max_members = document.get_u64("max_members") as usize;
    let sizes: Vec<usize> = document
        .get_array("sizes")
        .into_iter()
        .map(|v| v.as_u64() as usize)
        .collect();
    let unit: Vec<f64> = document
        .get_array("unit")
        .into_iter()
        .map(|v| v.as_f64())
        .collect();
    let ceiling = document.get_f64("ceiling");
    let (erl_q, erl_f) = factor_grid(&document);
    let micro_batch_size = document.get_f64_opt("micro_batch_size").unwrap_or(1.0);
    let tables = Tables { unit, ceiling, erl_q, erl_f, micro_batch_size };
    let mut stream = Stream::new(num_ranks, num_layers, microbatches, &sizes, tables.clone());
    let stop = if theta.is_finite() { Some(theta) } else { None };
    // `threads` is accepted and inert: the intra-class parallel closure was
    // deleted with the interval ledger (its only firing case — giant classes
    // — is now the O(1) no-tie path); the differential harness still walks
    // the {1,2,4} matrix as a determinism assertion.
    let _ = threads;
    // The class retention cap is output-identical for this bounded drain
    // (the CLI emits at most max_members rows).
    stream.class_keep = Some(max_members);
    let mut count = 0usize;
    while count < max_members {
        if !stream.next_member(stop) {
            break;
        }
        count += 1;
    }
    // The emitted prefix: bound bit pattern + bound + canonical member key +
    // the shape profiles — every byte the differential harness compares.
    let mut out = String::new();
    for position in 0..count as u64 {
        let (key, bound, shape) = stream
            .emitted_row_full(position)
            .expect("emitted row within count");
        // The normalized key string both sides derive identically:
        // dp | negated ranks | sequences of (len:sizes:cut).
        let key_str = format!(
            "{}|{}|{}",
            key.0,
            key.1.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","),
            key.2
                .iter()
                .map(|seq| {
                    seq.iter()
                        .map(|ck| {
                            format!(
                                "{}:{}:{}",
                                ck.0,
                                ck.1.iter().map(|x| x.to_string()).collect::<Vec<_>>().join("."),
                                ck.2.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(".")
                            )
                        })
                        .collect::<Vec<_>>()
                        .join(";")
                })
                .collect::<Vec<_>>()
                .join(";")
        );
        let profiles: Vec<String> = shape
            .profiles
            .iter()
            .map(|p| {
                format!(
                    "{}/{}",
                    p.sizes.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(","),
                    p.cut.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(",")
                )
            })
            .collect();
        out.push_str(&format!(
            "{:016x} {} {} | {}\n",
            bound.to_bits(),
            bound,
            key_str,
            profiles.join(" ; ")
        ));
    }
    print!("{out}");
}