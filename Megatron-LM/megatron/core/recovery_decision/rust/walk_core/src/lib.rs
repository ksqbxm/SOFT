// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

//! M1: the member-stream kernel (K2 trie expansion + K3 member enumeration +
//! K4 emission merge + K5 bound evaluation), ported 1:1 from
//! `megatron/core/recovery_decision/{quotient,bounds,shape_space}.py`.
//!
//! Bit-exactness contract: pure f64 scalar arithmetic in the SAME operation
//! order as Python; comparisons through `cmp_f` (partial_cmp — matching
//! Python's ±0-equal ordering; the domain proof excludes NaN). The Python
//! differential harness (`measure_rust_differential.py`) pins identity by
//! bound BIT PATTERN and canonical member key.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

const NEG_INF: f64 = f64::NEG_INFINITY;
const FP_SLACK: f64 = 1.0 + 1e-6;
const RATE_FP_PAD: f64 = 1.0 + 1e-12;

// The candidate-pool spec (real-model-search phase 2): a stage's TP size is
// at most 8, a replica spans at most 8 stages, and a shape carries at least
// 2 replicas (the cardinality-1 instantiation of "a certified target must
// be recoverable after the next failure"). Module constants, not flags —
// there is no unconstrained path. Mirrored by the Python module constants
// `shape_space.{MAX_TP_SIZE, MAX_STAGES, MIN_REPLICAS}`; the differential
// harness pins the two faces together.
pub const MAX_TP_SIZE: usize = 8;
pub const MAX_STAGES: usize = 8;
pub const MIN_PARTS: usize = 2;

fn cmp_f(a: &f64, b: &f64) -> Ordering {
    a.partial_cmp(b).unwrap()
}

type Pair = (usize, usize); // (tp_size, layer_count)

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct CanonicalKey(pub usize, pub Vec<usize>, pub Vec<usize>); // (len(sizes), sizes, cut)

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct FoldKey(pub usize, pub Vec<Pair>); // (rank value, non-decreasing stage pairs)

impl PartialOrd for FoldKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for FoldKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.cmp(&other.0).then_with(|| self.1.cmp(&other.1))
    }
}

// -- tables (the RateTables port) ------------------------------------------

#[derive(Clone)]
pub struct Tables {
    pub unit: Vec<f64>, // stage_unit_lb, index = tp size (0 unused)
    /// The credit-corrected erl factor as a step grid over the bound's own
    /// q_ub: `erl_q` ascending (starting at 0.0), `erl_f` non-increasing.
    /// `erl_factor(q)` serves `erl_f[i]` for the largest `erl_q[i] <= q` —
    /// the left endpoint of q's interval, which dominates the exact factor
    /// everywhere (the exact factor is non-increasing in q). The grid is
    /// built on the Python side (bounds.erl_factor_grid) and shared with the
    /// eager scan, so the kernel's bounds stay bit-equal to the reference.
    /// Under `r_const == 0` the grid is the constant MTTF and every bound is
    /// bit-identical to the pre-credit scalar factor.
    pub erl_q: Vec<f64>,
    pub erl_f: Vec<f64>,
    /// Effective training samples one microbatch carries. The roofline terms
    /// below come out of ``total_microbatches / bottleneck`` — MICROBATCH
    /// SLOTS per second — and scale by this to reach the package's
    /// SAMPLES-per-second unit. 1.0 reproduces the iteration-rate
    /// arithmetic exactly.
    pub micro_batch_size: f64,
}

impl Tables {
    /// The credit-corrected erl factor at one q_ub (step-down lookup).
    pub fn erl_factor(&self, q_ub: f64) -> f64 {
        // partition_point: first index whose q is NOT <= q_ub; the step is
        // the one before it. Matches bounds.erl_factor_at exactly.
        let idx = self.erl_q.partition_point(|&q| q <= q_ub);
        self.erl_f[idx.saturating_sub(1).min(self.erl_f.len() - 1)]
    }
}

#[derive(Clone)]
struct RateTables {
    num_layers: usize,
    max_k: usize,
    max_parts: usize,
    unit: Vec<f64>,
    pairs: Vec<Pair>,
    // f_cap[v][l][k]: minimal max-stage-cost over at most k stages (the
    // prefix-min of the exact-k table). The collapsed face every reader
    // used before the stage-budget propagation IS f_cap[..][..][max_k].
    f_cap: Vec<Vec<Vec<f64>>>,
    best_all: Vec<Vec<f64>>,
    completion_at_least: Vec<Vec<Vec<f64>>>, // gf[value][parts][min_value]
    cost_memo: std::collections::HashMap<(usize, usize, Vec<Pair>, usize), f64>,
    rate_memo: std::collections::HashMap<(usize, usize, Vec<Pair>, usize), f64>,
    // capacity_completion tables keyed by the time budget's bit pattern
    // (per armed drain one budget; an incumbent update re-keys).
    capacity_cache: std::collections::HashMap<u64, Vec<Vec<Vec<i64>>>>,
}

impl RateTables {
    fn new(
        num_ranks: usize,
        num_layers: usize,
        total_microbatches: usize,
        sizes: &[usize],
        tables: &Tables,
    ) -> Self {
        let inf = f64::INFINITY;
        let mut unit = vec![0.0; num_ranks + 1];
        for (tp, value) in tables.unit.iter().enumerate() {
            if tp < unit.len() {
                unit[tp] = *value;
            }
        }
        // The caller passes a size SET; sort defensively anyway — the DP's
        // `break` on `size > ranks` and the lex `pairs` grid both assume the
        // ascending order the Python reference builds with sorted().
        let mut ordered_sizes: Vec<usize> = sizes
            .iter()
            .copied()
            .filter(|s| (1..=num_ranks).contains(s) && *s <= MAX_TP_SIZE)
            .collect();
        ordered_sizes.sort_unstable();
        // f[v][l]: minimal max-stage-cost of a dims-ok folded profile over
        // at most MAX_STAGES stages (the pool spec). Computed per exact
        // stage count k, then collapsed — identical values to the uncapped
        // table whenever min(v, l) <= MAX_STAGES, so the differential grids
        // are bit-unmoved.
        let max_k = MAX_STAGES.min(num_layers).min(num_ranks);
        let mut fk = vec![vec![vec![inf; max_k + 1]; num_layers + 1]; num_ranks + 1];
        fk[0][0][0] = 0.0;
        for ranks in 1..=num_ranks {
            for layers in 1..=num_layers {
                for k in 1..=max_k {
                    let mut best = inf;
                    for &size in &ordered_sizes {
                        if size > ranks {
                            break;
                        }
                        let unit_cost = unit[size];
                        let previous = &fk[ranks - size];
                        for stage_layers in 1..=layers {
                            let candidate0 = previous[layers - stage_layers][k - 1];
                            if candidate0 >= best {
                                continue;
                            }
                            let cost = (stage_layers as f64) * unit_cost;
                            if cost >= best {
                                break;
                            }
                            let mut candidate = candidate0;
                            if cost > candidate {
                                candidate = cost;
                            }
                            best = candidate;
                        }
                    }
                    fk[ranks][layers][k] = best;
                }
            }
        }
        // The prefix-min over the stage count: f_cap[v][l][k] dominates the
        // exact-k table for every k' <= k, and f_cap[..][..][max_k] is the
        // collapsed face bit-for-bit (the same mins, chained).
        let f_cap: Vec<Vec<Vec<f64>>> = fk
            .iter()
            .map(|by_layers| {
                by_layers
                    .iter()
                    .map(|column| {
                        let mut chained = vec![inf; column.len()];
                        let mut running = inf;
                        for (k, &value) in column.iter().enumerate() {
                            if value < running {
                                running = value;
                            }
                            chained[k] = running;
                        }
                        chained
                    })
                    .collect()
            })
            .collect();
        let mut best_rate = vec![0.0; num_ranks + 1];
        let best_all: Vec<Vec<f64>> = (0..=num_ranks)
            .map(|v| {
                (0..=num_layers)
                    .map(|l| {
                        if v == 0 {
                            return 0.0;
                        }
                        let cost = f_cap[v][l][max_k];
                        if cost == inf {
                            0.0
                        } else if cost == 0.0 {
                            inf
                        } else {
                            1.0 / cost
                        }
                    })
                    .collect()
            })
            .collect();
        for v in 1..=num_ranks {
            best_rate[v] = best_all[v][num_layers];
        }
        let pairs: Vec<Pair> = ordered_sizes
            .iter()
            .flat_map(|&size| (1..=num_layers).map(move |l| (size, l)))
            .collect();
        let max_parts = num_ranks.min(total_microbatches);
        // gf[value][parts][min_value]
        let mut gf = vec![
            vec![vec![NEG_INF; num_ranks + 2]; max_parts + 1];
            num_ranks + 1
        ];
        for min_value in (1..=num_ranks).rev() {
            let rate_m = best_rate[min_value];
            for value in 0..=num_ranks {
                for parts in 0..=max_parts {
                    let mut best = gf[value][parts][min_value + 1];
                    if value == 0 {
                        best = best.max(0.0);
                    } else if parts >= 1 && min_value <= value && rate_m > 0.0 {
                        let rest = gf[value - min_value][parts - 1][min_value];
                        if rest > NEG_INF && rate_m + rest > best {
                            best = rate_m + rest;
                        }
                    }
                    gf[value][parts][min_value] = best;
                }
            }
        }
        RateTables {
            num_layers,
            max_k,
            max_parts,
            unit,
            pairs,
            f_cap,
            best_all,
            completion_at_least: gf,
            cost_memo: std::collections::HashMap::new(),
            rate_memo: std::collections::HashMap::new(),
            capacity_cache: std::collections::HashMap::new(),
        }
    }

    fn constrained_walk(&mut self, ranks: usize, layers: usize, floor: &[Pair], k_budget: usize) -> f64 {
        let key = (ranks, layers, floor.to_vec(), k_budget);
        if let Some(memo) = self.cost_memo.get(&key) {
            return *memo;
        }
        // The stage budget: a profile of a nonzero grid needs at least one
        // stage, so an exhausted budget is infeasible (the caller's state
        // cannot complete within the pool's MAX_STAGES cap).
        if k_budget == 0 {
            self.cost_memo.insert(key, f64::INFINITY);
            return f64::INFINITY;
        }
        let inf = f64::INFINITY;
        let first = floor[0];
        let rest = &floor[1..];
        let mut best = inf;
        let pairs = self.pairs.clone();
        for &pair in &pairs {
            if pair < first {
                continue;
            }
            let (size, stage_layers) = pair;
            if size > ranks || stage_layers > layers {
                continue;
            }
            let cost = (stage_layers as f64) * self.unit[size];
            if size == ranks && stage_layers == layers {
                if cost < best {
                    best = cost;
                }
            } else if size < ranks && stage_layers < layers {
                let tail = if pair > first || rest.is_empty() {
                    self.f_cap[ranks - size][layers - stage_layers]
                        [(k_budget - 1).min(self.max_k)]
                } else {
                    self.constrained_walk(ranks - size, layers - stage_layers, rest, k_budget - 1)
                };
                if tail == inf {
                    continue;
                }
                let candidate = cost.max(tail);
                if candidate < best {
                    best = candidate;
                }
            }
        }
        self.cost_memo.insert(key, best);
        best
    }

    fn best_rate_at_least(
        &mut self,
        value: usize,
        stages: &[Pair],
        layers: usize,
        k_budget: usize,
    ) -> f64 {
        // The k-budget face: min over k' <= k_budget (the prefix-min
        // table); `k_budget >= max_k` IS the old collapsed face bit-for-bit.
        if value == 0 || value >= self.best_all.len() {
            return 0.0;
        }
        if stages.is_empty() {
            let cost = self.f_cap[value][layers][k_budget.min(self.max_k)];
            return if cost == f64::INFINITY {
                0.0
            } else if cost == 0.0 {
                f64::INFINITY
            } else {
                1.0 / cost
            };
        }
        let key = (value, layers, stages.to_vec(), k_budget);
        if let Some(memo) = self.rate_memo.get(&key) {
            return *memo;
        }
        let floor = stages.to_vec();
        let cost = self.constrained_walk(value, layers, &floor, k_budget);
        let memo = if cost == f64::INFINITY {
            0.0
        } else if cost == 0.0 {
            f64::INFINITY
        } else {
            1.0 / cost
        };
        self.rate_memo.insert(key, memo);
        memo
    }

    fn completion_at_least(&self, value: usize, parts: usize, min_part: usize) -> f64 {
        if value == 0 {
            return 0.0;
        }
        if parts == 0 || min_part > value {
            return NEG_INF;
        }
        let min_part = min_part.max(1);
        self.completion_at_least[value][parts][min_part]
    }

    /// The integer-capacity completion of one time budget: the maximal
    /// ``sum(floor(T / t_r))`` over future replicas of at most ``parts``
    /// ranks-completing parts, each of rank value >= ``min_part`` (the
    /// canonical order's constraint — the same shape as ``gf``, with the
    /// rate-sum edge weight swapped for the floor capacity and every part
    /// priced at its CHEAPEST possible time ``f[v][L]``). A NECESSARY
    /// condition only: looser than any pinned split rule, which is exactly
    /// what makes pruning by it sound.
    fn capacity_completion(
        &mut self,
        value: usize,
        parts: usize,
        min_part: usize,
        t_budget: f64,
    ) -> u64 {
        if value == 0 {
            return 0;
        }
        if parts == 0 || min_part > value {
            return 0;
        }
        let key = t_budget.to_bits();
        if !self.capacity_cache.contains_key(&key) {
            let table = self.build_capacity_table(t_budget);
            self.capacity_cache.insert(key, table);
        }
        let capacity = self.capacity_cache[&key][value][parts.min(self.max_parts)][min_part.max(1)];
        capacity.max(0) as u64
    }

    fn build_capacity_table(&self, t_budget: f64) -> Vec<Vec<Vec<i64>>> {
        // cap[value][parts][min_value], mirroring gf's recurrence with the
        // floor capacity weight; -1 is gf's NEG_INF role (no partition
        // totals the ranks exactly — a zero there would fabricate
        // partitions that leave ranks unassigned).
        let num_ranks = self.f_cap.len() - 1;
        let mut weights = vec![0i64; num_ranks + 1];
        for value in 1..=num_ranks {
            let cheapest = self.f_cap[value][self.num_layers][self.max_k];
            weights[value] = (t_budget / cheapest).floor() as i64;
        }
        let mut cap = vec![vec![vec![-1i64; num_ranks + 2]; self.max_parts + 1]; num_ranks + 1];
        for min_value in (1..=num_ranks).rev() {
            let weight = weights[min_value];
            for value in 0..=num_ranks {
                for parts in 0..=self.max_parts {
                    // skip this part size (the minimum advances), or take
                    // one part of it (a part is spent, the minimum holds)
                    let mut best = cap[value][parts][min_value + 1];
                    if value == 0 {
                        best = best.max(0);
                    } else if parts >= 1 && min_value <= value {
                        let rest = cap[value - min_value][parts - 1][min_value];
                        if rest >= 0 && weight + rest > best {
                            best = weight + rest;
                        }
                    }
                    cap[value][parts][min_value] = best;
                }
            }
        }
        cap
    }

    fn pair_successor(&self, pair: Pair) -> Option<Pair> {
        let index = self.pairs.partition_point(|&p| p <= pair);
        self.pairs.get(index).copied()
    }
}

// -- bound arithmetic (the bounds port) -------------------------------------

fn folded_time(key: &FoldKey, tables: &Tables) -> f64 {
    key.1.iter()
        .map(|&(size, layers)| (layers as f64) * tables.unit[size])
        .fold(f64::NEG_INFINITY, f64::max)
}

fn folded_rate(key: &FoldKey, tables: &Tables) -> f64 {
    let time = folded_time(key, tables);
    if time == 0.0 {
        f64::INFINITY
    } else if time.is_infinite() {
        0.0
    } else {
        1.0 / time
    }
}

fn rate_utility_ub(rate_sum: f64, tables: &Tables) -> f64 {
    if !(rate_sum > 0.0) {
        return f64::INFINITY;
    }
    // The rate face is slots/s; scale to samples/s, then apply the
    // credit-corrected factor at the resulting q_ub.
    let q_ub = rate_sum * tables.micro_batch_size;
    q_ub * tables.erl_factor(q_ub) * FP_SLACK * RATE_FP_PAD
}

// CPython 3.12's builtin `sum()` uses Neumaier-compensated accumulation for
// float inputs — the plain fold differs in the last ulp, and the split (hence
// every member bound) moves with it. This is the exact same algorithm.
fn neumaier_sum(values: &[f64]) -> f64 {
    let mut sum = 0.0f64;
    let mut compensation = 0.0f64;
    for &value in values {
        let t = sum + value;
        if sum.abs() >= value.abs() {
            compensation += (sum - t) + value;
        } else {
            compensation += (value - t) + sum;
        }
        sum = t;
    }
    sum + compensation
}

pub fn largest_remainder_split(capacities: &[f64], total: usize) -> Vec<usize> {
    let total_f = total as f64;
    let sum: f64 = neumaier_sum(capacities);
    let exact: Vec<f64> = capacities.iter().map(|c| total_f * c / sum).collect();
    let mut counts: Vec<usize> = exact
        .iter()
        .map(|value| 1usize.max(value.floor() as usize))
        .collect();
    let assigned: usize = counts.iter().sum();
    let mut remainder = total as isize - assigned as isize;
    let mut order: Vec<usize> = (0..capacities.len()).collect();
    order.sort_by(|&a, &b| {
        let fa = exact[a] - exact[a].floor();
        let fb = exact[b] - exact[b].floor();
        fb.partial_cmp(&fa)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    if remainder >= 0 {
        for &index in order.iter().take(remainder as usize) {
            counts[index] += 1;
        }
    } else {
        for &index in order.iter().rev() {
            while remainder < 0 && counts[index] > 1 {
                counts[index] -= 1;
                remainder += 1;
            }
        }
    }
    counts
}

fn q_post_ub(
    profiles: &[ReplicaProfile],
    total_microbatches: usize,
    tables: &Tables,
) -> f64 {
    let capacities: Vec<f64> = profiles
        .iter()
        .map(|p| {
            let ratio: f64 = p
                .cut
                .iter()
                .zip(p.sizes.iter())
                .map(|(&l, &s)| l as f64 / s as f64)
                .fold(f64::NEG_INFINITY, f64::max);
            1.0 / ratio
        })
        .collect();
    let microbatches = largest_remainder_split(&capacities, total_microbatches);
    let bottleneck = microbatches
        .iter()
        .zip(profiles.iter())
        .map(|(&count, profile)| {
            let stage_time: f64 = profile
                .cut
                .iter()
                .zip(profile.sizes.iter())
                .map(|(&l, &s)| l as f64 * tables.unit[s])
                .fold(f64::NEG_INFINITY, f64::max);
            count as f64 * stage_time
        })
        .fold(f64::NEG_INFINITY, f64::max);
    if !bottleneck.is_finite() || bottleneck <= 0.0 {
        return f64::INFINITY;
    }
    (total_microbatches as f64) * tables.micro_batch_size / bottleneck
}

fn utility_ub(
    profiles: &[ReplicaProfile],
    total_microbatches: usize,
    tables: &Tables,
) -> f64 {
    let q_ub = q_post_ub(profiles, total_microbatches, tables);
    q_ub * tables.erl_factor(q_ub) * FP_SLACK
}

// -- class bounds (the interval ledger's port of quotient.py) ----------------
//
// The ledger's no-tie fast path prices a whole class without enumerating a
// single member: `class_utility_ub` (the worst-admissible bound over every
// member) IS every member's own bound bit-for-bit when the capacity shares'
// fractional parts are pairwise distinct (the tie-break cannot fire, so the
// pinned split — and hence the bottleneck and the bound — is invariant under
// the capacity vector's order; pinned by the quotient suite, priced
// exhaustively by measure_ledger_pricing.py). The operation order below is
// quotient.py's verbatim; the differential face extends to it via
// measure_ledger_pricing's Rust-vs-Python class comparison.

fn folded_capacity(key: &FoldKey) -> f64 {
    // Python: 1.0 / max(layers / size for size, layers in key[1])
    let worst = key
        .1
        .iter()
        .map(|&(size, layers)| (layers as f64) / (size as f64))
        .fold(f64::NEG_INFINITY, f64::max);
    1.0 / worst
}

fn worst_admissible_split(capacities: &[f64], times: &[f64], total: usize) -> (Vec<usize>, Vec<f64>) {
    // Python quotient.worst_admissible_split: a stable sort of the indices by
    // time, then the single largest_remainder_split on the time-ordered
    // capacity vector (the sum inside walks this order).
    let mut order: Vec<usize> = (0..capacities.len()).collect();
    order.sort_by(|&a, &b| times[a].partial_cmp(&times[b]).unwrap_or(Ordering::Equal));
    let ordered_capacities: Vec<f64> = order.iter().map(|&index| capacities[index]).collect();
    let counts = largest_remainder_split(&ordered_capacities, total);
    let ordered_times: Vec<f64> = order.iter().map(|&index| times[index]).collect();
    (counts, ordered_times)
}

fn class_utility_ub(node: &[FoldKey], total_microbatches: usize, tables: &Tables) -> f64 {
    let capacities: Vec<f64> = node.iter().map(folded_capacity).collect();
    let times: Vec<f64> = node.iter().map(|key| folded_time(key, tables)).collect();
    let (counts, ordered_times) = worst_admissible_split(&capacities, &times, total_microbatches);
    let bottleneck = counts
        .iter()
        .zip(ordered_times.iter())
        .map(|(count, time)| (*count as f64) * time)
        .fold(f64::NEG_INFINITY, f64::max);
    if !bottleneck.is_finite() || bottleneck <= 0.0 {
        return f64::INFINITY;
    }
    let q_ub = (total_microbatches as f64) * tables.micro_batch_size / bottleneck;
    q_ub * tables.erl_factor(q_ub) * FP_SLACK
}

fn class_no_ties(node: &[FoldKey], total_microbatches: usize) -> bool {
    // The tie predicate of the quotient suite: the exact shares' fractional
    // parts are pairwise distinct (set semantics — ±0.0 compare equal).
    let capacities: Vec<f64> = node.iter().map(folded_capacity).collect();
    let sum = neumaier_sum(&capacities);
    let total_f = total_microbatches as f64;
    let mut fracs: Vec<f64> = capacities
        .iter()
        .map(|cap| {
            let exact = total_f * cap / sum;
            exact - exact.floor()
        })
        .collect();
    fracs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    fracs.windows(2).all(|pair| pair[0] != pair[1])
}

fn factorial_u128(value: usize) -> u128 {
    let mut result: u128 = 1;
    for factor in 2..=value.max(1) {
        result = result.saturating_mul(factor as u128);
    }
    result
}

fn comb_u128(n: u128, k: u128) -> u128 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut result: u128 = 1;
    for step in 0..k {
        result = result.saturating_mul(n - step) / (step + 1);
    }
    result
}

/// Distinct ordered realizations of one folded key — the multinomial count
/// of its stage-pair multiset (Python ``active_set._realizations``).
fn realizations_count(key: &FoldKey) -> u128 {
    let total = factorial_u128(key.1.len());
    let mut divided = total;
    let mut runs: Vec<(Pair, usize)> = Vec::new();
    for pair in &key.1 {
        if let Some(last) = runs.last_mut() {
            if last.0 == *pair {
                last.1 += 1;
                continue;
            }
        }
        runs.push((*pair, 1));
    }
    for (_pair, repeat) in runs {
        divided /= factorial_u128(repeat);
    }
    divided
}

/// Members of one fold class, closed form (Python
/// ``active_set._class_member_count``): ``Π_K C(r(K) + n_K − 1, n_K)`` over
/// the class's distinct folded keys, saturating at u64::MAX.
fn class_member_count_closed(node: &[FoldKey]) -> u64 {
    let mut multiplicities: Vec<(&FoldKey, usize)> = Vec::new();
    for key in node {
        if let Some(last) = multiplicities.last_mut() {
            if last.0 == key {
                last.1 += 1;
                continue;
            }
        }
        multiplicities.push((key, 1));
    }
    let mut total: u128 = 1;
    for (key, multiplicity) in multiplicities {
        let realizations = realizations_count(key);
        let choices = comb_u128(realizations + multiplicity as u128 - 1, multiplicity as u128);
        total = total.saturating_mul(choices);
    }
    total.min(u64::MAX as u128) as u64
}

// -- members (the enumeration port) ------------------------------------------

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct ReplicaProfile {
    pub sizes: Vec<usize>,
    pub cut: Vec<usize>,
}

impl ReplicaProfile {
    fn canonical_key(&self) -> CanonicalKey {
        CanonicalKey(self.sizes.len(), self.sizes.clone(), self.cut.clone())
    }
    fn num_ranks(&self) -> usize {
        self.sizes.iter().sum()
    }
}

#[derive(Clone, Debug)]
pub struct Shape {
    pub profiles: Vec<ReplicaProfile>,
}

fn member_key(shape: &Shape) -> MemberKey {
    // Canonical profile order is rank-descending, so the negated ranks are
    // already ascending — exactly Python's tuple, no reordering.
    let part: Vec<isize> = shape.profiles.iter().map(|p| -(p.num_ranks() as isize)).collect();
    let mut sequences: Vec<Vec<CanonicalKey>> = Vec::new();
    let mut index = 0;
    while index < shape.profiles.len() {
        let value = shape.profiles[index].num_ranks();
        let mut keys = Vec::new();
        while index < shape.profiles.len() && shape.profiles[index].num_ranks() == value {
            keys.push(shape.profiles[index].canonical_key());
            index += 1;
        }
        sequences.push(keys);
    }
    MemberKey(shape.profiles.len(), part, sequences)
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct MemberKey(pub usize, pub Vec<isize>, pub Vec<Vec<CanonicalKey>>);

fn distinct_permutations(items: &[Pair]) -> Vec<Vec<Pair>> {
    let mut items = items.to_vec();
    items.sort();
    let mut results = Vec::new();
    let mut used = vec![false; items.len()];
    let mut current: Vec<Pair> = Vec::new();
    fn recurse(
        items: &[Pair],
        used: &mut [bool],
        current: &mut Vec<Pair>,
        results: &mut Vec<Vec<Pair>>,
    ) {
        if current.len() == items.len() {
            results.push(current.clone());
            return;
        }
        for index in 0..items.len() {
            if used[index] {
                continue;
            }
            if index > 0 && items[index] == items[index - 1] && !used[index - 1] {
                continue;
            }
            used[index] = true;
            current.push(items[index]);
            recurse(items, used, current, results);
            current.pop();
            used[index] = false;
        }
    }
    recurse(&items, &mut used, &mut current, &mut results);
    results
}

fn group_tuples(target: &[FoldKey]) -> Vec<Vec<ReplicaProfile>> {
    // Non-decreasing (by canonical key) realizations of the group's multiset.
    let count = target.len();
    let mut remaining: Vec<(FoldKey, usize)> = Vec::new(); // insertion-ordered counter
    for key in target {
        if let Some(entry) = remaining.iter_mut().find(|(k, _)| k == key) {
            entry.1 += 1;
        } else {
            remaining.push((key.clone(), 1));
        }
    }
    let mut realizations: std::collections::HashMap<FoldKey, Vec<ReplicaProfile>> =
        std::collections::HashMap::new();
    let mut out = Vec::new();
    fn recurse(
        position: usize,
        count: usize,
        minimum: &mut Option<CanonicalKey>,
        remaining: &mut Vec<(FoldKey, usize)>,
        realizations: &mut std::collections::HashMap<FoldKey, Vec<ReplicaProfile>>,
        current: &mut Vec<ReplicaProfile>,
        out: &mut Vec<Vec<ReplicaProfile>>,
    ) {
        if position == count {
            out.push(current.clone());
            return;
        }
        let mut candidates: Vec<(FoldKey, ReplicaProfile)> = Vec::new();
        for (key, available) in remaining.iter() {
            if *available == 0 {
                continue;
            }
            let perms: Vec<ReplicaProfile> = realizations
                .entry(key.clone())
                .or_insert_with(|| {
                    distinct_permutations(&key.1)
                        .into_iter()
                        .map(|perm| {
                            ReplicaProfile {
                                sizes: perm.iter().map(|p| p.0).collect(),
                                cut: perm.iter().map(|p| p.1).collect(),
                            }
                        })
                        .collect()
                })
                .clone();
            for profile in perms {
                if minimum
                    .as_ref()
                    .map(|min| profile.canonical_key() >= *min)
                    .unwrap_or(true)
                {
                    candidates.push((key.clone(), profile));
                }
            }
        }
        candidates.sort_by(|a, b| a.1.canonical_key().cmp(&b.1.canonical_key()));
        for (key, profile) in candidates {
            let entry = remaining.iter_mut().find(|(k, _)| *k == key).unwrap();
            entry.1 -= 1;
            current.push(profile.clone());
            let min = profile.canonical_key();
            recurse(
                position + 1,
                count,
                &mut Some(min),
                remaining,
                realizations,
                current,
                out,
            );
            current.pop();
            let entry = remaining.iter_mut().find(|(k, _)| *k == key).unwrap();
            entry.1 += 1;
        }
    }
    let mut minimum = None;
    let mut current = Vec::new();
    recurse(
        0,
        count,
        &mut minimum,
        &mut remaining,
        &mut realizations,
        &mut current,
        &mut out,
    );
    out
}

fn build_groups(class_keys: &[FoldKey]) -> Vec<(usize, Vec<FoldKey>)> {
    // groups in descending rank value; groups combine in product order.
    let mut groups: Vec<(usize, Vec<FoldKey>)> = Vec::new();
    for key in class_keys {
        if let Some(last) = groups.last_mut() {
            if last.0 == key.0 {
                last.1.push(key.clone());
                continue;
            }
        }
        groups.push((key.0, vec![key.clone()]));
    }
    groups.reverse();
    groups
}

/// Per-level `group_tuples` results for one class. The recursion used to
/// recompute them at every visit (exponential in the product depth); each
/// is a pure function of its level's group slice, so computing every level
/// once returns the same values in the same order.
fn group_caches(groups: &[(usize, Vec<FoldKey>)]) -> Vec<Vec<Vec<ReplicaProfile>>> {
    groups.iter().map(|group| group_tuples(&group.1)).collect()
}

// -- the interval ledger (B1): classes as bound runs, members on demand -----
//
// A closed class is stored as its interval ledger: the maximal runs of the
// class's canonical (bound desc, key asc) member sequence that share one
// utility bound bit-for-bit. A no-tie class (distinct capacity-fraction
// parts — the quotient suite's predicate, priced exhaustively by
// measure_ledger_pricing.py) is ONE such run: every member's own utility_ub
// IS class_utility_ub bit-exactly, so the closure prices the whole class in
// closed form and never enumerates. A tie class enumerates (it is the small
// side by pricing), sorts as before, and compresses into runs, keeping only
// the members' ENUMERATION OFFSETS (u64 each) — never shapes, never keys.
// Members are re-materialized on demand by unranking the enumeration offset
// across the levels' mixed radix, so the emitted prefix costs O(runs).

/// One level's ordered profile tuples, grown on demand (amortized doubling).
/// Sequential consumption — the emission pattern — touches indices 0, 1, 2,
/// ... so growth is amortized O(1) per member and memory is bounded by the
/// deepest index actually consumed, not by the level's full width.
#[derive(Default)]
struct LevelTuples {
    tuples: Vec<Vec<ReplicaProfile>>,
    done: bool,
}

impl LevelTuples {
    /// Ensure tuple `index` is materialized; false only if the level is
    /// exhausted below it (a decomposition/count inconsistency — a bug).
    fn ensure(&mut self, group: &[FoldKey], index: usize) -> bool {
        if index < self.tuples.len() {
            return true;
        }
        if self.done {
            return false;
        }
        let target = (index + 1).max(self.tuples.len().max(1) * 2);
        self.tuples = group_tuples_upto(group, target);
        self.done = self.tuples.len() < target;
        index < self.tuples.len()
    }
}

/// `group_tuples` with an early stop: at most `limit` tuples. The first
/// tuples (the lex head) come at O(k) — the no-tie closure materializes the
/// class head through this without paying for the level's width.
fn group_tuples_upto(target: &[FoldKey], limit: usize) -> Vec<Vec<ReplicaProfile>> {
    let count = target.len();
    let mut remaining: Vec<(FoldKey, usize)> = Vec::new();
    for key in target {
        if let Some(entry) = remaining.iter_mut().find(|(k, _)| k == key) {
            entry.1 += 1;
        } else {
            remaining.push((key.clone(), 1));
        }
    }
    let mut realizations: std::collections::HashMap<FoldKey, Vec<ReplicaProfile>> =
        std::collections::HashMap::new();
    let mut out = Vec::new();
    fn recurse(
        position: usize,
        count: usize,
        minimum: &mut Option<CanonicalKey>,
        remaining: &mut Vec<(FoldKey, usize)>,
        realizations: &mut std::collections::HashMap<FoldKey, Vec<ReplicaProfile>>,
        current: &mut Vec<ReplicaProfile>,
        out: &mut Vec<Vec<ReplicaProfile>>,
        limit: usize,
    ) {
        if out.len() >= limit {
            return;
        }
        if position == count {
            out.push(current.clone());
            return;
        }
        let mut candidates: Vec<(FoldKey, ReplicaProfile)> = Vec::new();
        for (key, available) in remaining.iter() {
            if *available == 0 {
                continue;
            }
            let perms: Vec<ReplicaProfile> = realizations
                .entry(key.clone())
                .or_insert_with(|| {
                    distinct_permutations(&key.1)
                        .into_iter()
                        .map(|perm| ReplicaProfile {
                            sizes: perm.iter().map(|p| p.0).collect(),
                            cut: perm.iter().map(|p| p.1).collect(),
                        })
                        .collect()
                })
                .clone();
            for profile in perms {
                if minimum
                    .as_ref()
                    .map(|min| profile.canonical_key() >= *min)
                    .unwrap_or(true)
                {
                    candidates.push((key.clone(), profile));
                }
            }
        }
        candidates.sort_by(|a, b| a.1.canonical_key().cmp(&b.1.canonical_key()));
        for (key, profile) in candidates {
            let entry = remaining.iter_mut().find(|(k, _)| *k == key).unwrap();
            entry.1 -= 1;
            current.push(profile.clone());
            let min = profile.canonical_key();
            recurse(
                position + 1,
                count,
                &mut Some(min),
                remaining,
                realizations,
                current,
                out,
                limit,
            );
            current.pop();
            let entry = remaining.iter_mut().find(|(k, _)| *k == key).unwrap();
            entry.1 += 1;
        }
    }
    let mut minimum = None;
    let mut current = Vec::new();
    recurse(
        0,
        count,
        &mut minimum,
        &mut remaining,
        &mut realizations,
        &mut current,
        &mut out,
        limit,
    );
    out
}

/// A maximal run of the class's (bound desc, key asc) sequence sharing one
/// bound bit-for-bit. `start` is the run head's position in that sequence.
#[derive(Clone, Debug)]
struct ClassInterval {
    bound: f64,
    start: u64,
    len: u64,
}

/// One emitted-run record of the stream's replayable prefix: `len` members
/// of class `class_id`, interval `interval`, starting at the interval-local
/// offset `start`. Consecutive emissions inside one interval merge into a
/// single run; reads unrank on demand.
#[derive(Clone, Debug)]
struct EmittedRun {
    class_id: usize,
    interval: usize,
    start: u64,
    len: u64,
}

/// The interval ledger of one closed class.
struct ClassLedger {
    groups: Vec<(usize, Vec<FoldKey>)>,
    /// Closed-form per-level tuple counts (the mixed radix of unranking).
    level_counts: Vec<u64>,
    levels: Vec<LevelTuples>,
    intervals: Vec<ClassInterval>,
    /// Tie classes: the enumeration offsets of each interval's members
    /// (ascending — within one bound the key order IS the enumeration
    /// order). None for no-tie classes: sorted position == enumeration
    /// offset directly.
    tie_offsets: Option<Vec<Vec<u64>>>,
    total: u64,
}

impl ClassLedger {
    fn interval_index_for(&self, sorted_pos: u64) -> usize {
        let mut low = 0usize;
        let mut high = self.intervals.len() - 1;
        while low < high {
            let mid = (low + high + 1) / 2;
            if self.intervals[mid].start <= sorted_pos {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        low
    }

    /// The enumeration offset of the member at `sorted_pos` in the class's
    /// canonical sequence.
    fn enumeration_offset(&self, interval: usize, local: u64) -> u64 {
        match &self.tie_offsets {
            None => local, // no-tie: the single interval starts at 0
            Some(offsets) => offsets[interval][local as usize],
        }
    }

    /// Unrank: the member (key, bound, shape) at `sorted_pos` of the class's
    /// canonical sequence. O(levels) arithmetic plus the level-cache growth
    /// for the consumed indices.
    fn member_at(&mut self, sorted_pos: u64) -> (MemberKey, f64, Shape) {
        let interval_index = self.interval_index_for(sorted_pos);
        let interval = &self.intervals[interval_index];
        let local = sorted_pos - interval.start;
        let enum_offset = self.enumeration_offset(interval_index, local);
        let mut offset = enum_offset;
        let mut indices = vec![0usize; self.level_counts.len()];
        for level in (0..self.level_counts.len()).rev() {
            indices[level] = (offset % self.level_counts[level]) as usize;
            offset /= self.level_counts[level];
        }
        debug_assert_eq!(offset, 0, "sorted position beyond the class total");
        let mut chosen: Vec<Vec<ReplicaProfile>> = Vec::with_capacity(indices.len());
        for (level, index) in indices.iter().enumerate() {
            let group = self.groups[level].1.clone();
            let levels = &mut self.levels[level];
            if !levels.ensure(&group, *index) {
                // A closed-form count vs enumeration inconsistency — a bug,
                // never a data condition (the counts are pinned bit-equal to
                // the enumeration by the quotient suite).
                panic!(
                    "ledger unrank beyond level width: level={} index={} width<={}",
                    level,
                    index,
                    levels.tuples.len()
                );
            }
            chosen.push(levels.tuples[*index].clone());
        }
        let (key, shape) = assemble_member(&chosen);
        let bound = self.intervals[interval_index].bound;
        (key, bound, shape)
    }
}

/// The chosen per-level tuples flattened into the canonical profile order
/// (rank desc, canonical key asc) — the leaf of the enumeration and the
/// pricing input. One shared sort: the tie closure prices this vector and
/// the assembler keys the shape built from it, bit-identically.
fn sorted_profiles<'a, I>(groups: I) -> Vec<ReplicaProfile>
where
    I: IntoIterator<Item = &'a Vec<ReplicaProfile>>,
{
    let mut profiles: Vec<ReplicaProfile> = groups
        .into_iter()
        .flat_map(|group| group.iter().cloned())
        .collect();
    profiles.sort_by(|a, b| {
        let ka = (-(a.num_ranks() as isize), a.canonical_key());
        let kb = (-(b.num_ranks() as isize), b.canonical_key());
        ka.cmp(&kb)
    });
    profiles
}

/// The canonical member of the chosen per-level tuples: flatten, sort by
/// (rank desc, canonical key asc), key — the leaf of the enumeration.
fn assemble_member(chosen: &[Vec<ReplicaProfile>]) -> (MemberKey, Shape) {
    let shape = Shape {
        profiles: sorted_profiles(chosen.iter()),
    };
    (member_key(&shape), shape)
}

/// The no-tie closure: the whole class in closed form — one interval at
/// `class_utility_ub` (== every member's own bound, bit-for-bit), the member
/// count from the per-level products, zero enumeration.
fn close_class_no_tie(
    node: &[FoldKey],
    total_microbatches: usize,
    tables: &Tables,
    keep: Option<usize>,
) -> ClassLedger {
    let groups = build_groups(node);
    let level_counts: Vec<u64> = groups
        .iter()
        .map(|(_rank, group)| class_member_count_closed(group))
        .collect();
    let total = level_total(&level_counts);
    let len = keep.map(|k| (k as u64).min(total)).unwrap_or(total);
    ClassLedger {
        levels: groups.iter().map(|_| LevelTuples::default()).collect(),
        level_counts,
        intervals: vec![ClassInterval {
            bound: class_utility_ub(node, total_microbatches, tables),
            start: 0,
            len,
        }],
        tie_offsets: None,
        total,
        groups,
    }
}

/// The tie closure: full enumeration with per-member bounds, the SAME
/// (bound desc, key asc) sort, then compression into intervals keeping only
/// enumeration offsets.
fn close_class_tie(
    node: &[FoldKey],
    total_microbatches: usize,
    tables: &Tables,
    keep: Option<usize>,
) -> ClassLedger {
    // Pricing straight from the chosen profile vector — no (MemberKey,
    // Shape) assembly: the canonical enumeration already yields members in
    // ascending member-key order (groups descend by rank value, each
    // group's tuples ascend by canonical key with the non-decreasing
    // sequence constraint — the flatten sort of assemble_member preserves
    // exactly that order; pinned by the quotient suite's enumeration
    // tests), so a bound-descending sort with the ENUMERATION OFFSET as the
    // tie-break IS the (bound desc, key asc) order. The closure allocates
    // one (bound, offset) pair per member and nothing else.
    let groups = build_groups(node);
    let caches = group_caches(&groups);
    let mut ranked: Vec<(f64, u64)> = Vec::new();
    let mut chosen: Vec<&Vec<ReplicaProfile>> = Vec::new();
    fn enumerate<'a>(
        level: usize,
        caches: &'a [Vec<Vec<ReplicaProfile>>],
        chosen: &mut Vec<&'a Vec<ReplicaProfile>>,
        out: &mut Vec<(f64, u64)>,
        total_microbatches: usize,
        tables: &Tables,
    ) {
        if level == caches.len() {
            let profiles = sorted_profiles(chosen.iter().copied());
            let bound = utility_ub(&profiles, total_microbatches, tables);
            out.push((bound, out.len() as u64));
            return;
        }
        for group in caches[level].iter() {
            chosen.push(group);
            enumerate(level + 1, caches, chosen, out, total_microbatches, tables);
            chosen.pop();
        }
    }
    enumerate(0, &caches, &mut chosen, &mut ranked, total_microbatches, tables);
    ranked.sort_by(|a, b| cmp_f(&-a.0, &-b.0).then_with(|| a.1.cmp(&b.1)));
    if let Some(k) = keep {
        let k = k as u64;
        if (ranked.len() as u64) > k {
            ranked.truncate(k as usize);
        }
    }
    let mut intervals: Vec<ClassInterval> = Vec::new();
    let mut offsets: Vec<Vec<u64>> = Vec::new();
    for (index, (bound, offset)) in ranked.iter().enumerate() {
        match intervals.last_mut() {
            Some(last) if cmp_f(&last.bound, bound) == Ordering::Equal => {
                last.len += 1;
                offsets.last_mut().unwrap().push(*offset);
            }
            _ => {
                intervals.push(ClassInterval {
                    bound: *bound,
                    start: index as u64,
                    len: 1,
                });
                offsets.push(vec![*offset]);
            }
        }
    }
    let level_counts = level_counts_of(&groups);
    let total = level_total(&level_counts);
    // Release-loaded: a silent closed-form/enum mismatch would decode
    // garbage mixed-radix indices; the check is once per class closure.
    assert_eq!(total, class_member_count_closed(node));
    ClassLedger {
        levels: groups.iter().map(|_| LevelTuples::default()).collect(),
        level_counts,
        intervals,
        tie_offsets: Some(offsets),
        total,
        groups,
    }
}

fn level_counts_of(groups: &[(usize, Vec<FoldKey>)]) -> Vec<u64> {
    groups
        .iter()
        .map(|(_rank, group)| class_member_count_closed(group))
        .collect()
}

fn level_total(level_counts: &[u64]) -> u64 {
    level_counts
        .iter()
        .fold(1u64, |acc, &count| acc.saturating_mul(count))
}


// -- the stream (K2 + K4 port) ----------------------------------------------

#[derive(Clone, Debug)]
struct FrontierEntry {
    neg_bound: f64,
    value: usize,
    ranks_left: usize,
    layers_left: usize,
    pair_floor: Vec<Pair>,
    partial: Vec<Pair>,
    node: Vec<FoldKey>,
    rate_sum: f64,
    ranks_done: usize,
}

impl PartialEq for FrontierEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for FrontierEntry {}
impl PartialOrd for FrontierEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for FrontierEntry {
    // Python tuple lexicographic order — the min-heap pops the smallest.
    fn cmp(&self, other: &Self) -> Ordering {
        cmp_f(&self.neg_bound, &other.neg_bound)
            .then_with(|| self.value.cmp(&other.value))
            .then_with(|| self.ranks_left.cmp(&other.ranks_left))
            .then_with(|| self.layers_left.cmp(&other.layers_left))
            .then_with(|| self.pair_floor.cmp(&other.pair_floor))
            .then_with(|| self.partial.cmp(&other.partial))
            .then_with(|| self.node.cmp(&other.node))
            .then_with(|| cmp_f(&self.rate_sum, &other.rate_sum))
            .then_with(|| self.ranks_done.cmp(&other.ranks_done))
    }
}

#[derive(Clone, Debug)]
struct MemberEntry {
    neg_ub: f64,
    key: MemberKey,
    class_id: usize,
    interval: usize,
    offset: u64,
    /// The cursor member's shape — ONE per live class cursor (not per
    /// member): the emission read consumes it directly and the advance
    /// re-materializes it, so the emission face pays one unrank per member.
    shape: Shape,
}

impl PartialEq for MemberEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for MemberEntry {}
impl PartialOrd for MemberEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MemberEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        cmp_f(&self.neg_ub, &other.neg_ub).then_with(|| self.key.cmp(&other.key))
    }
}

pub struct Stream {
    num_ranks: usize,
    total_microbatches: usize,
    tables: Tables,
    rates: RateTables,
    cap: usize,
    frontier: BinaryHeap<std::cmp::Reverse<FrontierEntry>>,
    members: BinaryHeap<std::cmp::Reverse<MemberEntry>>,
    classes: Vec<ClassLedger>,
    emitted_runs: Vec<EmittedRun>,
    /// Cumulative member counts through each run (the binary-search index
    /// of the replayable prefix).
    emitted_ends: Vec<u64>,
    emitted_total: u64,
    /// One-entry memo of the last unranked emitted row: sequential reads
    /// (the emission face's pattern — the adapter reads position p right
    /// after emitting it) skip the second unrank of the same member.
    emitted_memo: Option<(u64, MemberKey, f64, Shape)>,
    pub exhausted: bool,
    pub stopped_below: Option<f64>,
    /// The capacity prune's armed time budget (None = the no-threshold
    /// generation semantics). Derived from `prune_floor` — the LOOSEST
    /// threshold the stream has ever been armed with — so the prune's
    /// effect depends only on the floor, never on the per-step threshold:
    /// a checkpointed generation replays bit-identically by re-arming the
    /// floor alone, and a threshold regression below the floor is the
    /// consumer's signal to rebuild (the frontier cannot regenerate
    /// pruned states).
    armed_t: Option<f64>,
    prune_floor: Option<f64>,
    /// Per-class retention cap for drains that emit a bounded prefix.
    pub class_keep: Option<usize>,
    pub clusters_seen: u64,
    pub members_emitted: u64,
    states_seen: usize,
}

impl Stream {
    pub fn new(
        num_ranks: usize,
        num_layers: usize,
        total_microbatches: usize,
        sizes: &[usize],
        tables: Tables,
    ) -> Self {
        let mut rates = RateTables::new(
            num_ranks,
            num_layers,
            total_microbatches,
            sizes,
            &tables,
        );
        let cap = num_ranks.min(total_microbatches);
        let mut frontier = BinaryHeap::new();
        push_replica_roots(
            &mut frontier,
            &mut rates,
            num_ranks,
            num_layers,
            cap,
            &Vec::new(),
            0.0,
            0,
            1,
            &Vec::new(),
            &tables,
            None,
            total_microbatches,
        );
        Stream {
            num_ranks,
            total_microbatches,
            tables,
            rates,
            cap,
            frontier,
            members: BinaryHeap::new(),
            classes: Vec::new(),
            emitted_runs: Vec::new(),
            emitted_ends: Vec::new(),
            emitted_total: 0,
            emitted_memo: None,
            exhausted: false,
            stopped_below: None,
            armed_t: None,
            prune_floor: None,
            class_keep: None,
            states_seen: 0,
            clusters_seen: 0,
            members_emitted: 0,
        }
    }

    fn make_entry(
        rates: &mut RateTables,
        tables: &Tables,
        num_ranks: usize,
        cap: usize,
        value: usize,
        ranks_left: usize,
        layers_left: usize,
        pair_floor: &[Pair],
        partial: &[Pair],
        node: &[FoldKey],
        rate_sum: f64,
        ranks_done: usize,
        armed_t: Option<f64>,
        total_microbatches: usize,
    ) -> Option<FrontierEntry> {
        // Pool spec: a replica spans at most MAX_STAGES stages (each pair is
        // one stage), and a first part that already totals every rank could
        // only ever close a single-part class — outside the pool (MIN_PARTS).
        if partial.len() > MAX_STAGES {
            return None;
        }
        if node.is_empty() && ranks_done + value == num_ranks {
            return None;
        }
        let replica_bound = if ranks_left == 0 && layers_left == 0 {
            folded_rate(&FoldKey(value, partial.to_vec()), tables)
        } else {
            // The stage budget the pool cap leaves this replica: the prefix
            // already spent partial.len() stages, so the DP query may only
            // aggregate profiles with at most MAX_STAGES - partial.len()
            // future stages. Every subtree completion respects the cap
            // (make_entry kills the rest), so the restricted aggregate is
            // still an upper bound on the achievable rates — tighter, never
            // unsound.
            let mut bound = rates.best_rate_at_least(
                ranks_left,
                pair_floor,
                layers_left,
                MAX_STAGES - partial.len(),
            );
            if !partial.is_empty() {
                // The trie-prefix bottleneck. The fold rate is 1 / the
                // replica's max stage cost (fk is minimax), and a
                // completion keeps every stage the prefix already fixed —
                // so the prefix's most expensive stage alone caps every
                // completion's rate. min() with the DP's remaining-grid
                // term: both are upper bounds on the achievable rates, so
                // the tighter one is too (and the bound the completed
                // state will carry, folded_rate, is exactly this cap).
                let worst = partial
                    .iter()
                    .map(|&(size, layers)| (layers as f64) * tables.unit[size])
                    .fold(f64::NEG_INFINITY, f64::max);
                let prefix_rate = 1.0 / worst;
                if prefix_rate < bound {
                    bound = prefix_rate;
                }
            }
            if bound <= 0.0 {
                return None;
            }
            bound
        };
        let room = cap - node.len();
        if room == 0 {
            // No replica slot left to open: infeasible as a next-replica
            // root (the Python mirror drops it through parts < 0).
            return None;
        }
        if let Some(t_budget) = armed_t {
            // The integer-capacity feasibility gate (armed stops only — the
            // no-threshold generation semantics never prunes). The relaxed
            // water-filling bound lets microbatches split as reals and
            // ignores that every active replica owes at least one INTEGER
            // microbatch; allowing ARBITRARY integer splits is already
            // looser than the pinned largest-remainder rule, so when even
            // that loose problem cannot deliver M microbatches inside the
            // threshold's time budget, no member of this subtree reaches
            // the threshold: J >= threshold => q >= threshold/MTTF' =>
            // bottleneck <= T; a member with bottleneck <= T has, per
            // replica, c_r >= 1 with c_r * t_r <= T (so floor(T/t_r) >= 1)
            // and M = sum(c_r) <= sum(floor(T/t_r)) — the contrapositive
            // prunes, and the pruned members' utilities are STRICTLY below
            // the threshold, so a strict-SC2 equality materialization can
            // never lose a winner.
            let mut capacity = 0u64;
            for key in node {
                let floors = (t_budget / folded_time(key, tables)).floor();
                if !(floors >= 1.0) {
                    return None;
                }
                capacity += floors as u64;
            }
            let current_lb = if partial.is_empty() {
                rates.f_cap[value][rates.num_layers][rates.max_k]
            } else {
                partial
                    .iter()
                    .map(|&(size, layers)| (layers as f64) * tables.unit[size])
                    .fold(f64::NEG_INFINITY, f64::max)
            };
            let floors = (t_budget / current_lb).floor();
            if !(floors >= 1.0) {
                return None;
            }
            capacity += floors as u64;
            if capacity < total_microbatches as u64 {
                capacity += rates.capacity_completion(
                    num_ranks - ranks_done - value,
                    room - 1,
                    value,
                    t_budget,
                );
                if capacity < total_microbatches as u64 {
                    return None;
                }
            }
        }
        let completion =
            rates.completion_at_least(num_ranks - ranks_done - value, room - 1, value);
        if completion == NEG_INF {
            return None;
        }
        let bound = rate_utility_ub(rate_sum + replica_bound + completion, tables);
        Some(FrontierEntry {
            neg_bound: -bound,
            value,
            ranks_left,
            layers_left,
            pair_floor: pair_floor.to_vec(),
            partial: partial.to_vec(),
            node: node.to_vec(),
            rate_sum,
            ranks_done,
        })
    }

    fn _generate_one(&mut self) {
        let Some(std::cmp::Reverse(entry)) = self.frontier.pop() else {
            return;
        };
        if entry.ranks_left == 0 && entry.layers_left == 0 {
            let folded = FoldKey(entry.value, entry.partial.clone());
            let child_node: Vec<FoldKey> = {
                let mut node = entry.node.clone();
                node.push(folded.clone());
                node
            };
            let child_ranks = entry.ranks_done + entry.value;
            let child_rate = entry.rate_sum + folded_rate(&folded, &self.tables);
            if child_ranks == self.num_ranks && child_node.len() >= MIN_PARTS {
                // The interval-ledger closure. A no-tie class prices in
                // closed form (bound + count, zero enumeration — the member
                // wall deleted); a tie class enumerates its members once.
                let mut ledger = if class_no_ties(&child_node, self.total_microbatches) {
                    close_class_no_tie(
                        &child_node,
                        self.total_microbatches,
                        &self.tables,
                        self.class_keep,
                    )
                } else {
                    close_class_tie(
                        &child_node,
                        self.total_microbatches,
                        &self.tables,
                        self.class_keep,
                    )
                };
                self.clusters_seen += 1;
                let class_id = self.classes.len();
                let head_alive = ledger
                    .intervals
                    .first()
                    .map(|interval| interval.len > 0)
                    .unwrap_or(false);
                let head = if head_alive {
                    Some(ledger.member_at(0))
                } else {
                    None
                };
                self.classes.push(ledger);
                if let Some((key, bound, shape)) = head {
                    self.members.push(std::cmp::Reverse(MemberEntry {
                        neg_ub: -bound,
                        key,
                        class_id,
                        interval: 0,
                        offset: 0,
                        shape,
                    }));
                }
            } else if child_ranks == self.num_ranks {
                // A single-part completion (child_node.len() < MIN_PARTS):
                // outside the pool — the state is dropped whole, never
                // re-expanded (there is no room for a second part).
            } else {
                let num_layers = self.rates.num_layers;
                push_replica_roots(
                    &mut self.frontier,
                    &mut self.rates,
                    self.num_ranks,
                    num_layers,
                    self.cap,
                    &child_node,
                    child_rate,
                    child_ranks,
                    entry.value,
                    &entry.partial,
                    &self.tables,
                    self.armed_t,
                    self.total_microbatches,
                );
            }
            return;
        }
        for child in split_replica_state(
            &mut self.rates,
            self.num_ranks,
            self.cap,
            &entry,
            &self.tables,
            self.armed_t,
            self.total_microbatches,
        ) {
            self.frontier.push(std::cmp::Reverse(child));
        }
    }

    /// Fold one arming threshold into the prune floor (the loosest ever
    /// seen) and re-derive the budget. The threshold-to-budget arithmetic
    /// is the mirror's capacity_time_budget, operation for operation: a
    /// member at or above the threshold has q >= threshold / (erl_f[0] *
    /// pads) — the factor grid is non-increasing, erl_f[0] its maximum —
    /// and hence a bottleneck of at most T. Exact when r_const == 0, still
    /// sound (looser) beyond.
    pub fn arm_prune_floor(&mut self, threshold: Option<f64>) {
        // None DISARMS (the no-threshold semantics must see the full
        // space); the floor stays — it is the regression sentinel and the
        // session replay's re-arming value, never the live budget itself.
        let budget = match (threshold, self.tables.erl_f.first()) {
            (Some(value), Some(factor_max)) if value > 0.0 => {
                self.prune_floor = Some(match self.prune_floor {
                    Some(floor) => floor.min(value),
                    None => value,
                });
                Some(
                    self.total_microbatches as f64
                        * self.tables.micro_batch_size
                        * *factor_max
                        * FP_SLACK
                        * RATE_FP_PAD
                        / self.prune_floor.unwrap(),
                )
            }
            _ => None,
        };
        self.armed_t = budget;
    }

    pub fn prune_floor(&self) -> Option<f64> {
        self.prune_floor
    }

    pub fn next_member(&mut self, stop_below: Option<f64>) -> bool {
        loop {
            let frontier_top = self.frontier.peek().map(|r| -r.0.neg_bound);
            if let (Some(below), Some(top)) = (stop_below, frontier_top) {
                let members_below = self
                    .members
                    .peek()
                    .map(|r| -r.0.neg_ub < below)
                    .unwrap_or(true); // Python: `not self._members` short-circuits the stop
                if top < below && members_below {
                    // The stop bound dominates everything UNGIVEN: a completed
                    // class's next member can sit above the frontier top, so
                    // the latch is the max of both (frontier-only would
                    // understate the stream's bulk-tail stop bound).
                    let ungiven = self
                        .members
                        .peek()
                        .map(|r| -r.0.neg_ub)
                        .map_or(top, |members_top| members_top.max(top));
                    self.stopped_below = Some(ungiven);
                    return false;
                }
            }
            if let Some(std::cmp::Reverse(top)) = self.members.peek() {
                let top_ub = -top.neg_ub;
                if frontier_top.is_none() || top_ub > frontier_top.unwrap() {
                    let std::cmp::Reverse(mut entry) = self.members.pop().unwrap();
                    self.members_emitted += 1;
                    // The emitted row is fully materialized at the cursor —
                    // the sequential read consumes it from the memo with no
                    // second unrank.
                    self.emitted_memo = Some((
                        self.emitted_total,
                        entry.key.clone(),
                        -entry.neg_ub,
                        entry.shape.clone(),
                    ));
                    // Append to the emitted-run ledger: consecutive emissions
                    // inside one interval merge; anything else starts a run.
                    match self.emitted_runs.last_mut() {
                        Some(run)
                            if run.class_id == entry.class_id
                                && run.interval == entry.interval
                                && run.start + run.len == entry.offset =>
                        {
                            run.len += 1;
                            if let Some(end) = self.emitted_ends.last_mut() {
                                *end += 1;
                            }
                        }
                        _ => {
                            self.emitted_runs.push(EmittedRun {
                                class_id: entry.class_id,
                                interval: entry.interval,
                                start: entry.offset,
                                len: 1,
                            });
                            let previous = self.emitted_ends.last().copied().unwrap_or(0);
                            self.emitted_ends.push(previous + 1);
                        }
                    }
                    self.emitted_total += 1;
                    // Advance the class's interval cursor; the next member
                    // re-materializes once (key + shape — the next emission
                    // reads it back from the memo).
                    let intervals_len = self.classes[entry.class_id].intervals.len();
                    entry.offset += 1;
                    let current_len =
                        self.classes[entry.class_id].intervals[entry.interval].len;
                    if entry.offset < current_len {
                        let sorted_pos =
                            self.classes[entry.class_id].intervals[entry.interval].start
                                + entry.offset;
                        let (key, _bound, shape) =
                            self.classes[entry.class_id].member_at(sorted_pos);
                        entry.key = key;
                        entry.shape = shape;
                        self.members.push(std::cmp::Reverse(entry));
                    } else if entry.interval + 1 < intervals_len {
                        entry.interval += 1;
                        entry.offset = 0;
                        let sorted_pos =
                            self.classes[entry.class_id].intervals[entry.interval].start;
                        let (key, bound, shape) =
                            self.classes[entry.class_id].member_at(sorted_pos);
                        entry.neg_ub = -bound;
                        entry.key = key;
                        entry.shape = shape;
                        self.members.push(std::cmp::Reverse(entry));
                    }
                    // else: the class is exhausted — no push.
                    return true;
                }
            }
            if self.frontier.is_empty() {
                self.exhausted = true;
                return false;
            }
            self._generate_one();
        }
    }

    // -- the emitted prefix (run-indexed replay) -----------------------------

    fn run_index_for(&self, position: u64) -> Option<usize> {
        let mut low = 0usize;
        let mut high = self.emitted_ends.len();
        while low < high {
            let mid = (low + high) / 2;
            if self.emitted_ends[mid] > position {
                high = mid;
            } else {
                low = mid + 1;
            }
        }
        if low < self.emitted_ends.len() {
            Some(low)
        } else {
            None
        }
    }

    /// The replayable prefix's total member count.
    pub fn emitted_len(&self) -> u64 {
        self.emitted_total
    }

    /// The number of emitted RUNS backing the prefix — the O(runs) memory
    /// story's observable (a run costs two u64s + the class/interval ids,
    /// never a member).
    pub fn emitted_runs_count(&self) -> usize {
        self.emitted_runs.len()
    }

    /// Sum of the closed classes' interval counts — the class storage in
    /// intervals (the eager per-member class storage is gone; a no-tie
    /// class is one interval however many members it holds).
    pub fn classes_intervals_total(&self) -> u64 {
        self.classes.iter().map(|ledger| ledger.intervals.len() as u64).sum()
    }

    /// Sum of the closed classes' member totals — the members the ledgers
    /// stand for without storing.
    pub fn class_members_total(&self) -> u64 {
        self.classes.iter().map(|ledger| ledger.total).sum()
    }

    /// The emitted member's bound at `position` — O(log runs), no unranking.
    pub fn bound_at_position(&self, position: u64) -> Option<f64> {
        let run_index = self.run_index_for(position)?;
        let run = &self.emitted_runs[run_index];
        Some(self.classes[run.class_id].intervals[run.interval].bound)
    }

    fn sorted_position_for(&self, run_index: usize, position: u64) -> u64 {
        let run = &self.emitted_runs[run_index];
        let previous_end = if run_index > 0 {
            self.emitted_ends[run_index - 1]
        } else {
            0
        };
        let interval_start = self.classes[run.class_id].intervals[run.interval].start;
        interval_start + run.start + (position - previous_end)
    }

    /// The emitted member at `position` as the data-only Python row:
    /// (bound, profiles) — the adapter's Shape construction stays Python's.
    pub fn emitted_row(
        &mut self,
        position: u64,
    ) -> Option<(f64, Vec<(Vec<usize>, Vec<usize>)>)> {
        let (_key, bound, shape) = self.emitted_row_full(position)?;
        let profiles = shape
            .profiles
            .iter()
            .map(|profile| (profile.sizes.clone(), profile.cut.clone()))
            .collect();
        Some((bound, profiles))
    }

    /// The emitted member at `position` in full (key included) — the CLI's
    /// drain face; the same unrank path the adapter consumes.
    pub fn emitted_row_full(&mut self, position: u64) -> Option<(MemberKey, f64, Shape)> {
        if let Some((memo_position, key, bound, shape)) = &self.emitted_memo {
            if *memo_position == position {
                return Some((key.clone(), *bound, shape.clone()));
            }
        }
        let run_index = self.run_index_for(position)?;
        let sorted_pos = self.sorted_position_for(run_index, position);
        let class_id = self.emitted_runs[run_index].class_id;
        let row = self.classes[class_id].member_at(sorted_pos);
        self.emitted_memo = Some((position, row.0.clone(), row.1, row.2.clone()));
        Some(row)
    }

    /// Diagnostics for the pricing probe: frontier pops so far.
    pub fn states_seen(&self) -> usize {
        self.states_seen
    }

    /// Close every class of the space WITHOUT enumerating a single member:
    /// the frontier walk of `_generate_one` with the closure replaced by the
    /// ledger's closed-form pricing (the bound, the member count, the tie
    /// predicate, and the per-level tuple counts that size the unrank
    /// caches). `emit` returning false stops the walk with the popped entry
    /// pushed back; the return value says whether the trie was exhausted.
    pub fn walk_classes(
        &mut self,
        max_states: usize,
        mut emit: impl FnMut(&[FoldKey], &ClassInfo) -> bool,
    ) -> bool {
        let mut states = 0usize;
        while let Some(std::cmp::Reverse(entry)) = self.frontier.pop() {
            states += 1;
            self.states_seen = states;
            if states > max_states {
                self.frontier.push(std::cmp::Reverse(entry));
                return false;
            }
            if entry.ranks_left == 0 && entry.layers_left == 0 {
                let folded = FoldKey(entry.value, entry.partial.clone());
                let mut child_node = entry.node.clone();
                child_node.push(folded.clone());
                let child_ranks = entry.ranks_done + entry.value;
                if child_ranks == self.num_ranks {
                    let groups = build_groups(&child_node);
                    // Per-level tuple counts in closed form (a group priced
                    // as a standalone class): the sizes the unrank caches and
                    // the ledger's memory story ride on.
                    let mut max_level: u64 = 1;
                    let mut sum_level: u64 = 0;
                    for (_rank_value, group) in &groups {
                        let level_count = class_member_count_closed(group);
                        max_level = max_level.max(level_count);
                        sum_level = sum_level.saturating_add(level_count);
                    }
                    let info = ClassInfo {
                        k: child_node.len(),
                        count: class_member_count_closed(&child_node),
                        class_bound: class_utility_ub(
                            &child_node,
                            self.total_microbatches,
                            &self.tables,
                        ),
                        no_ties: class_no_ties(&child_node, self.total_microbatches),
                        max_level_tuples: max_level,
                        sum_level_tuples: sum_level,
                    };
                    if !emit(&child_node, &info) {
                        self.frontier.push(std::cmp::Reverse(entry));
                        return false;
                    }
                } else {
                    let child_rate = entry.rate_sum + folded_rate(&folded, &self.tables);
                    let num_layers = self.rates.num_layers;
                    push_replica_roots(
                        &mut self.frontier,
                        &mut self.rates,
                        self.num_ranks,
                        num_layers,
                        self.cap,
                        &child_node,
                        child_rate,
                        child_ranks,
                        entry.value,
                        &entry.partial,
                        &self.tables,
                        None,
                        self.total_microbatches,
                    );
                }
            } else {
                for child in split_replica_state(
                    &mut self.rates,
                    self.num_ranks,
                    self.cap,
                    &entry,
                    &self.tables,
                    None,
                    self.total_microbatches,
                ) {
                    self.frontier.push(std::cmp::Reverse(child));
                }
            }
        }
        true
    }
}

/// One closed class priced for the ledger, no member enumerated.
pub struct ClassInfo {
    pub k: usize,
    pub count: u64,
    pub class_bound: f64,
    pub no_ties: bool,
    /// Largest per-level tuple count (the biggest unrank cache a member of
    /// this class can trigger).
    pub max_level_tuples: u64,
    /// Sum of the per-level tuple counts (the class's full cache footprint).
    pub sum_level_tuples: u64,
}

fn push_replica_roots(
    frontier: &mut BinaryHeap<std::cmp::Reverse<FrontierEntry>>,
    rates: &mut RateTables,
    num_ranks: usize,
    num_layers: usize,
    cap: usize,
    node: &[FoldKey],
    rate_sum: f64,
    ranks_done: usize,
    value_floor: usize,
    value_stages: &[Pair],
    tables: &Tables,
    armed_t: Option<f64>,
    total_microbatches: usize,
) {
    let remaining = num_ranks - ranks_done;
    if cap == node.len() {
        // No replica slot left to open: every root dies on the same make_entry
        // guard — the loop bound, hoisted (the kill condition is node-only).
        return;
    }
    for value in value_floor..=remaining.min(num_ranks) {
        let pair_floor: Vec<Pair> = if value == value_floor {
            value_stages.to_vec()
        } else {
            Vec::new()
        };
        if let Some(entry) = Stream::make_entry(
            rates, tables, num_ranks, cap, value, value, num_layers, &pair_floor,
            &[], node, rate_sum, ranks_done, armed_t, total_microbatches,
        ) {
            frontier.push(std::cmp::Reverse(entry));
        }
    }
}

fn split_replica_state(
    rates: &mut RateTables,
    num_ranks: usize,
    cap: usize,
    entry: &FrontierEntry,
    tables: &Tables,
    armed_t: Option<f64>,
    total_microbatches: usize,
) -> Vec<FrontierEntry> {
    let mut children = Vec::new();
    // The stage budget, hoisted: with the prefix at the pool's MAX_STAGES
    // cap no further stage can commit, and every descendant (pinned child,
    // successor chain alike) dies in make_entry's DP query — an exhausted
    // budget leaves the remaining grid infeasible. Splitting such a state
    // can only reproduce the kill.
    if entry.partial.len() >= MAX_STAGES {
        return children;
    }
    // Each of the stages after the committed one absorbs at most
    // num_layers layers, so a pair that leaves more than that un-coverable
    // is born dead — the layer budget, before the child is built.
    let stages_after = MAX_STAGES - entry.partial.len() - 1;
    let absorbable_after = stages_after * rates.num_layers;
    let pairs = rates.pairs.clone();
    if entry.pair_floor.is_empty() {
        for &pair in &pairs {
            if pair.0 > entry.ranks_left || pair.1 > entry.layers_left {
                continue;
            }
            if entry.layers_left > pair.1 + absorbable_after {
                continue;
            }
            if let Some(child) = Stream::make_entry(
                rates,
                tables,
                num_ranks,
                cap,
                entry.value,
                entry.ranks_left - pair.0,
                entry.layers_left - pair.1,
                &[pair],
                &[entry.partial.clone(), vec![pair]].concat(),
                &entry.node,
                entry.rate_sum,
                entry.ranks_done,
                armed_t,
                total_microbatches,
            ) {
                children.push(child);
            }
        }
        return children;
    }
    let first = entry.pair_floor[0];
    if first.0 <= entry.ranks_left
        && first.1 <= entry.layers_left
        && entry.layers_left <= first.1 + absorbable_after
    {
        let mut rest_floor = entry.pair_floor[1..].to_vec();
        if rest_floor.is_empty() {
            rest_floor.push(first);
        }
        let mut partial = entry.partial.clone();
        partial.push(first);
        if let Some(child) = Stream::make_entry(
            rates,
            tables,
            num_ranks,
            cap,
            entry.value,
            entry.ranks_left - first.0,
            entry.layers_left - first.1,
            &rest_floor,
            &partial,
            &entry.node,
            entry.rate_sum,
            entry.ranks_done,
            armed_t,
            total_microbatches,
        ) {
            children.push(child);
        }
    }
    if let Some(successor) = rates.pair_successor(first) {
        if let Some(child) = Stream::make_entry(
            rates,
            tables,
            num_ranks,
            cap,
            entry.value,
            entry.ranks_left,
            entry.layers_left,
            &[successor],
            &entry.partial,
            &entry.node,
            entry.rate_sum,
            entry.ranks_done,
            armed_t,
            total_microbatches,
        ) {
            children.push(child);
        }
    }
    children
}

// -- entry point -------------------------------------------------------------
pub mod serde_hack {
    use std::collections::HashMap;

    #[derive(Clone, Debug)]
pub enum Value {
        Num(f64),
        Str(String),
        Arr(Vec<Value>),
        Obj(HashMap<String, Value>),
    }

    impl Value {
        pub fn get_u64(&self, name: &str) -> u64 {
            match self {
                Value::Obj(map) => match map.get(name) {
                    Some(Value::Num(value)) => *value as u64,
                    other => panic!("field {name} not a number: {other:?}"),
                },
                _ => panic!("not an object"),
            }
        }
        pub fn get_f64(&self, name: &str) -> f64 {
            match self {
                Value::Obj(map) => match map.get(name) {
                    Some(Value::Num(value)) => *value,
                    Some(Value::Str(text)) => match text.as_str() {
                        "Infinity" => f64::INFINITY,
                        "-Infinity" => f64::NEG_INFINITY,
                        other => panic!("bad float {other}"),
                    },
                    other => panic!("field {name} not a float: {other:?}"),
                },
                _ => panic!("not an object"),
            }
        }
        /// ``get_f64`` with an explicit default for a field a job may omit.
        pub fn get_f64_opt(&self, name: &str) -> Option<f64> {
            match self {
                Value::Obj(map) => match map.get(name) {
                    Some(Value::Num(value)) => Some(*value),
                    Some(Value::Str(text)) => match text.as_str() {
                        "Infinity" => Some(f64::INFINITY),
                        "-Infinity" => Some(f64::NEG_INFINITY),
                        other => panic!("bad float {other}"),
                    },
                    None => None,
                    other => panic!("field {name} not a float: {other:?}"),
                },
                _ => panic!("not an object"),
            }
        }
        pub fn get_array(&self, name: &str) -> Vec<Value> {
            match self {
                Value::Obj(map) => match map.get(name) {
                    Some(Value::Arr(items)) => items.clone(),
                    other => panic!("field {name} not an array: {other:?}"),
                },
                _ => panic!("not an object"),
            }
        }
        pub fn as_u64(&self) -> u64 {
            match self {
                Value::Num(value) => *value as u64,
                _ => panic!("not a number"),
            }
        }
        pub fn as_f64(&self) -> f64 {
            match self {
                Value::Num(value) => *value,
                Value::Str(text) => match text.as_str() {
                    "Infinity" => f64::INFINITY,
                    "-Infinity" => f64::NEG_INFINITY,
                    other => panic!("bad float {other}"),
                },
                _ => panic!("not a number"),
            }
        }
    }

    struct Parser<'a> {
        bytes: &'a [u8],
        position: usize,
    }

    impl<'a> Parser<'a> {
        fn skip_ws(&mut self) {
            while self.position < self.bytes.len()
                && (self.bytes[self.position] as char).is_ascii_whitespace()
            {
                self.position += 1;
            }
        }
        fn peek(&self) -> u8 {
            self.bytes[self.position]
        }
        fn parse(&mut self) -> Result<Value, String> {
            self.skip_ws();
            match self.peek() {
                b'{' => {
                    self.position += 1;
                    let mut map = HashMap::new();
                    self.skip_ws();
                    if self.peek() == b'}' {
                        self.position += 1;
                        return Ok(Value::Obj(map));
                    }
                    loop {
                        self.skip_ws();
                        let key = match self.parse()? {
                            Value::Str(text) => text,
                            _ => return Err("object key must be a string".into()),
                        };
                        self.skip_ws();
                        if self.peek() != b':' {
                            return Err("expected :".into());
                        }
                        self.position += 1;
                        let value = self.parse()?;
                        map.insert(key, value);
                        self.skip_ws();
                        match self.peek() {
                            b',' => {
                                self.position += 1;
                            }
                            b'}' => {
                                self.position += 1;
                                return Ok(Value::Obj(map));
                            }
                            _ => return Err("expected , or }".into()),
                        }
                    }
                }
                b'[' => {
                    self.position += 1;
                    let mut items = Vec::new();
                    self.skip_ws();
                    if self.peek() == b']' {
                        self.position += 1;
                        return Ok(Value::Arr(items));
                    }
                    loop {
                        items.push(self.parse()?);
                        self.skip_ws();
                        match self.peek() {
                            b',' => {
                                self.position += 1;
                            }
                            b']' => {
                                self.position += 1;
                                return Ok(Value::Arr(items));
                            }
                            _ => return Err("expected , or ]".into()),
                        }
                    }
                }
                b'"' => {
                    self.position += 1;
                    let mut text = String::new();
                    while self.peek() != b'"' {
                        text.push(self.bytes[self.position] as char);
                        self.position += 1;
                    }
                    self.position += 1;
                    Ok(Value::Str(text))
                }
                _ => {
                    let start = self.position;
                    while self.position < self.bytes.len()
                        && !matches!(self.peek(), b',' | b'}' | b']' | b' ' | b'\n')
                    {
                        self.position += 1;
                    }
                    let text = std::str::from_utf8(&self.bytes[start..self.position])
                        .map_err(|e| e.to_string())?;
                    if text == "Infinity" || text == "-Infinity" {
                        return Ok(Value::Str(text.to_string()));
                    }
                    text.parse::<f64>()
                        .map(Value::Num)
                        .map_err(|e| format!("{e} at {start}"))
                }
            }
        }
    }

    pub fn parse(text: &str) -> Result<Value, String> {
        let mut parser = Parser { bytes: text.as_bytes(), position: 0 };
        parser.parse()
    }
}
