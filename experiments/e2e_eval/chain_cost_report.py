"""CPU-only predicted vs measured costs for already completed SOFT chains."""
import argparse
import csv
import math
from pathlib import Path

if __package__:
    from .chain_report import validate, verify
    from .config import read_json
else:
    from chain_report import validate, verify
    from config import read_json


def _percent(predicted, observed):
    return 100 * (predicted - observed) / observed if observed else None


def fault_row(report, fault):
    """Reconcile the two costs without charging the discarded prefix to R_eq."""
    step = report["steps"][fault["iteration"] - 1]
    tk, predicted = fault["observed_step_s"], fault["predicted_step_s"]
    idle = fault["status"] == "idle_only"
    parts = fault["phases"]
    prefix = 0. if idle else fault["injection_s"] - step["start_s"]
    offset = 0. if idle else fault["actual_offset_s"]
    planned = None if idle or "interval_s" in report else fault["offset"] * fault["reference_step_s"]
    credit = fault["G_rec"] / fault["Q_post"]
    excess = 0. if idle else parts["recovery_step_wall_s"] - tk
    after = 0. if idle else sum(fault["aftershock_excess_s"])
    observed = fault["R_eq_s"]
    r = fault["R"]
    # Idle hits have no R_components, work to discard, or billable aftershocks.
    p = {} if idle else fault["R_components"]
    pre = {key: 0. if idle else p[key] for key in (
        "abort_s", "world_s", "init_s", "transfer_s", "recovery_step_s", "credit_s",
        "overlap_s", "extra_s")}
    estimate = (pre["abort_s"] + pre["world_s"] + pre["init_s"] + pre["transfer_s"]
                + pre["recovery_step_s"] - pre["credit_s"] - pre["overlap_s"] + pre["extra_s"])
    wall = sum(parts.values()) + fault["wall_minus_phase_sum_s"]
    if not math.isclose(max(0., estimate), r, abs_tol=1e-6):
        raise ValueError(f"predicted R components disagree at fault {fault['fault_index']}")
    if not math.isclose(max(0., wall - credit) + after, observed, abs_tol=1e-6):
        raise ValueError(f"observed R components disagree at fault {fault['fault_index']}")
    return dict(
        sequence=report["sequence_id"], mtti_s=report["mtti_s"], fault_index=fault["fault_index"],
        iteration=fault["iteration"], strategy=fault["strategy"], status=fault["status"],
        predicted_step_s=predicted, observed_step_s=tk, step_error_s=predicted-tk,
        step_error_pct=_percent(predicted, tk), predicted_R_s=r, observed_R_eq_s=observed,
        R_error_s=r-observed, R_error_pct=_percent(r, observed),
        planned_timer_s=planned, discarded_timer_s=offset, discarded_since_commit_s=prefix,
        before_timer_s=prefix-offset, prefix_plus_R_eq_s=prefix+observed,
        **{"predicted_" + k: v for k, v in pre.items()},
        predicted_first_excess_s=0. if idle else pre["recovery_step_s"]-predicted,
        **parts, unattributed_s=fault["wall_minus_phase_sum_s"], first_excess_s=excess,
        observed_credit_s=credit, G_rec=fault["G_rec"], Q_post=fault["Q_post"],
        R_wall_s=fault["R_wall_s"], R_eq_base_s=fault["R_eq_base_s"],
        aftershock_1_s=fault["aftershock_s"][0], aftershock_2_s=fault["aftershock_s"][1],
        charged_aftershock_s=after, calibration_digest=report["calibration_digest"])


def _table(rows, headings, columns):
    lines = ["| " + " | ".join(headings) + " |", "|" + "---|" * len(headings)]
    for row in rows:
        def fmt(field):
            v = row[field]
            if v is None:
                return "—"
            return f"{v:.3f}" if isinstance(v, float) else str(v)

        lines.append("| " + " | ".join(" / ".join(map(fmt, col.split())) for col in columns) + " |")
    return lines


def write_report(runs, out):
    """Read legacy summaries without modifying any evidence or launch inputs."""
    lines = ["# 主链逐故障对账", "",
             "时间单位为秒。成对列按预测 / 实测排列，误差百分比为 100 ×（预测 − 实测）/ 实测。实测为零时百分比留空。",
             "R 从信号到提交，抵扣有效样本后取非负值，再加两步余波各自的非负超额。"
             "作废时间单列。只命中闲置卡时没有作废、恢复或余波计费。",
             "定时目标是冻结偏移乘故障前参考步长，不属于 R 预测。作废计时从定时器启动算到信号，计时前一列从上次提交算到定时器启动，可能包含样本核验。"
             "首步超额从恢复计算开始计到提交，减去稳态中位数，保留负值。"
             "未归属保留有符号残差。检测、决策、屏障、未归属和余波均无独立预测。"
             "extra 是模型通用附加项，单独列出。第三表除定时目标外均为实测。"]
    all_rows = []
    for run in runs:
        if run.is_dir():
            report = verify(run)
        else:
            report = read_json(run)
            validate(report)
        rows = [fault_row(report, f) for f in report["faults"]]
        all_rows.extend(rows)
        lines += ["", f"## {report['sequence_id']} · MTTI {report['mtti_s']} s", "",
                  f"标定摘要 `{report['calibration_digest'] or '无标定库'}`，时钟 rank {report['clock_rank']}。", ""]
        lines += _table(rows, ["事件", "策略", "tₖ 预 / 实", "tₖ 误差 %", "R 预 / 实", "R 误差 %",
                              "作废计时", "提交至信号作废 + R"],
                        ["fault_index", "strategy", "predicted_step_s observed_step_s", "step_error_pct",
                         "predicted_R_s observed_R_eq_s", "R_error_pct", "discarded_timer_s", "prefix_plus_R_eq_s"])
        lines += [""]
        lines += _table(rows, ["事件", "abort", "WORLD", "建组", "搬运", "首步超额", "extra 预测"],
                        ["fault_index", "predicted_abort_s abort_s", "predicted_world_s world_rebuild_s",
                         "predicted_init_s group_build_s", "predicted_transfer_s state_transfer_s",
                         "predicted_first_excess_s first_excess_s", "predicted_extra_s"])
        lines += [""]
        lines += _table(rows, ["事件", "定时目标", "计时前", "检测", "决策", "屏障", "未归属", "首步", "wall", "抵扣", "余波计费"],
                        ["fault_index", "planned_timer_s", "before_timer_s", "detect_s", "decide_s", "barrier_s",
                         "unattributed_s", "recovery_step_wall_s", "R_wall_s", "observed_credit_s", "charged_aftershock_s"])
    out.mkdir(parents=True, exist_ok=False)
    with (out / "faults.csv").open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("runs", nargs="+", type=Path, help="verified run directories or chain_summary.json files")
    args = parser.parse_args()
    write_report(args.runs, args.out)
