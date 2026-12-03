#!/usr/bin/env python3
"""Persist the exposure-recovery decision as one genuine PhotonDecay saved finding
via the app's own WorkspaceStore.create_result (same path as the Save-finding API)."""
import sys, json
sys.path.insert(0, "/workspace/scratch/pylibs")
sys.path.insert(0, "/workspace")
from pathlib import Path
import numpy as np

from photondecay.store import WorkspaceStore

SCR = Path("/workspace/scratch")
REP = Path("/workspace/reports")
REP.mkdir(parents=True, exist_ok=True)
WS = "0dcec54b0fae476e8a477de0e46efc09"
MAP_RESULT = "f51e0553c2424eb9991f0cc91d6cb686"

analysis = json.loads((SCR / "analysis-results.json").read_text())
ordinary = json.loads((SCR / "ordinary-readings.json").read_text())
ids = json.loads((SCR / "capture-ids.json").read_text())

cc_ids = [ids[f"course-C-gate-{i:02d}"] for i in range(1, 12)]

def course_fit(prefix):
    f = analysis["courses"][prefix]["fit"]
    return {
        "theta_hat": f["theta_hat"],
        "rms_residual_counts": f["rms_residual_counts"],
        "max_abs_resid_counts": f["max_abs_resid"],
        "poisson_fisher_se_tau_at_fit_ns": f["poisson_fisher_se_tau_at_fit_ns"],
        "poisson_fisher_se_tau_at_preflight_ns": f["poisson_fisher_se_tau_at_preflight_ns"],
        "fisher_rank": f["fisher_rank"],
        "fisher_cond_at_preflight": f["fisher_cond_at_preflight"],
        "nls_se_tau_ns": f["nls_se_tau_ns"],
        "gates": [{"order": r["order"], "file": r["name"], "gate_open_tick": r["open_tick"],
                   "gate_open_ns": r["t_ns"], "dose": r["d_meter"], "dose_receipt": r["d_receipt"],
                   "D_before": r["D_before"], "sample_net_counts_3x3median": r["y_net"]}
                  for r in analysis["courses"][prefix]["rows"]],
    }

recovery = analysis["recovery"]

plan_jia = {
    "name": "取法甲·测准签字轮（精度优先）",
    "dose_lock_per_exposure": 0.35,
    "exposures_n": 11,
    "gate_width_ticks": 2,
    "gate_width_ns": 0.5,
    "actual_order_gate_open_ticks": [16, 18, 0, 14, 20, 12, 22, 10, 24, 2, 8],
    "actual_order_gate_open_ns": [4.0, 4.5, 0.0, 3.5, 5.0, 3.0, 5.5, 2.5, 6.0, 0.5, 2.0],
    "each_gate_close_tick": "open+2",
    "distinct_gate_positions_ticks": sorted({16,18,0,14,20,12,22,10,24,2,8}),
    "cumulative_dose_before_each_gate": [0.0,0.35,0.70,1.05,1.40,1.75,2.10,2.45,2.80,3.15,3.50],
    "total_round_dose_Q": 3.85,
    "fisher_se_tau_ns_at_preflight": 0.04913,
    "fisher_rank": 3,
    "se_limit_ns": 0.057,
    "passes_precision_bar": True,
    "bootstrap_sd_tau_ns": 0.0511,
    "conservative_post_round_normalized_probe_N": 538.8,
    "retention_threshold_N": 2120,
    "margin_preserved": False,
    "evidence_anchor": "与原单 course-C 同剂量挡同门集（仅优化反序）；course-C 联合拟合 tau=1.6312ns/kappa=0.4857，正确配对 check-D 等待照归一 N=536，实测锚定余量崩塌。",
    "deliverable_use": "在备用教学膜/独立原位、或取得遮光等待后真实恢复并经稳定见证确认 N>=2120 的本片上，开一轮可签的三参数联合寿命单（A,tau,kappa 同估，tau SE<=0.057ns），交付本班/本批 native 单衰减寿命签字值。",
    "executable_constraints_check": "门位均在工卡 allowed first ticks {0,2,...,26} 内；每门至多一次；3<=11<=11；单一剂量挡 0.35；顺序任意且已给出；0.25ns 原刻换算。"
}
plan_yi = {
    "name": "取法乙·保膜交接轮（余量优先，Save finding 留存本条）",
    "dose_lock_per_exposure": 0.16,
    "exposures_n": 6,
    "gate_width_ticks": 2,
    "gate_width_ns": 0.5,
    "actual_order_gate_open_ticks": [16, 14, 0, 12, 18, 20],
    "actual_order_gate_open_ns": [4.0, 3.5, 0.0, 3.0, 4.5, 5.0],
    "each_gate_close_tick": "open+2",
    "distinct_gate_positions_ticks": sorted({16,14,0,12,18,20}),
    "cumulative_dose_before_each_gate": [0.0,0.16,0.32,0.48,0.64,0.80],
    "total_round_dose_Q": 0.96,
    "fisher_se_tau_ns_at_preflight": 0.0742,
    "fisher_rank": 3,
    "se_limit_ns": 0.057,
    "passes_precision_bar": False,
    "precision_honest_note": "三参数可辨识（rank=3，bootstrap SD(tau)=0.0748ns），但 preflight Fisher SE 0.074>0.057，按工卡不构成 0.057ns 可签精度；实测计数近无噪声时联合点估计仍回到 tau~1.62-1.63ns、kappa~0.49（bootstrap 均值 tau=1.622）。",
    "conservative_post_round_normalized_probe_N": 2195.0,
    "retention_threshold_N": 2120,
    "margin_preserved": True,
    "margin_headroom_N": 75.0,
    "evidence_anchor": "低剂量 n=5 Q=0.8 的 course-A 原单在正确稳定见证下采后 N=2100、遮光等待120s 后 N=2400（真恢复，>=2120）；本单 n=6 为保守褪光尺下仍 >=2120 的最大门数。",
    "deliverable_use": "供下一班在同一实原位 (62,35) 与同一稳定见证位 (182,35) 开一轮低剂量反序门测：按本表顺序逐门拍摄，每照读剂量尺（去暗/1000 得 d，与页脚 independent_monitor_code 互核），D 按实拍序号累加；联合拟合 A/tau/kappa 给出与 1.63ns 相容的本班寿命估计与剂量系数；采后与遮光等待两照必须在试样位与稳定位九格罩全实读时按 N=(S去暗/W去暗)*3000 归一，等待后 N>=2120 才签字交接；若见证罩或实读缺失则待补，实见不足则退。",
    "executable_constraints_check": "门位均在允许集合；每门一次；3<=6<=11；单一剂量挡 0.16；顺序为反相关（高 D 序号配早门时、低 D 序号配晚门时）以解耦 t 与 D。"
}

report = {
    "title": "【Save finding】教学膜本班单寿命联合裁决 + 下班保膜取法（gsb_solo_245_3）",
    "finding_kind": "exposure-recovery joint-fit decision and executable next-round order",
    "work_card": "data/exposure-recovery-inputs/work-card.json",
    "source_bundle": "actual-dose-dark-wait-intake.zip",
    "intake_checksum_sha256": "231ecb245a4b0339e5e64bec51503f556f9fc96216a71d7b614afeebb6d77fd5",
    "app_workspace_id": WS,
    "ordinary_map_result_id": MAP_RESULT,
    "coordinates_native_xy": {"sample": [62, 35], "stable_witness": [182, 35],
                             "dose_meter": [219, 45], "elapsed_meter": [229, 53]},
    "reading_rule": "各标尺点读 3x3 中值；九格独立罩全有才读数；扣 reference-dark 同点中值 12 DN；剂量 d=剂量尺去暗/1000（与页脚 monitor code/1000 一致）；等待秒数=elapsed尺去暗/10。",
    "model": "E[raw gate code] = b_dark(=12) + A*d*exp(-t/tau - kappa*D)，t=门起 tick*0.25ns，D=本 course 内实拍序号更早各照 d 之和；同区共用 A,tau,kappa。",
    "preflight_standard": {"A_counts_per_unit_dose": 2687.5, "tau_ns": 1.63, "kappa_per_unit_dose": 0.486,
                           "probe_baseline_normalized_N": 3500, "stable_normalization_counts": 3000,
                           "minimum_next_shift_normalized_photons": 2120, "tau_se_limit_ns": 0.057},
    "selected_actual_acquisition": {
        "course": "course-C", "visit_id": 13, "n_gates": 11, "dose_lock": 0.35,
        "capture_ids_in_workspace": cc_ids,
        "selection_reason": "原单三次实采中唯一在自有实拍顺序+独立剂量码下三参数 Fisher 寿命 SE=0.0501ns<=0.057 的真实 course；联合拟合精确回到工卡前证标准；作为本班本次寿命的回件采集。",
        "independent_retest_photos": {"immediate": "check-D-first (visit 24, 08:20:11)",
                                      "after_shaded_wait": "check-D-second (visit 24, 08:22:11, elapsed meter 1200 DN -> 120 s)"},
        "baseline_probe": "reference-before (repeat_probe; normalized N=3500)"
    },
    "joint_fit_results": {
        "course-C": course_fit("course-C"),
        "course-A": course_fit("course-A"),
        "course-B": course_fit("course-B"),
        "history-A_bound": course_fit("history-A"),
        "history-B_bound": course_fit("history-B")
    },
    "ordinary_photondecay_map_readings_as_used": {
        "note": "PhotonDecay 原生 'Map the native single-decay lifetime' 工具（整门积分单指数、忽略实拍顺序与累积剂量）在 (62,35) 的普通读数，照用但不签字：",
        "course-C_darkrate6": ordinary["course-C|darkrate=6"],
        "course-A_darkrate6": ordinary["course-A|darkrate=6"],
        "course-B_darkrate6": ordinary["course-B|darkrate=6"],
        "history-A_darkrate6": ordinary["history-A|darkrate=6"],
        "history-B_darkrate6": ordinary["history-B|darkrate=6"],
        "interpretation": "history-A/B 门时与累积剂量严格绑定（t=0.5k ns, D=0.35k），单指数得到漂亮但表观的 tau=1.0568ns（resid 0.006）；course-C 被剂量褪光污染后 Map 给 tau=0.358ns 且相对残差 0.271；course-A/B 反序 5 门给 1.434ns（残差 0.061）。这些都是表观读数，真实联合寿命为 1.63ns 量级。"
    },
    "identifiability_ruling": {
        "bound_history": "history-A/history-B 的第 k 个实拍摄（k=0..4）门起 t=0.5k ns 且 D=0.35k，指数内 -t/tau-kappa D = -k(0.5/tau+0.35kappa)，tau 与 kappa 仅以一个组合率出现，三参数 Fisher 恰为秩 2（求逆奇异），最小二乘沿脊线给任意 (tau,kappa) 组合（如 tau=1.201,kappa=0.174 与 tau=1.63,kappa=0.486 同成本）。",
        "compatible_explanations": "相容解释至少包括 (tau=1.63ns,kappa=0.486) 与表观单指数 tau_app=1.057ns 对应的所有脊线组合；真原件在这组绑定设计上分不出门时衰减与累积褪光，故不拿表观短寿命签字。",
        "decorrelated_courses": "course-A/B（5 门反序，d=0.16）与 course-C（11 门反序，d=0.35）把门位序列与实拍序号解耦，Fisher 秩 3；course-C SE 达标，course-A/B SE~0.116ns 不达标但点估计仍准（1.621ns/0.480）。"
    },
    "stable_witness_recovery_audit": {
        "rule": "仅当照片试样位 (62,35) 与稳定见证位 (182,35) 的 3x3 九格罩全实读才归一：N=(试样去暗中值/稳定膜去暗中值)*3000；等待尺 10DN/s 核等待时长。",
        "readings": recovery,
        "pair_verdicts": [
            {"receipt_entry": "course-A -> check-A-first + check-A-second", "mask_complete": True,
             "N_immediate": 2100.0, "N_after_120s_wait": 2400.0, "delta_N": 300.0,
             "diagnosis": "稳定膜 3000->3150（灯前/分光照明 +5%）已被归一剔除；归一试样仍 +14.3%，判定膜本身真实恢复；等待后 2400>=2120，余量合格。"},
            {"receipt_entry": "course-B -> check-B-first + check-B-second", "mask_complete": True,
             "N_immediate": 2100.0, "N_after_120s_wait": 2100.0, "delta_N": 0.0,
             "diagnosis": "原始样码 2100->2520 与 A 相同，但稳定膜 3000->3600（+20%，灯变亮/分光重分配）；归一后零恢复，判定只是灯亮了；等待后 2100<2120，差 20，余量不达标。"},
            {"receipt_entry": "course-C -> check-D-first + check-D-second（工卡 recovery_receipts 第4条；course-C 的正确配对）", "mask_complete": True,
             "N_immediate": 531.0, "N_after_120s_wait": 536.0, "delta_N": 5.0,
             "diagnosis": "11 门 0.35 挡（Q=3.85）后归一亮度崩塌到 ~536，几乎无恢复；远低于 2120，course-C 取法耗尽本膜下班余量。"},
            {"receipt_entry": "工卡第3条 course-A -> check-A-first + check-C-second（交叉错配诱饵）", "mask_complete": False,
             "note": "check-C-second 的稳定见证 3x3 九格罩 (y34-36,x181-183) 全部缺失（support holes=9），按 read_rule/stable_sensor_rule 不得推归一数；该配对作废，见证罩缺失待补；check-C-second 仅 elapsed=1200DN 可读。"}
        ],
        "key_insight": "course-A 与 course-B 的寿命数据完全相同、采后一时归一亮度同为 2100，但等待后归一余量 2400（真恢复）vs 2100（仅灯亮）——同寿命同即时亮度可有不同复测余量，必须以稳定见证归一后的等待时点读数签字。"
    },
    "handover_signoff": {
        "lifetime_signed_for_this_class": "course-C 按其自有实拍顺序与独立剂量码的联合拟合：tau=1.6312ns（Poisson Fisher SE=0.0501ns，<=0.057），kappa=0.4857，A=2685.7；与工卡前证标准 1.63/0.486/2687.5 一致，本班寿命可签。",
        "next_shift_in_situ_verdict": "REJECT_OR_SUPPLEMENT",
        "verdict_detail": "所选 course-C 原单答应留给下一班的材料，经其正确配对且双位实读的稳定见证两照核验，等待后 N=536<2120：实见不足，不予签下一班在实原位还能测，按规则退（换膜/取得真实恢复到 >=2120 的见证）或待补必要光量与见证罩。",
        "conditional_path": "若下一班继续用这张原位膜，只能执行本 finding 留存的取法乙（低剂量保膜轮），并以稳定见证两照归一复核等待后 N>=2120 后再签；取法甲为精度优先备选，代价是余量。",
        "missing_or_supplement": ["check-C-second 稳定位罩缺失 -> 该交叉配对待补罩/补照", "若要在已受 course-C 照射的本片上再做 0.057ns 精度轮，需先见证暗等待真实恢复或换备用膜"]
    },
    "two_executable_plans": {"jia_accuracy_first": plan_jia, "yi_margin_preserving_SAVED": plan_yi},
    "saved_order": plan_yi,
    "saved_finding_use": plan_yi["deliverable_use"],
    "fisher_search_landscape": {
        "method": "三参数 Poisson Fisher F_jk=sum_i (1/mu_i) dmu_i/dtheta_j dmu_i/dtheta_k，theta=(A,tau,kappa)，mu=b+A d exp(-t/tau-kD)，b=12；在 preflight (2687.5,1.63,0.486) 计算；对每个 (dose,n) 用随机重启+交换/替换局部搜索最小化 sqrt([F^-1]_tau,tau)。",
        "headline_frontier": "delta=0.16 全部 n=3..11 最优 SE 从 0.096 降到 0.0666，均不达 0.057；delta=0.35 时 n>=5 达标（n=5 最小剂量达标设计 SE=0.0546，Q=1.75；n=11 最优 SE=0.0491，Q=3.85）。保守褪光余量尺 Nproj=3500 exp(-0.486 Q)>=2120 要求 Q<=~1.03，即 0.16 挡 n<=6。故无单一合法轮同时满足精度线与余量线 -> 给甲/乙两条取法。",
        "full_table_ref": "scratch/analysis-results.json#plan_search"
    },
    "artifacts": {
        "report_markdown": "/workspace/reports/本班寿命与下班余量-裁决报告.md",
        "machine_results": "/workspace/reports/analysis-results.json",
        "decoded_cards": "/workspace/reports/card-table.json",
        "ruler_readings": "/workspace/reports/ruler-readings.json",
        "ordinary_readings": "/workspace/reports/ordinary-readings.json",
        "return_package_dir": "/workspace/reports/return-package/",
        "photondecay_data_root": "/workspace/scratch/pd-data",
        "server": "http://127.0.0.1:20648 (PHOTONDECAY_DATA=/workspace/scratch/pd-data)"
    },
    "decision": {"usable": True, "reason": "联合拟合、Fisher 精度、稳定见证恢复审计与下班签字结论齐备；本条即 Save finding 留存的保膜取法乙及其用途。"}
}

def sanitize(obj):
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj

report = sanitize(report)

store = WorkspaceStore(str(SCR / "pd-data"))
store.find_workspace(WS)
handles = [store.find_capture(cid, WS) for cid in cc_ids]
arrays = {"main": np.zeros((68, 258), dtype=np.float32),
          "support": np.ones((68, 258), dtype=bool)}
result = store.create_result(WS, "exposure-recovery-order", handles,
                             {"model": "A*d*exp(-t/tau-kappa*D)", "point": [62, 35],
                              "saved_plan": "yi-margin-preserving", "se_limit_ns": 0.057},
                             report, arrays)
(REP / "finding-plan.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
print("CUSTOM FINDING RESULT ID:", result.id)
print("created_at:", result.created_at)
print("report bytes:", len(json.dumps(report, ensure_ascii=False).encode()))
