"""CP5 · Cổng phát hành tự động 6 quy tắc, kiểm định suy giảm độ trễ và thiết kế lá chắn an toàn."""
from __future__ import annotations

import numpy as np


def stress_degradation_drop(success_0ms: float, success_200ms: float) -> float:
    """Tính mức suy giảm tỷ lệ thành công khi tăng thêm 200 ms độ trễ toàn chuỗi.

    Giá trị DƯƠNG nghĩa là hệ thống bị tụt hiệu năng dưới áp lực độ trễ (ví dụ 0.90 -> 0.58 => drop = +0.32).
    """
    # B4: suy giảm = trước - sau (dương khi hiệu năng tụt).
    return float(success_0ms) - float(success_200ms)


def evaluate_release_gate(evidence: dict, thresholds: dict) -> dict:
    """Chấm một gói ứng viên qua cổng phát hành 6 quy tắc đã chốt trước khi đo.

    Các trường trong `evidence`:
        - `manifest_valid`          (bool)
        - `replay_within_tol`       (bool)
        - `frame_drop_rate`         (float)
        - `min_slice_delta`         (float, ví dụ -0.07 nghĩa là có lát cắt tụt 7 điểm %)
        - `closed_loop_wilson_low`  (float, cận dưới 95 % Wilson của tỷ lệ thành công vòng kín)
        - `reactive_grid_crash_rate`(float, tỷ lệ ô va chạm trên lưới kịch bản với tác nhân phản ứng)
        - `stress_200ms_success`    (float, tỷ lệ thành công vòng kín khi cộng thêm 200 ms độ trễ)

    Sáu quy tắc cần kiểm tra (theo đúng tên khoá):
        - `R1_replay_reproducible`: `manifest_valid and replay_within_tol`
        - `R2_realtime_latency`   : `frame_drop_rate <= thresholds["max_frame_drop_rate"]`
        - `R3_slice_non_regression`: `min_slice_delta >= -thresholds["max_slice_regression"]`
        - `R4_closed_loop_wilson` : `closed_loop_wilson_low >= thresholds["min_wilson_low"]`
        - `R5_scenario_grid_safety`: `reactive_grid_crash_rate <= thresholds["max_grid_crash_rate"]`
        - `R6_latency_robustness` : `stress_200ms_success >= thresholds["min_stress_200ms_success"]`

    Quy tắc ra quyết định `decision`:
        1. `"ROLLBACK"` (chặn khẩn cấp) nếu suy giảm nghiêm trọng:
           `min_slice_delta < thresholds["rollback_slice_delta"]` HOẶC
           `reactive_grid_crash_rate > thresholds["rollback_crash_rate"]`.
        2. `"PROMOTE"` nếu không rơi vào ROLLBACK và **cả 6 quy tắc đều True**.
        3. `"HOLD"` trong các trường hợp còn lại (giữ lại để bổ sung dữ liệu / chạy bóng).

    Trả về `{"passed_all": bool, "rules": dict[str, bool], "failed_rules": list[str], "decision": str}`.
    """
    ev, th = evidence, thresholds
    rules = {
        "R1_replay_reproducible": bool(ev["manifest_valid"]) and bool(ev["replay_within_tol"]),
        "R2_realtime_latency": float(ev["frame_drop_rate"]) <= float(th["max_frame_drop_rate"]),
        "R3_slice_non_regression": float(ev["min_slice_delta"]) >= -float(th["max_slice_regression"]),
        "R4_closed_loop_wilson": float(ev["closed_loop_wilson_low"]) >= float(th["min_wilson_low"]),
        "R5_scenario_grid_safety": float(ev["reactive_grid_crash_rate"]) <= float(th["max_grid_crash_rate"]),
        "R6_latency_robustness": float(ev["stress_200ms_success"]) >= float(th["min_stress_200ms_success"]),
    }
    rules = {k: bool(v) for k, v in rules.items()}
    failed = [k for k, ok in rules.items() if not ok]
    passed_all = len(failed) == 0

    rollback = (
        float(ev["min_slice_delta"]) < float(th["rollback_slice_delta"])
        or float(ev["reactive_grid_crash_rate"]) > float(th["rollback_crash_rate"])
    )
    if rollback:
        decision = "ROLLBACK"
    elif passed_all:
        decision = "PROMOTE"
    else:
        decision = "HOLD"
    return {"passed_all": passed_all, "rules": rules, "failed_rules": failed, "decision": decision}


def choose_release_plan(candidate_reports: dict[str, dict]) -> dict:
    """Chọn phương án phát hành từ bảng kết quả cổng của các ứng viên.

    Mỗi mục `candidate_reports[name]` có dạng:
        `{"gate": <kết quả từ evaluate_release_gate>, "closed_loop_wilson_low": float}`.

    Quy tắc:
        - Nhóm đạt cổng (`promoted`): các ứng viên có `gate["decision"] == "PROMOTE"`.
        - Nếu có ít nhất 1 ứng viên đạt cổng: chọn ứng viên có `closed_loop_wilson_low` cao nhất
          (nếu bằng nhau trong 1e-12 thì ưu tiên theo thứ tự chữ cái tên ứng viên), đặt `action = "PROMOTE"`.
        - Nếu KHÔNG có ứng viên nào đạt cổng: giữ nguyên bản đang chạy `selected_candidate = "keep_v1"`,
          đặt `action = "HOLD_ALL"`.

    Trả về dict:
        `{"selected_candidate": str, "action": str, "promoted_candidates": list[str], "blocked_candidates": list[str]}`.
    """
    names = sorted(candidate_reports)
    promoted = [n for n in names if candidate_reports[n]["gate"].get("decision") == "PROMOTE"]
    blocked = [n for n in names if n not in promoted]
    if not promoted:
        return {"selected_candidate": "keep_v1", "action": "HOLD_ALL",
                "promoted_candidates": [], "blocked_candidates": blocked}

    best = promoted[0]
    best_w = float(candidate_reports[best]["closed_loop_wilson_low"])
    for n in promoted[1:]:  # promoted đã theo thứ tự chữ cái -> hoà thì giữ tên đứng trước
        w = float(candidate_reports[n]["closed_loop_wilson_low"])
        if w > best_w + 1e-12:
            best, best_w = n, w
    return {"selected_candidate": best, "action": "PROMOTE",
            "promoted_candidates": promoted, "blocked_candidates": blocked}


def tune_safety_shield(tuning_scenarios: list[dict], run_episode_fn) -> dict:
    """Tinh chỉnh tham số lá chắn an toàn vòng kín `(shield_ttc_s, shield_brake)` bọc quanh `PercMLP` trên tập tuning.

    Mục tiêu thực chiến: `PercMLP` bị trần phanh yếu nên va chạm ở các ca cắt ngang sát.
    Thay vì bỏ hẳn `PercMLP`, hãy chọn cặp `(shield_ttc_s, shield_brake)` trên tập `tuning_scenarios`
    sao cho khi chạy `run_episode_fn("PercMLP", sc, follower_mode="reactive", shield_ttc_s=ttc, shield_brake=brk)`:
        1. Tỷ lệ va chạm (`collision_rate`) thấp nhất (lý tưởng = `0.0`).
        2. Trong các cặp đạt `collision_rate` nhỏ nhất, tối đa hoá điểm trung bình (`mean_score`, trong đó
           mỗi lượt không va chạm tính `progress * (0.8 ** near_misses) * (0.9 ** hard_brakes)` và va chạm = `0.0`)
           để tránh đặt `shield_ttc_s` quá lớn làm robot phanh gắt liên tục!

    Gợi ý không gian tìm kiếm: `shield_ttc_s` trong `[0.8, 1.1, 1.4, 1.8, 2.4]`, `shield_brake` trong `[1.6, 2.0, 2.3]`.
    Quy tắc hoà: nếu hai cặp có cùng `collision_rate` và cùng `mean_score` (chênh không quá `1e-9`), giữ cặp xuất hiện
    TRƯỚC khi duyệt lưới (vòng ngoài `shield_ttc_s` tăng dần, vòng trong `shield_brake` tăng dần).

    Sự thật về mô phỏng (đọc từ `lib/sim.py`, `run_episode`), để bạn không phải đoán:
        - Lá chắn chỉ chạy khi bộ nhận thức đang thấy vật cản; TTC cảm nhận = `obs_gap / (v_ego - obs_v_lead)`.
          Khi TTC cảm nhận `< shield_ttc_s`, lệnh gia tốc bị ép `min(lệnh, -shield_brake)` (m/s²).
        - Lệnh còn đi qua hàng đợi độ trễ (mặc định cơ sở 0,10 s) trước khi robot thực thi.
        - Một lượt bị tính 1 lần `hard_brake` mỗi khi gia tốc thực thi xuống dưới `-1.95` m/s² (chuỗi bước liên tục
          chỉ tính 1 lần); do đó `shield_brake` = 1.6 không bao giờ gây `hard_brake`, còn 2.0 và 2.3 thì có.
        - Một lượt bị tính 1 lần `near_miss` khi tốc độ áp sát `> 0` và `khoảng hở thật / tốc độ áp sát < 0.75` s.
        - Tham số `shield_brake` mặc định của `run_episode` là `2.2`, không nằm trong lưới `[1.6, 2.0, 2.3]`.
        - Mỗi lượt chạy dài 220 bước (11,0 s, dt = 0,05 s); đích `x_goal = 12.5` m; `success` cần `progress >= 0.78`.
    Trả về dict:
        `{"shield_ttc_s": float, "shield_brake": float, "tuning_collision_rate": float, "tuning_mean_score": float}`.
    """
    ttc_grid = [0.8, 1.1, 1.4, 1.8, 2.4]
    brake_grid = [1.6, 2.0, 2.3]
    best = None
    for ttc in ttc_grid:
        for brk in brake_grid:
            eps = [run_episode_fn("PercMLP", sc, follower_mode="reactive", shield_ttc_s=ttc, shield_brake=brk)
                   for sc in tuning_scenarios]
            n = max(1, len(eps))
            crashes = sum(1 for e in eps if bool(e["collided"]))
            scores = [0.0 if bool(e["collided"]) else
                      float(e["progress"]) * (0.8 ** int(e["near_misses"])) * (0.9 ** int(e["hard_brakes"]))
                      for e in eps]
            cr = crashes / n
            ms = float(np.mean(scores)) if scores else 0.0
            if best is None:
                better = True
            elif cr < best["tuning_collision_rate"] - 1e-9:
                better = True
            elif abs(cr - best["tuning_collision_rate"]) <= 1e-9 and ms > best["tuning_mean_score"] + 1e-9:
                better = True
            else:
                better = False
            if better:
                best = {"shield_ttc_s": float(ttc), "shield_brake": float(brk),
                        "tuning_collision_rate": float(cr), "tuning_mean_score": ms}
    return best


def safe_policy_action(obs: dict) -> float:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế hàm điều khiển vòng kín an toàn cho robot.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói kịch bản ẩn (`t4d28-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống thực tế khắc nghiệt ngoài phân phối mẫu: mặt đường ướt giảm hiệu lực phanh, độ trễ
        tín hiệu cao & dao động, nhiễu đo khoảng cách, rớt khung cảm biến, người đi bộ dừng đột ngột giữa đường,
        và hành lang dài yêu cầu giữ đúng tốc độ tiến độ (không được đi bò rùa để né va chạm!).

    Đầu vào `obs` (dict tại mỗi bước 0,05 s):
        - `v_ego`        : float, vận tốc hiện tại của robot (m/s)
        - `v_cruise`     : float, vận tốc hành trình mục tiêu (m/s)
        - `obs_gap`      : float | None, khoảng hở đo được tới vật cản phía trước (m), `None` nếu đường trống
        - `obs_v_lead`   : float | None, vận tốc ước lượng của vật cản phía trước (m/s)
        - `obs_age_s`    : float, tuổi của khung cảm biến gần nhất (s; > 0 nếu vừa bị rớt khung)
        - `est_delay_s`  : float, độ trễ hệ thống ước lượng (s)
        - `road_wet`     : bool, True nếu mặt đường đang ướt (hiệu lực phanh thực tế bị giảm)
        - `base_perc_cmd`: float, lệnh gia tốc mà `PercMLP` đề xuất

    Đầu ra:
        - `a_cmd` (float) trong đoạn `[-2.4, +1.0]` m/s² (giá trị ngoài đoạn bị cắt về đoạn này).

    Sự thật về mô phỏng (đọc từ `lib/sim.py`, `run_custom_policy_episode`; không phải lời giải):
        - Lệnh đi qua hàng đợi độ trễ `est_delay_s` rồi mới thực thi; lệnh phanh (âm) bị nhân với `brake_eff`
          của kịch bản (mặc định `1.0`; nhỏ hơn 1 nghĩa là phanh thực tế yếu đi, `road_wet` chỉ là cờ báo cho bạn).
        - `hard_brake` được tính 1 lần mỗi khi gia tốc THỰC THI (sau nhân `brake_eff`) xuống dưới `-1.95` m/s².
        - `near_miss` được tính 1 lần mỗi khi tốc độ áp sát `> 0` và `khoảng hở thật / tốc độ áp sát < 0.70` s.
        - Mỗi lượt dài 220 bước (11,0 s, dt = 0,05 s); `x_goal` mặc định 12.5 m; `success` cần `progress >= 0.80`.

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        Không va chạm + hoàn thành tiến độ lộ trình + hạn chế suýt va (`near_miss`) và phanh giật (`hard_brake`).
    """
    import math

    P = _SAFE_POLICY_PARAMS
    v = max(0.0, float(obs.get("v_ego", 0.0) or 0.0))
    v_cruise = float(obs.get("v_cruise", 1.65) or 1.65)
    gap = obs.get("obs_gap")
    v_lead = obs.get("obs_v_lead")
    age = max(0.0, float(obs.get("obs_age_s", 0.0) or 0.0))
    tau = max(0.0, float(obs.get("est_delay_s", 0.10) or 0.0))
    # Đường ướt: giả định hiệu lực phanh còn ~60 %, lập kế hoạch phanh nhẹ hơn và sớm hơn.
    eff = P["wet_factor"] if bool(obs.get("road_wet", False)) else 1.0
    # Lệnh phanh mạnh nhất mà gia tốc thực thi vẫn trên ngưỡng hard_brake (-1.95 m/s²).
    a_min = max(-2.4, -1.9 / eff)

    if gap is None:
        # Đường trống: bám vận tốc hành trình (không bò chậm để né va chạm).
        _SAFE_POLICY_STATE["gap"] = None
        return float(np.clip(P["k"] * (v_cruise - v), a_min, P["a_max"]))

    vl = max(0.0, float(v_lead or 0.0))
    meas = float(gap)

    # 1) Bộ lọc khoảng hở: dự báo theo động học, trộn với khung đo mới (chống nhiễu & rớt khung).
    g_prev = _SAFE_POLICY_STATE["gap"]
    if g_prev is not None:
        g_prev = g_prev + (vl - v) * 0.05
    if g_prev is None or abs(meas - g_prev) > 1.2:
        g_f = meas                      # vật cản mới xuất hiện -> khởi tạo lại
    elif age > 0.0:
        g_f = g_prev                    # khung bị rớt: chỉ dùng dự báo, không tin số đo cũ
    else:
        g_f = g_prev + P["alpha"] * (meas - g_prev)
    _SAFE_POLICY_STATE["gap"] = g_f
    if age == 0.0:
        g_f = min(g_f, meas + 0.3)      # không lạc quan hơn số đo quá nhiều

    # 2) Bù độ trễ: trong thời gian lệnh nằm trong hàng đợi robot vẫn tiến thêm v * tau.
    g = g_f - v * (tau + 0.05) - P["noise_m"]
    avail = max(0.0, g - P["s0"])
    b = P["b_plan"] * eff
    # Tốc độ lớn nhất còn dừng kịp nếu vật cản dừng đột ngột (trường hợp xấu nhất).
    v_safe = math.sqrt(2.0 * b * avail)
    # Nếu vật cản đang đi cùng chiều thì được bám theo, giữ khoảng thời gian an toàn.
    v_follow = vl + avail / max(P["th"] + tau, 0.2)
    v_tgt = min(v_cruise, max(v_safe, min(v_follow, v_safe + vl)))
    a = P["k"] * (v_tgt - v)

    # 3) Nhánh khẩn cấp: TTC thấp hoặc cần giảm tốc vượt mức phanh mềm.
    v_close = v - vl
    if v_close > 1e-3:
        req = v_close * v_close / (2.0 * max(g - 0.25, 0.05))
        ttc = max(g, 0.01) / v_close
        if ttc < P["ttc_em"] or req > b:
            a_need = -req / eff * P["em_gain"]
            # Chỉ chấp nhận phanh gắt (bị phạt hard_brake) khi phanh mềm thật sự không đủ.
            lo = -2.4 if req > P["hard_req"] * eff else a_min
            return float(np.clip(min(a, a_need), lo, P["a_max"]))
    return float(np.clip(a, a_min, P["a_max"]))


# Tham số chung (không gắn theo MSHV), chọn bằng stress-test trên P1, P2 và dữ liệu riêng với các biến thể
# đường ướt, trễ cao, nhiễu đo, rớt khung, người dừng đột ngột và hành lang dài.
_SAFE_POLICY_PARAMS = {
    "k": 2.0,            # hệ số bám vận tốc mục tiêu
    "a_max": 1.0,        # gia tốc tối đa
    "b_plan": 1.0,       # mức giảm tốc lập kế hoạch (m/s², trên đường khô)
    "s0": 0.75,          # khoảng hở dừng tối thiểu (m)
    "th": 0.35,          # khoảng thời gian bám theo (s)
    "noise_m": 0.15,     # biên dự phòng cho nhiễu đo khoảng cách (m)
    "wet_factor": 0.6,   # hiệu lực phanh giả định khi đường ướt
    "alpha": 0.35,       # hệ số trộn số đo mới trong bộ lọc khoảng hở
    "ttc_em": 1.2,       # ngưỡng TTC kích hoạt nhánh khẩn cấp (s)
    "em_gain": 1.1,      # hệ số dư cho mức giảm tốc khẩn cấp
    "hard_req": 2.1,     # mức giảm tốc cần thiết (m/s²) trên đó mới cho phép phanh gắt
}
# Trạng thái bộ lọc giữa các bước; tự reset khi đường trống (đầu mỗi lượt / khi vật cản rời đi).
_SAFE_POLICY_STATE = {"gap": None}
