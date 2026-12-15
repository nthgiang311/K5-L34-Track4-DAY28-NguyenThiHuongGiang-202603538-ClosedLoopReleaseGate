"""CP3 · Chỉ số nguy hiểm TTC, độ bao phủ ô miền vận hành (Coverage) và tác nhân phản ứng (Reactive Agents)."""
from __future__ import annotations

import numpy as np


def min_ttc(gaps_m: np.ndarray, ego_speeds: np.ndarray, lead_speeds: np.ndarray) -> float:
    """Tính thời gian đến va chạm nhỏ nhất (minimum Time-To-Collision, giây) dọc theo một lượt chạy.

    Quy tắc:
        - Nếu mảng rỗng: trả `float("inf")`.
        - Nếu có bất kỳ thời điểm nào `gaps_m <= 0.0`: đã chạm, trả `0.0`.
        - Tại các thời điểm tốc độ tiếp cận `v_close = ego_speeds - lead_speeds > 1e-6`:
          `ttc = gaps_m / v_close`. Các thời điểm không tiến lại gần (`v_close <= 1e-6`) có `ttc = inf`.
        - Trả về giá trị nhỏ nhất của `ttc`.

    Ví dụ: gap = [4.0, 3.0], ego = [2.0, 2.0], lead = [0.5, 0.5] -> v_close = 1.5 -> min_ttc = 3.0 / 1.5 = 2.0 s.
    """
    gaps = np.asarray(gaps_m, dtype=float).ravel()
    ego = np.asarray(ego_speeds, dtype=float).ravel()
    lead = np.asarray(lead_speeds, dtype=float).ravel()
    if gaps.size == 0:
        return float("inf")
    if np.any(gaps <= 0.0):
        return 0.0
    v_close = ego - lead
    closing = v_close > 1e-6
    if not np.any(closing):
        return float("inf")
    return float(np.min(gaps[closing] / v_close[closing]))


def scenario_grid_coverage(
    log_params: np.ndarray,
    gap_bins: np.ndarray,
    speed_bins: np.ndarray,
) -> dict:
    """Đo độ bao phủ miền vận hành theo số ô tham số có dữ liệu, không đếm tổng số đoạn log.

    Tham số:
        log_params : mảng (N, 2) gồm các cặp `(gap_m, speed_mps)` khai thác từ nhật ký.
        gap_bins   : mảng tăng dần dài G + 1 định nghĩa G khoảng dọc trục khoảng hở.
        speed_bins : mảng tăng dần dài S + 1 định nghĩa S khoảng dọc trục tốc độ.
                     (Dùng quy ước `np.histogram2d`: ô cuối cùng gồm cả biên phải).

    Trả về dict:
        - "total_cells"    : G * S
        - "covered_cells"  : số ô có ít nhất 1 sự kiện trong log
        - "empty_cells"    : số ô chưa có sự kiện nào (cần dựng thêm bằng mô phỏng)
        - "coverage_ratio" : covered_cells / total_cells
    """
    gb = np.asarray(gap_bins, dtype=float)
    sb = np.asarray(speed_bins, dtype=float)
    total = int((len(gb) - 1) * (len(sb) - 1))
    params = np.asarray(log_params, dtype=float).reshape(-1, 2)
    if params.shape[0] == 0 or total <= 0:
        covered = 0
    else:
        hist, _, _ = np.histogram2d(params[:, 0], params[:, 1], bins=[gb, sb])
        covered = int(np.count_nonzero(hist > 0))
    return {
        "total_cells": total,
        "covered_cells": covered,
        "empty_cells": total - covered,
        "coverage_ratio": float(covered / total) if total > 0 else 0.0,
    }


def compare_agent_modes(replay_episodes: list[dict], reactive_episodes: list[dict]) -> dict:
    """So sánh kết luận vòng kín khi xe/người phía sau phát lại cứng (replay) so với biết phản ứng (reactive).

    Mỗi phần tử trong danh sách là kết quả trả về từ `lib.sim.run_episode`.
    Trả về dict:
        - "n_episodes"                   : tổng số lượt
        - "replay_total_collisions"      : số lượt có `collided == True` ở chế độ replay
        - "replay_rear_collisions"       : số lượt có `rear_collision == True` ở chế độ replay
        - "reactive_total_collisions"    : số lượt có `collided == True` ở chế độ reactive
        - "reactive_rear_collisions"     : số lượt có `rear_collision == True` ở chế độ reactive
        - "false_rear_collisions_removed": `replay_rear_collisions - reactive_rear_collisions`
    """
    def _count(eps, key):
        return int(sum(1 for e in eps if bool(e.get(key, False))))

    rep_rear = _count(replay_episodes, "rear_collision")
    rea_rear = _count(reactive_episodes, "rear_collision")
    return {
        "n_episodes": int(len(replay_episodes)),
        "replay_total_collisions": _count(replay_episodes, "collided"),
        "replay_rear_collisions": rep_rear,
        "reactive_total_collisions": _count(reactive_episodes, "collided"),
        "reactive_rear_collisions": rea_rear,
        "false_rear_collisions_removed": rep_rear - rea_rear,
    }


def find_failure_boundary(
    planner: str,
    gaps_grid: np.ndarray,
    delays_ms: np.ndarray,
    run_episode_fn,
) -> dict:
    """Quét lưới kịch bản 2 chiều `(delay_ms × gap_cut)` trực tiếp trên trình mô phỏng để tìm biên an toàn.

    Với mỗi mức độ trễ `d_ms` trong `delays_ms` và mỗi khoảng hở `g` trong `gaps_grid` (đã sắp xếp tăng dần):
        Chạy `run_episode_fn(planner, {"v_init": 1.85, "t_cut": 2.0, "gap_cut": float(g), "v_lead": 0.05}, extra_delay_s=d_ms / 1000.0)`.
    Định nghĩa **biên khoảng hở an toàn tối thiểu `gap_crit(d_ms)`**:
        Là giá trị `g` NHỎ NHẤT trong `gaps_grid` sao cho TẤT CẢ các ô có khoảng hở `>= g` ở cùng mức `d_ms`
        đều không va chạm (`collided == False`). Nếu ngay cả khoảng hở lớn nhất cũng va chạm thì ghi `float("inf")`.

    Trả về dict:
        - "crash_matrix"   : mảng (len(delays_ms), len(gaps_grid)) gồm 1.0 (va chạm) và 0.0 (an toàn)
        - "crash_rate"     : tỷ lệ ô va chạm trên toàn lưới
        - "critical_gaps"  : list[float] dài len(delays_ms) chứa `gap_crit` ứng với từng mức trễ
    """
    gaps = np.sort(np.asarray(gaps_grid, dtype=float).ravel())
    delays = np.asarray(delays_ms, dtype=float).ravel()
    crash = np.zeros((len(delays), len(gaps)), dtype=float)
    for i, d_ms in enumerate(delays):
        for j, g in enumerate(gaps):
            sc = {"v_init": 1.85, "t_cut": 2.0, "gap_cut": float(g), "v_lead": 0.05}
            ep = run_episode_fn(planner, sc, extra_delay_s=float(d_ms) / 1000.0)
            crash[i, j] = 1.0 if bool(ep.get("collided", False)) else 0.0

    critical = []
    for i in range(len(delays)):
        row = crash[i]
        g_crit = float("inf")
        # Đi từ khoảng hở lớn nhất về nhỏ dần; dừng ở ô va chạm đầu tiên gặp phải.
        for j in range(len(gaps) - 1, -1, -1):
            if row[j] > 0.5:
                break
            g_crit = float(gaps[j])
        critical.append(g_crit)
    return {
        "crash_matrix": crash,
        "crash_rate": float(np.mean(crash)) if crash.size else 0.0,
        "critical_gaps": critical,
    }
