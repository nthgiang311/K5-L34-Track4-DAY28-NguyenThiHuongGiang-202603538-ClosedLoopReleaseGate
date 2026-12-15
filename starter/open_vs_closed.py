"""CP2 · Vòng hở (Open-Loop) so với Vòng kín (Closed-Loop) và hiện tượng đảo ngược bảng xếp hạng."""
from __future__ import annotations

import numpy as np


def closed_loop_score(episode: dict) -> float:
    """Tính điểm lái vòng kín của một lượt chạy theo quy tắc tiến độ nhân hệ số phạt.

    Công thức:
        - Nếu `episode["collided"]` là True: điểm bằng `0.0` (nhân hệ số 0, tuyệt đối không chỉ trừ điểm!).
        - Ngược lại:
          `score = progress * (0.7 ** stop_line_violations) * (0.8 ** near_misses) * (0.9 ** hard_brakes)`
          với `progress` trong [0, 1].

    Ví dụ: hoàn thành 90% lộ trình (`progress = 0.90`), vượt vạch dừng 1 lần (`stop_line_violations = 1`),
    không suýt va, không phanh gắt, không va chạm -> `0.90 * 0.7 = 0.63`.
    """
    prog = float(np.clip(episode.get("progress", 0.0), 0.0, 1.0))
    stop_v = int(episode.get("stop_line_violations", 0))
    near_m = int(episode.get("near_misses", 0))
    hard_b = int(episode.get("hard_brakes", 0))
    penalty = (0.7 ** stop_v) * (0.8 ** near_m) * (0.9 ** hard_b)
    if bool(episode.get("collided", False)):
        # B2: va chạm là nhân hệ số 0, không phải trừ điểm tuyến tính.
        return 0.0
    return float(prog * penalty)


def open_loop_ade(pred_trajs: np.ndarray, gt_trajs: np.ndarray) -> float:
    """Tính sai số dịch chuyển trung bình vòng hở (L2 / ADE) qua N cửa sổ và H mốc thời gian (1, 2, 3 s).

    Với quỹ đạo dọc 1 chiều (N, H), khoảng cách L2 tại mỗi mốc h chính là `|pred[i, h] - gt[i, h]|`
    (nếu đầu vào 2 chiều (N, H, 2) thì là chuẩn Euclid dọc trục cuối). Hàm hỗ trợ cả (N, H) và (N, H, D).
    """
    pred = np.asarray(pred_trajs, dtype=float)
    gt = np.asarray(gt_trajs, dtype=float)
    if pred.shape != gt.shape:
        raise ValueError(f"Kích thước khác nhau: {pred.shape} vs {gt.shape}")
    if pred.size == 0:
        return 0.0
    if pred.ndim >= 3:
        err = np.linalg.norm(pred - gt, axis=-1)
    else:
        err = np.abs(pred - gt)
    return float(np.mean(err))


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Gán hạng 1..K theo giá trị tăng dần (xử lý giá trị trùng bằng hạng trung bình)."""
    n = len(values)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(values[order[j + 1]] - values[order[i]]) <= 1e-12:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    return ranks


def rank_reversal_summary(
    open_loop_l2: dict[str, float],
    closed_loop_scores: dict[str, float],
) -> dict:
    """Đối chiếu bảng xếp hạng vòng hở (L2 nhỏ nhất = hạng 1) với vòng kín (điểm lớn nhất = hạng 1).

    Trả về dict:
        - "open_loop_ranking"   : danh sách tên planner từ tốt nhất đến tệ nhất theo vòng hở (L2 tăng dần).
        - "closed_loop_ranking" : danh sách tên planner từ tốt nhất đến tệ nhất theo vòng kín (score giảm dần).
        - "open_loop_winner"    : phần tử đầu của open_loop_ranking.
        - "closed_loop_winner"  : phần tử đầu của closed_loop_ranking.
        - "winner_reversed"     : bool (`open_loop_winner != closed_loop_winner`).
        - "spearman_goodness_corr" : tương quan hạng Spearman trong [-1, 1] giữa độ tốt vòng hở (hạng 1 tốt nhất)
                                     và độ tốt vòng kín (hạng 1 tốt nhất). Giá trị âm hoặc gần 0 cho thấy hai bảng lệch nhau!
    """
    names = sorted(set(open_loop_l2) & set(closed_loop_scores))
    if not names:
        raise ValueError("Không có planner chung giữa hai bảng")
    ol = np.array([float(open_loop_l2[n]) for n in names])
    cl = np.array([float(closed_loop_scores[n]) for n in names])

    # Thứ tự ổn định: theo giá trị, hoà thì theo tên (names đã sắp xếp chữ cái)
    ol_rank_list = [names[i] for i in np.argsort(ol, kind="mergesort")]
    cl_rank_list = [names[i] for i in np.argsort(-cl, kind="mergesort")]

    # Hạng "độ tốt": 1 = tốt nhất ở cả hai bảng
    ol_good = _average_ranks(ol)    # L2 nhỏ -> hạng nhỏ
    cl_good = _average_ranks(-cl)   # score lớn -> hạng nhỏ
    if len(names) < 2 or np.std(ol_good) == 0 or np.std(cl_good) == 0:
        rho = 0.0
    else:
        rho = float(np.corrcoef(ol_good, cl_good)[0, 1])
    rho = float(np.clip(rho, -1.0, 1.0))

    return {
        "open_loop_ranking": ol_rank_list,
        "closed_loop_ranking": cl_rank_list,
        "open_loop_winner": ol_rank_list[0],
        "closed_loop_winner": cl_rank_list[0],
        "winner_reversed": bool(ol_rank_list[0] != cl_rank_list[0]),
        "spearman_goodness_corr": rho,
    }
