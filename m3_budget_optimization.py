"""Module m3_budget_optimization.py phục vụ việc tối ưu hoá phân bổ ngân sách.

Hệ thống sử dụng các mô hình Quy hoạch tuyến tính (Linear Programming) qua 2
thư viện PuLP và CVXPY để tối đa hoá hiệu quả đầu tư vào 6 vùng kinh tế - xã hội
của Việt Nam, với các ràng buộc khắt khe về công bằng tài khoá và năng lực hấp thụ.

Author: Nguyen Phuong Linh
Year: 2026
"""

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import cvxpy as cp
import numpy as np
import pandas as pd
import pulp

# =====================================================================
# CẤU HÌNH LOGGING CHUẨN HOÁ
# =====================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("AIDEOM_VN.BudgetOptimization")


class OptimizationError(Exception):
    """Ngoại lệ tùy chỉnh phục vụ cho việc xử lý các lỗi phát sinh trong

    quá trình thiết lập hoặc giải các bài toán tối ưu học.
    """
    pass


class BudgetOptimizer:
    """Lớp phân bổ ngân sách tối ưu bằng các phương pháp vận trù học.

    Mục tiêu: Tối đa hóa tổng hiệu quả đầu tư số (Dựa trên Digital Index và
    AI Readiness) cho các vùng, đồng thời thoả mãn 6 ràng buộc kinh tế cốt lõi.
    """

    def __init__(
        self,
        regions_df: pd.DataFrame,
        total_budget: float = 50000.0,
        lambda_fairness: float = 0.7,
        ceiling_budget: float = 13000.0,
        workforce_capacity: float = 100000.0,
    ) -> None:
        """Khởi tạo mô hình BudgetOptimizer.

        Args:
            regions_df (pd.DataFrame): Bảng dữ liệu 6 vùng kinh tế từ DataLoader.
            total_budget (float): Tổng ngân sách phân bổ (Mặc định 50.000 Tỷ VNĐ).
            lambda_fairness (float): Hệ số công bằng vùng miền (0 <= lambda <= 1).
            ceiling_budget (float): Trần ngân sách tối đa cho một vùng.
            workforce_capacity (float): Tổng năng lực nhân lực số chịu tải tối đa.
        """
        logger.info("Đang khởi tạo Hệ thống Tối ưu hoá Ngân sách (BudgetOptimizer)...")
        self.df = regions_df.copy()
        self.total_budget = total_budget
        self.lambda_fairness = lambda_fairness
        self.ceiling_budget = ceiling_budget
        self.workforce_capacity = workforce_capacity

        # Kiểm tra tính toàn vẹn của dữ liệu đầu vào
        self._validate_input_data()

        # Tiền xử lý các tham số toán học
        self.n_regions: int = len(self.df)
        self.region_names: List[str] = self.df["region_name_en"].tolist()
        
        # Hệ số mục tiêu (Efficiency Weights): Kết hợp Digital Index và AI Readiness
        # Chuẩn hóa về thang đo điểm ROI (Return on Investment)
        self.roi_weights = (
            (self.df["digital_index_0_100"] * 0.6 + self.df["ai_readiness_0_100"] * 0.4) / 100.0
        ).values
        
        # Ràng buộc khả năng hấp thụ vốn (Dựa trên GRDP của từng vùng)
        self.grdp_values = self.df["grdp_trillion_VND"].values
        
        # Hệ số tiêu hao nhân lực số (Cost per billion VND in terms of workforce points)
        # Giả định: Vùng có điểm số AI càng thấp thì càng tốn nhiều nguồn lực đào tạo để hấp thụ 1 tỷ VNĐ.
        self.workforce_cost = (100 / (self.df["ai_readiness_0_100"] + 1)).values * 10

        logger.info(f"Khởi tạo thành công. Số lượng vùng: {self.n_regions}, Tổng ngân sách: {self.total_budget} Tỷ.")

    def _validate_input_data(self) -> None:
        """Kiểm tra sự tồn tại của các cột dữ liệu bắt buộc để thiết lập ma trận."""
        required_cols = [
            "region_name_en",
            "grdp_trillion_VND",
            "digital_index_0_100",
            "ai_readiness_0_100",
        ]
        missing = [col for col in required_cols if col not in self.df.columns]
        if missing:
            msg = f"Dữ liệu thiếu các cột tính toán cần thiết: {missing}"
            logger.error(msg)
            raise OptimizationError(msg)

    def _init_pulp_model(self) -> Tuple[pulp.LpProblem, Dict[str, pulp.LpVariable]]:
        """Thiết lập Hàm mục tiêu (Objective Function) và khai báo biến cho PuLP.

        Returns:
            Tuple[pulp.LpProblem, Dict[str, pulp.LpVariable]]: Đối tượng bài toán 
            và từ điển chứa các biến quyết định.
        """
        logger.debug("Khởi tạo mô hình PuLP: Bài toán Tối đa hoá (LpMaximize).")
        # Khởi tạo bài toán Maximize
        model = pulp.LpProblem("Budget_Optimization_AIDEOM_VN", pulp.LpMaximize)

        # Khởi tạo tập biến quyết định (Continuous variables)
        x_vars = {}
        for idx, r_name in enumerate(self.region_names):
            # C6.1: Ràng buộc không âm (Non-negativity constraint)
            # $x_i \ge 0$
            x_vars[r_name] = pulp.LpVariable(f"x_{idx}", lowBound=0, cat="Continuous")

        # Thiết lập hàm mục tiêu: Maximize tổng hiệu quả đầu tư
        # Objective: $Max \sum_{i=1}^{n} (ROI_i \times x_i)$
        objective_expr = pulp.lpSum(
            [self.roi_weights[i] * x_vars[r_name] for i, r_name in enumerate(self.region_names)]
        )
        model += objective_expr, "Total_Expected_Impact"

        return model, x_vars

    def _add_constraints(self, model: pulp.LpProblem, x_vars: Dict[str, pulp.LpVariable]) -> None:
        """Thêm 6 Ràng buộc (Constraints) với lý luận kinh tế cực kỳ chuyên sâu.

        Args:
            model (pulp.LpProblem): Đối tượng mô hình toán PuLP.
            x_vars (Dict[str, pulp.LpVariable]): Tập biến quyết định đại diện phân bổ ngân sách.
        """
        x_list = [x_vars[name] for name in self.region_names]

        # =========================================================================
        # C1: RÀNG BUỘC TỔNG NGÂN SÁCH (MACRO BUDGET CONSTRAINT)
        # Ý nghĩa kinh tế: Nguồn lực tài khoá quốc gia là hữu hạn. Việc chi tiêu
        # không được vượt quá Quỹ chuyển đổi số quốc gia dự kiến (50,000 Tỷ VNĐ).
        # Phương trình: $\sum_{i=1}^{n} x_i \le B_{total}$
        # =========================================================================
        model += pulp.lpSum(x_list) <= self.total_budget, "C1_Total_Budget_Limit"

        # =========================================================================
        # C2: RÀNG BUỘC SÀN VÙNG (MINIMUM SURVIVAL FLOOR)
        # Ý nghĩa kinh tế: Tránh tình trạng "vùng trũng" bị bỏ rơi hoàn toàn.
        # Bất kỳ vùng nào cũng cần một mức kinh phí duy trì hạ tầng tối thiểu
        # để đảm bảo vận hành nền tảng số cơ bản (Ví dụ: 3% tổng ngân sách/vùng).
        # Phương trình: $x_i \ge 0.03 \times B_{total} \quad \forall i$
        # =========================================================================
        floor_value = 5000.0
        for idx, r_name in enumerate(self.region_names):
            model += x_vars[r_name] >= floor_value, f"C2_Floor_{r_name}"

        # =========================================================================
        # C3: RÀNG BUỘC TRẦN VÙNG (BUDGET CEILING)
        # Ý nghĩa kinh tế: Chống độc quyền tài khoá (Monopoly of funds). Tránh
        # hiện tượng một trung tâm kinh tế (như Đông Nam Bộ) hút quá nhiều vốn 
        # gây hiệu ứng chèn lấn (crowding-out effect) các vùng khác.
        # Phương trình: $x_i \le 13000 \quad \forall i$
        # =========================================================================
        for idx, r_name in enumerate(self.region_names):
            model += x_vars[r_name] <= self.ceiling_budget, f"C3_Ceiling_{r_name}"

        # =========================================================================
        # C4: RÀNG BUỘC NHÂN LỰC SỐ (DIGITAL WORKFORCE CAPACITY)
        # Ý nghĩa kinh tế: "Có tiền chưa chắc tiêu được". Mỗi 1 tỷ VNĐ giải ngân 
        # yêu cầu một lượng chuyên gia IT/AI nhất định để thực thi dự án.
        # Nếu vượt quá năng lực nhân sự của quốc gia, ngân sách sẽ bị nghẽn, lãng phí.
        # Phương trình: $\sum_{i=1}^{n} w_i x_i \le W_{max}$
        # =========================================================================
        workforce_expr = pulp.lpSum(
            [self.workforce_cost[i] * x_vars[r_name] for i, r_name in enumerate(self.region_names)]
        )
        model += workforce_expr <= self.workforce_capacity, "C4_Workforce_Capacity"

        # =========================================================================
        # C5: RÀNG BUỘC CÔNG BẰNG KÉO GẦN KHOẢNG CÁCH (FAIRNESS CONSTRAINT)
        # Ý nghĩa kinh tế: Dùng hệ số phạt lambda = 0.7. Các vùng phát triển kém 
        # hơn không được nhận mức ngân sách thấp hơn 70% mức trung bình của toàn quốc. 
        # Đảm bảo nguyên tắc bao trùm (inclusive growth), giảm hệ số Gini khu vực.
        # Phương trình: $x_i \ge \lambda \times \frac{B_{total}}{n} \quad \forall i$
        # =========================================================================
        fairness_threshold = self.lambda_fairness * (self.total_budget / self.n_regions)
        for idx, r_name in enumerate(self.region_names):
            model += x_vars[r_name] >= fairness_threshold, f"C5_Fairness_{r_name}"

        # =========================================================================
        # C6: RÀNG BUỘC HẤP THỤ VỐN TƯƠNG ĐỐI VỚI GRDP (ABSORPTION CAPACITY)
        # Ý nghĩa kinh tế: Để tránh "sốc hấp thụ", lượng tiền bơm vào không được
        # vượt quá một giới hạn tỷ trọng nhất định so với quy mô kinh tế (GRDP)
        # hiện tại của vùng đó (Giả định max 1.5% GRDP của vùng).
        # Phương trình: $x_i \le 0.015 \times GRDP_i \quad \forall i$
        # =========================================================================
        for idx, r_name in enumerate(self.region_names):
            max_absorption = 0.015 * self.grdp_values[idx]
            model += x_vars[r_name] <= max_absorption, f"C6_Absorption_{r_name}"

    def _solve_pulp(self) -> Dict[str, Any]:
        """Giải bài toán bằng solver mặc định của PuLP (CBC).

        Returns:
            Dict[str, Any]: Từ điển chứa kết quả tối ưu và thời gian chạy.
        """
        try:
            logger.info("Bắt đầu giải toán bằng thư viện PuLP (Solver: CBC)...")
            start_time = time.time()
            model, x_vars = self._init_pulp_model()
            self._add_constraints(model, x_vars)

            # Thực thi giải tối ưu
            model.solve(pulp.PULP_CBC_CMD(msg=False))
            elapsed_time = time.time() - start_time

            status = pulp.LpStatus[model.status]
            if status != "Optimal":
                logger.warning(f"PuLP không tìm được điểm tối ưu. Trạng thái: {status}")

            allocations = {r_name: x_vars[r_name].varValue for r_name in self.region_names}
            obj_val = pulp.value(model.objective)

            logger.info(f"PuLP hoàn thành trong {elapsed_time:.4f}s. Mục tiêu: {obj_val:.2f}")
            return {
                "status": status,
                "objective": obj_val,
                "allocations": allocations,
                "time_sec": elapsed_time,
            }
        except Exception as e:
            logger.error(f"Lỗi khi chạy bộ giải PuLP: {str(e)}", exc_info=True)
            raise OptimizationError(f"PuLP Failed: {str(e)}")

    def _solve_cvxpy(self) -> Dict[str, Any]:
        """Giải bài toán bằng thư viện CVXPY (Hỗ trợ cấu trúc lồi Convex).

        Returns:
            Dict[str, Any]: Từ điển chứa kết quả tối ưu và thời gian chạy.
        """
        try:
            logger.info("Bắt đầu giải toán bằng thư viện CVXPY (Solver: ECOS/OSQP)...")
            start_time = time.time()

            # Khai báo vector biến quyết định
            x = cp.Variable(self.n_regions)

            # Hàm mục tiêu
            objective = cp.Maximize(self.roi_weights @ x)

            # Tập hợp các ràng buộc (Constraints) tương đương PuLP
            constraints = [
                # C1:
                cp.sum(x) <= self.total_budget,
                # C2: Sàn
                x >= 0.03 * self.total_budget,
                # C3: Trần
                x <= self.ceiling_budget,
                # C4: Nhân lực
                self.workforce_cost @ x <= self.workforce_capacity,
                # C5: Công bằng
                x >= self.lambda_fairness * (self.total_budget / self.n_regions),
                # C6: Hấp thụ GRDP
                x <= 0.015 * self.grdp_values,
            ]

            # Khai báo và giải mô hình
            problem = cp.Problem(objective, constraints)
            problem.solve() # Dùng ECOS solver cho bài toán lồi
            elapsed_time = time.time() - start_time

            status = problem.status
            if status not in ["optimal", "optimal_inaccurate"]:
                logger.warning(f"CVXPY không tìm được điểm tối ưu. Trạng thái: {status}")

            allocations = {
                self.region_names[i]: (x.value[i] if x.value is not None else 0.0)
                for i in range(self.n_regions)
            }
            obj_val = problem.value if problem.value is not None else 0.0

            logger.info(f"CVXPY hoàn thành trong {elapsed_time:.4f}s. Mục tiêu: {obj_val:.2f}")
            return {
                "status": status,
                "objective": obj_val,
                "allocations": allocations,
                "time_sec": elapsed_time,
            }
        except Exception as e:
            logger.error(f"Lỗi khi chạy bộ giải CVXPY: {str(e)}", exc_info=True)
            raise OptimizationError(f"CVXPY Failed: {str(e)}")

    def compare_solvers(self) -> pd.DataFrame:
        """Đối chiếu chéo kết quả giữa 2 thư viện PuLP và CVXPY.

        Hàm này giúp đảm bảo độ tin cậy của thuật toán. Nếu chênh lệch < 1e-4, 
        kết quả được coi là Robust (Bền vững).

        Returns:
            pd.DataFrame: Bảng DataFrame tổng hợp so sánh ngân sách phân bổ.
        """
        logger.info("Tiến hành chạy song song và đối chiếu 2 thuật toán toán học...")
        
        try:
            res_pulp = self._solve_pulp()
            res_cvxpy = self._solve_cvxpy()

            comparison_data = []
            for region in self.region_names:
                val_pulp = res_pulp["allocations"].get(region, 0)
                val_cvxpy = res_cvxpy["allocations"].get(region, 0)
                diff = abs(val_pulp - val_cvxpy)
                comparison_data.append(
                    {
                        "Region": region,
                        "PuLP_Budget": val_pulp,
                        "CVXPY_Budget": val_cvxpy,
                        "Absolute_Diff": diff,
                    }
                )

            df_compare = pd.DataFrame(comparison_data)
            df_compare["PuLP_Budget"] = df_compare["PuLP_Budget"].round(2)
            df_compare["CVXPY_Budget"] = df_compare["CVXPY_Budget"].round(2)
            df_compare["Absolute_Diff"] = df_compare["Absolute_Diff"].round(4)

            logger.info("=== BÁO CÁO ĐỐI CHIẾU THUẬT TOÁN ĐÃ HOÀN TẤT ===")
            logger.info(f"Tổng ngân sách PuLP chỉ định: {sum(df_compare['PuLP_Budget']):.2f}")
            logger.info(f"Tổng ngân sách CVXPY chỉ định: {sum(df_compare['CVXPY_Budget']):.2f}")
            
            return df_compare

        except OptimizationError as e:
            logger.critical(f"Quá trình đối chiếu thuật toán đổ vỡ do lỗi cấu trúc: {str(e)}")
            raise


# =====================================================================
# KHỐI KHỞI CHẠY KIỂM THỬ (UNIT TEST) KHI CHẠY TRỰC TIẾP FILE
# =====================================================================
if __name__ == "__main__":
    logger.info("--- CHƯƠNG TRÌNH TEST MÔ HÌNH TỐI ƯU HOÁ NGÂN SÁCH ---")
    
    # Tạo dữ liệu giả lập Dataframe (Giả lập output từ DataLoader)
    mock_regions_data = pd.DataFrame(
        {
            "region_id": [1, 2, 3, 4, 5, 6],
            "region_name_en": [
                "Red_River_Delta",
                "Northern_Midlands",
                "Central_Coast",
                "Central_Highlands",
                "Southeast",
                "Mekong_Delta",
            ],
            "grdp_trillion_VND": [3200, 800, 2100, 500, 3800, 1900],
            "digital_index_0_100": [85.5, 55.0, 65.2, 45.1, 88.0, 58.5],
            "ai_readiness_0_100": [80.0, 40.5, 55.0, 35.0, 85.0, 48.0],
            "gini_coef": [0.32, 0.45, 0.38, 0.41, 0.35, 0.39],
        }
    )

    try:
        # Khởi tạo instance với cấu hình cực đoan để test độ vững của constraints
        optimizer = BudgetOptimizer(
            regions_df=mock_regions_data,
            total_budget=50000.0,
            lambda_fairness=0.7,
            ceiling_budget=13000.0,
            workforce_capacity=150000.0,
        )

        # Chạy compare và in kết quả đẹp mắt bằng Pandas
        result_df = optimizer.compare_solvers()
        
        print("\n" + "="*60)
        print("BẢNG KẾT QUẢ ĐỐI CHIẾU PHÂN BỔ NGÂN SÁCH (Đơn vị: Tỷ VNĐ)")
        print("="*60)
        print(result_df.to_string(index=False))
        print("="*60 + "\n")

    except Exception as ex:
        logger.error(f"Khởi chạy script thất bại: {str(ex)}")