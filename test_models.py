"""
Module tests/test_models.py phục vụ quy trình Kiểm thử tự động (Automated Unit Testing).

Kiểm tra tính toàn vẹn của Data Layer (DataLoader) và tính chính xác của các 
ràng buộc toán học kinh tế trong Core Model Layer (BudgetOptimizer).

Author: Senior Python Developer
Year: 2026
"""

import os
import sys
import logging
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

# =====================================================================
# THIẾT LẬP ĐƯỜNG DẪN ĐỂ IMPORT MODULE TỪ THƯ MỤC SRC
# =====================================================================
# Lấy đường dẫn gốc của project để import src một cách trơn tru
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Import các Class cần kiểm thử từ dự án
from src.data_loader import DataLoader, DataValidationError
from src.m3_budget_optimization import BudgetOptimizer, OptimizationError

# Tắt log cảnh báo khi chạy test để console report được sạch sẽ
logging.getLogger("AIDEOM_VN").setLevel(logging.CRITICAL)


# =====================================================================
# FIXTURES: MOCK DATA (DỮ LIỆU GIẢ LẬP ĐỂ TEST)
# =====================================================================
@pytest.fixture
def mock_macro_df() -> pd.DataFrame:
    """Fixture tạo dữ liệu vĩ mô giả lập chuẩn cấu trúc."""
    return pd.DataFrame({
        "year": [2020, 2021, 2022],
        "GDP_trillion_VND": [8044.4, 8487.5, 9513.3],
        "GDP_growth_pct": [2.91, 2.58, 8.02],
        "digital_economy_share_GDP_pct": [12.0, 12.7, 14.3]
    })

@pytest.fixture
def mock_regions_df() -> pd.DataFrame:
    """Fixture tạo dữ liệu 6 vùng kinh tế chuẩn để test giải thuật PuLP/CVXPY."""
    return pd.DataFrame({
        "region_id": [1, 2, 3, 4, 5, 6],
        "region_name_en": [
            "Red_River_Delta", "Northern_Midlands", "Central_Coast", 
            "Central_Highlands", "Southeast", "Mekong_Delta"
        ],
        # Đặt GRDP đủ lớn để ràng buộc C6 (Hấp thụ vốn) không bị nghẽn
        "grdp_trillion_VND": [4000, 2000, 3000, 1500, 4500, 2500],
        # Digital Index & AI Readiness có sự phân hóa mạnh để thấy rõ tác dụng của Lambda
        "digital_index_0_100": [85.0, 40.0, 60.0, 35.0, 90.0, 50.0],
        "ai_readiness_0_100":  [82.0, 38.0, 55.0, 30.0, 88.0, 45.0],
        "gini_coef": [0.32, 0.45, 0.38, 0.41, 0.35, 0.39]
    })


# =====================================================================
# CLASS 1: KIỂM THỬ MODULE XỬ LÝ DỮ LIỆU (DATA LOADER)
# =====================================================================
class TestDataLoader:
    """Tập hợp các Test Case dành riêng cho việc nạp và xử lý dữ liệu."""

    def test_load_macro_data(self, tmp_path: Any, mock_macro_df: pd.DataFrame) -> None:
        """Kiểm thử hàm load_macro() và cơ chế điền giá trị khuyết thiếu.
        
        Quy trình (AAA):
        - Arrange: Tạo file CSV tạm thời từ Mock Data, cố tình tạo ra Missing Values.
        - Act: Dùng DataLoader đọc file này.
        - Assert: Kiểm tra số dòng, cột và xem lỗi NaN đã được tự động impute chưa.
        """
        # Trích xuất thư mục tạm của pytest
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        
        # Cố tình tạo 1 ô dữ liệu trống (NaN) tại năm 2022, cột digital_economy
        df_with_nan = mock_macro_df.copy()
        df_with_nan.loc[2, "digital_economy_share_GDP_pct"] = np.nan
        
        # Lưu ra file CSV
        file_path = data_dir / "vietnam_macro_2020_2025.csv"
        df_with_nan.to_csv(file_path, index=False)

        # Khởi tạo DataLoader trỏ vào thư mục tạm
        loader = DataLoader(data_dir=str(data_dir))
        
        # Gọi hàm cần test
        result_df = loader.load_macro("vietnam_macro_2020_2025")

        # Kiểm tra kết quả
        assert len(result_df) == 3, "Số lượng bản ghi bị sai lệch"
        assert "GDP_growth_pct" in result_df.columns, "Thiếu cột cấu trúc"
        
        # Kiểm tra thuật toán bù đắp (Imputation): Giá trị NaN phải được điền bằng trung bình
        expected_mean = (12.0 + 12.7) / 2
        assert result_df.loc[2, "digital_economy_share_GDP_pct"] == pytest.approx(expected_mean), \
            "Thuật toán Impute Missing Values không hoạt động chính xác"

    def test_validate_dataframe_raises_error(self) -> None:
        """Kiểm thử tính năng bắt lỗi cấu trúc (Validation Guardrail)."""
        loader = DataLoader(data_dir="dummy")
        # Khởi tạo DataFrame sai lệch hoàn toàn so với yêu cầu
        bad_df = pd.DataFrame({"wrong_column_1": [1, 2], "wrong_column_2": [3, 4]})
        
        # Đảm bảo hệ thống ném ra ngoại lệ DataValidationError
        with pytest.raises(DataValidationError) as excinfo:
            loader.validate_dataframe(bad_df, file_type="macro")
        
        assert "Thiếu các cột bắt buộc" in str(excinfo.value)


# =====================================================================
# CLASS 2: KIỂM THỬ MODULE TỐI ƯU HÓA NGÂN SÁCH (M3)
# =====================================================================
class TestBudgetOptimizer:
    """Tập hợp các Test Case khắt khe về Quy hoạch tuyến tính (LP)
    
    Đảm bảo 6 ràng buộc kinh tế (C1 -> C6) được tuân thủ nghiêm ngặt bằng 
    các phép toán Assert giá trị cực trị.
    """

    def test_m3_optimization_is_optimal(self, mock_regions_df: pd.DataFrame) -> None:
        """Kiểm thử trạng thái tìm nghiệm của cả 2 Solver (PuLP & CVXPY).
        
        Hệ thống phải tìm được điểm hội tụ (Optimal) chứ không rơi vào Infeasible.
        """
        optimizer = BudgetOptimizer(
            regions_df=mock_regions_df,
            total_budget=50000.0,
            lambda_fairness=0.7,
            ceiling_budget=13000.0,
            workforce_capacity=200000.0 # Dư dả nhân lực để không gây infeasible
        )

        res_pulp = optimizer._solve_pulp()
        res_cvxpy = optimizer._solve_cvxpy()

        # Đảm bảo bài toán tìm được nghiệm tối ưu
        assert res_pulp["status"] == "Optimal", "Solver PuLP không tìm được nghiệm tối ưu"
        assert res_cvxpy["status"] in ["optimal", "optimal_inaccurate"], "Solver CVXPY thất bại"
        
        # Đảm bảo giá trị hàm mục tiêu của 2 bên chênh lệch không đáng kể (Sai số < 0.1)
        assert res_pulp["objective"] == pytest.approx(res_cvxpy["objective"], abs=0.1), \
            "Hàm mục tiêu giữa PuLP và CVXPY có sự sai lệch nghiêm trọng"

    def test_budget_constraints(self, mock_regions_df: pd.DataFrame) -> None:
        """Kiểm thử C1: Ràng buộc tổng ngân sách vĩ mô (Macro Budget Limit).
        
        Kỳ vọng: Tổng số tiền chia cho 6 vùng phải xấp xỉ bằng (hoặc nhỏ hơn/bằng) 50,000.
        Tuy nhiên do hàm mục tiêu là Maximize, thuật toán sẽ phân bổ kịch trần 50,000.
        """
        TOTAL_BUDGET = 50000.0
        optimizer = BudgetOptimizer(
            regions_df=mock_regions_df,
            total_budget=TOTAL_BUDGET,
            ceiling_budget=15000.0,
        )
        
        res = optimizer._solve_pulp()
        allocations: Dict[str, float] = res["allocations"]
        
        # Tính tổng thực tế phân bổ
        total_allocated = sum(allocations.values())
        
        # Sử dụng pytest.approx để so sánh số thập phân tránh lỗi floating-point
        assert total_allocated == pytest.approx(TOTAL_BUDGET, rel=1e-5), \
            f"Tổng ngân sách phân bổ {total_allocated} không bằng Quỹ 50000 Tỷ"

    def test_fairness_constraint_lambda(self, mock_regions_df: pd.DataFrame) -> None:
        """Kiểm thử C5: Ràng buộc Công bằng vùng miền bằng hệ số Lambda = 0.7.
        
        Kỳ vọng: Mức trung bình là 50000 / 6 = 8333.33. 
        Với Lambda = 0.7, mức thấp nhất không được dưới: 8333.33 * 0.7 = 5833.33.
        Ngay cả vùng yếu kém nhất (Central_Highlands) cũng phải nhận được mức này.
        """
        TOTAL_BUDGET = 50000.0
        N_REGIONS = 6
        LAMBDA_VAL = 0.7
        
        expected_minimum_floor = LAMBDA_VAL * (TOTAL_BUDGET / N_REGIONS)
        
        optimizer = BudgetOptimizer(
            regions_df=mock_regions_df,
            total_budget=TOTAL_BUDGET,
            lambda_fairness=LAMBDA_VAL
        )
        
        res = optimizer._solve_pulp()
        allocations = res["allocations"]
        
        for region, budget in allocations.items():
            # Sai số làm tròn cho phép là 0.01 tỷ
            assert budget >= expected_minimum_floor - 0.01, \
                f"Vùng {region} nhận {budget} Tỷ, vi phạm mức công bằng tổi thiểu {expected_minimum_floor}"

    def test_ceiling_and_floor_constraints(self, mock_regions_df: pd.DataFrame) -> None:
        """Kiểm thử C2 (Sàn 3%) và C3 (Trần 13000 Tỷ).
        
        Chống độc quyền tài khóa và chống bỏ rơi vùng đáy.
        """
        TOTAL_BUDGET = 50000.0
        CEILING = 13000.0
        FLOOR_PCT = 0.03
        
        optimizer = BudgetOptimizer(
            regions_df=mock_regions_df,
            total_budget=TOTAL_BUDGET,
            ceiling_budget=CEILING,
            lambda_fairness=0.0  # Tắt công bằng Lambda để test C2/C3 rõ ràng nhất
        )
        
        res = optimizer._solve_pulp()
        allocations = res["allocations"]
        
        absolute_floor = TOTAL_BUDGET * FLOOR_PCT # = 1500 Tỷ
        
        for region, budget in allocations.items():
            # Test Trần (C3)
            assert budget <= CEILING + 0.01, \
                f"Lỗi Ceiling: Vùng {region} nhận {budget} Tỷ, vượt trần {CEILING}"
            # Test Sàn (C2)
            assert budget >= absolute_floor - 0.01, \
                f"Lỗi Floor: Vùng {region} nhận {budget} Tỷ, thủng sàn {absolute_floor}"

    def test_infeasible_scenario(self, mock_regions_df: pd.DataFrame) -> None:
        """Kiểm thử kịch bản không thể giải (Infeasible) để xem cơ chế bắt lỗi.
        
        Cố tình cài đặt trần ngân sách rất thấp (VD: 5000 tỷ/vùng). 
        Tổng tối đa 6 vùng chỉ được 30.000 Tỷ. Nhưng lại ép mô hình phải giải ngân hết 50.000 Tỷ.
        Điều này chắc chắn gây ra xung đột toán học (Infeasible).
        """
        optimizer = BudgetOptimizer(
            regions_df=mock_regions_df,
            total_budget=50000.0,
            ceiling_budget=5000.0, # Trần quá thấp, tạo mâu thuẫn trực tiếp với C1
        )
        
        res_pulp = optimizer._solve_pulp()
        # Mô hình phải nhận diện được trạng thái Infeasible
        assert res_pulp["status"] == "Infeasible", \
            "Thuật toán không phát hiện được kịch bản xung đột tài khoá (Infeasible)"


# =====================================================================
# THỰC THI KIỂM THỬ NHANH TỪ COMMAND LINE NẾU KHÔNG DÙNG LỆNH PYTEST
# =====================================================================
if __name__ == "__main__":
    print("Vui lòng chạy file này bằng công cụ pytest. Câu lệnh:")
    print("pytest tests/test_models.py -v -s")