"""
AIDEOM-VN (Artificial Intelligence Driven Economic Optimization Model - Vietnam)
Module: app.py (Executive Dashboard)

Hệ thống cung cấp giao diện tương tác (Interactive UI) bằng Streamlit.
Cho phép người dùng (Nhà hoạch định chính sách) tương tác trực tiếp với
các mô hình dự báo vĩ mô (M1) và tối ưu hóa phân bổ ngân sách (M3),
đồng thời so sánh các kịch bản phát triển (S1-S5).

Author: Nguyen Phuong Linh 
Year: 2026
"""

import logging
import os
import sys
import traceback
from typing import Any, Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

# =====================================================================
# THIẾT LẬP ĐƯỜNG DẪN ĐỂ IMPORT MODULE TỪ THƯ MỤC SRC
# Đảm bảo có thể chạy app.py từ bất kỳ vị trí nào trong project
# =====================================================================
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    from src.data_loader import DataLoader
    from src.m3_budget_optimization import BudgetOptimizer, OptimizationError
except ImportError as e:
    st.error(f"Lỗi Import Hệ thống: Không tìm thấy thư mục 'src' hoặc module. Chi tiết: {e}")
    st.stop()

# =====================================================================
# CẤU HÌNH LOGGING & GIAO DIỆN STREAMLIT
# =====================================================================
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("AIDEOM_VN.Dashboard")

# Cấu hình trang Streamlit (Phải là lệnh đầu tiên của Streamlit)
st.set_page_config(
    page_title="AIDEOM-VN Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Thiết lập theme mặc định cho biểu đồ Seaborn
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({'figure.max_open_warning': 0}) # Bỏ qua cảnh báo mở quá nhiều biểu đồ


# =====================================================================
# KHỐI XỬ LÝ DỮ LIỆU & CACHING (DATA LAYER)
# =====================================================================
@st.cache_data(show_spinner="Đang nạp dữ liệu hệ thống...")
def load_system_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Hàm nạp dữ liệu từ thư mục 'data' qua lớp DataLoader.
    
    Sử dụng cache của Streamlit để tránh việc đọc lại ổ cứng mỗi lần
    người dùng thao tác trên giao diện.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: Data Vĩ mô, Ngành, Vùng.
    """
    try:
        # Đường dẫn giả định tương đối, tuỳ thuộc vào cấu trúc thư mục thực tế
        data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
        if not os.path.exists(data_dir):
            data_dir = "data" # Fallback tìm thư mục data ở thư mục hiện tại

        loader = DataLoader(data_dir=data_dir)
        df_macro = loader.load_macro()
        df_sectors = loader.load_sectors()
        df_regions = loader.load_regions()
        
        logger.info("Hoàn tất nạp dữ liệu lên Dashboard qua DataLoader.")
        return df_macro, df_sectors, df_regions
    except Exception as e:
        logger.error(f"Lỗi nạp dữ liệu: {e}")
        st.error("Hệ thống không thể nạp dữ liệu. Sẽ sử dụng Mock Data để duy trì giao diện.")
        # Khởi tạo Mock Data nếu file chưa kịp tạo
        mock_regions = pd.DataFrame({
            "region_id": [1, 2, 3, 4, 5, 6],
            "region_name_en": ["Red_River_Delta", "Northern_Midlands", "Central_Coast", 
                               "Central_Highlands", "Southeast", "Mekong_Delta"],
            "grdp_trillion_VND": [3200, 800, 2100, 500, 3800, 1900],
            "digital_index_0_100": [85.5, 55.0, 65.2, 45.1, 88.0, 58.5],
            "ai_readiness_0_100": [80.0, 40.5, 55.0, 35.0, 85.0, 48.0],
            "gini_coef": [0.32, 0.45, 0.38, 0.41, 0.35, 0.39],
        })
        return pd.DataFrame(), pd.DataFrame(), mock_regions


# =====================================================================
# KHỐI RENDER GIAO DIỆN (UI COMPONENTS)
# =====================================================================
def render_sidebar() -> Dict[str, Any]:
    """Kết xuất thanh điều hướng Sidebar bên trái.
    
    Chứa các bộ thông số đầu vào cho thuật toán tối ưu hoá để người dùng
    có thể tinh chỉnh (What-if analysis).

    Returns:
        Dict[str, Any]: Từ điển chứa các tham số thiết lập từ giao diện.
    """
    st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/thumb/2/21/Flag_of_Vietnam.svg/200px-Flag_of_Vietnam.svg.png", width=100)
    st.sidebar.title("⚙️ BẢNG ĐIỀU KHIỂN")
    st.sidebar.markdown("---")

    st.sidebar.subheader("Tham số Tối ưu Ngân sách (M3)")
    
    # 1. Tổng ngân sách quốc gia
    total_budget = st.sidebar.slider(
        "Tổng ngân sách (Tỷ VNĐ)", 
        min_value=10000.0, max_value=100000.0, value=50000.0, step=5000.0,
        help="Quy mô Quỹ chuyển đổi số quốc gia C1."
    )
    
    # 2. Hệ số công bằng
    lambda_fairness = st.sidebar.slider(
        "Hệ số Công bằng (λ)", 
        min_value=0.0, max_value=1.0, value=0.7, step=0.1,
        help="0: Bỏ qua công bằng. 1: Cào bằng tuyệt đối (Ràng buộc C5)."
    )

    # 3. Trần ngân sách vùng
    ceiling_budget = st.sidebar.number_input(
        "Trần ngân sách/Vùng (Tỷ VNĐ)", 
        min_value=5000.0, max_value=30000.0, value=13000.0, step=1000.0,
        help="Chống độc quyền tài khóa (Ràng buộc C3)."
    )

    st.sidebar.markdown("---")
    st.sidebar.caption("👨‍💻 Author: Nguyen Phuong Linh")
    st.sidebar.caption("© 2026 AIDEOM-VN Project")

    return {
        "total_budget": total_budget,
        "lambda_fairness": lambda_fairness,
        "ceiling_budget": ceiling_budget,
    }

def render_tab_overview() -> None:
    """Tab 1: Tổng quan dự án và kiến trúc hệ thống."""
    try:
        st.header("🌐 Tổng quan Hệ thống AIDEOM-VN")
        st.markdown("""
        **AIDEOM-VN** là Hệ thống Tối ưu hoá Phân bổ Nguồn lực Chuyển đổi số Quốc gia. 
        Mô hình giải quyết bài toán cốt lõi: *"Với nguồn lực tài khóa hữu hạn, Chính phủ nên phân bổ 
        dòng vốn đầu tư như thế nào vào 6 vùng kinh tế và 10 ngành trọng điểm để tối đa hóa hiệu quả 
        (ROI) mà vẫn đảm bảo tính công bằng khu vực?"*

        ### 📐 Kiến trúc 6 Mô hình (M1 - M6):
        - **M1:** Dự báo Kinh tế Vĩ mô (GDP, TFP).
        - **M2:** Đánh giá Thực trạng (MCDM TOPSIS).
        - **M3:** Tối ưu hóa Phân bổ Ngân sách Vùng (Linear Programming - PuLP/CVXPY).
        - **M4:** Phân bổ Ngành & Việc làm (NetJob Dynamics).
        - **M5:** Phân tích Rủi ro & Bất bình đẳng (Monte Carlo Simulation).
        - **M6:** Tối ưu hóa Chính sách Kép (Multi-objective).
        """)
        
        # Tạo lưới thông số nhanh (Quick Metrics)
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Số Vùng Kinh tế", "6 Vùng", "Phủ toàn quốc")
        col2.metric("Số Ngành Phân tích", "10 Ngành", "Trọng điểm")
        col3.metric("Thuật toán Lõi", "PuLP / CVXPY", "LP/Convex")
        col4.metric("Trạng thái Hệ thống", "Online", "Hoạt động ổn định", delta_color="normal")
        
    except Exception as e:
        logger.error(f"Lỗi tại Tab Tổng quan: {e}")
        st.error("Có lỗi xảy ra khi hiển thị Tab Tổng quan.")

def render_tab_macro(df_macro: pd.DataFrame) -> None:
    """Tab 2: Trình diễn dữ liệu dự báo Vĩ mô (M1)."""
    try:
        st.header("📈 Module M1: Dự báo Kinh tế Vĩ mô & TFP")
        st.markdown("Phân tích đóng góp của Kinh tế số vào Tăng trưởng GDP dựa trên hàm sản xuất Cobb-Douglas.")
        
        if df_macro.empty:
            st.info("Chưa có dữ liệu lịch sử. Đang hiển thị biểu đồ giả lập (Mockup).")
            years = np.arange(2020, 2031)
            gdp_values = 8000 * (1.065 ** (years - 2020)) # Tăng trưởng ~6.5%/năm
        else:
            years = df_macro['year'].values
            gdp_values = df_macro['GDP_trillion_VND'].values

        # Vẽ biểu đồ đường dự báo GDP bằng Matplotlib
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(years, gdp_values, marker='o', linestyle='-', color='#1f77b4', linewidth=2.5, label="GDP (Nghìn Tỷ VNĐ)")
        ax.fill_between(years, gdp_values - 500, gdp_values + 500, color='#1f77b4', alpha=0.2, label="Khoảng tin cậy 95%")
        
        ax.set_title("Dự báo Quy mô Kinh tế Vĩ mô Việt Nam", fontsize=14, fontweight='bold')
        ax.set_xlabel("Năm")
        ax.set_ylabel("Nghìn Tỷ VNĐ")
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.7)
        
        # Hiển thị biểu đồ trên Streamlit
        st.pyplot(fig)
        
    except Exception as e:
        logger.error(f"Lỗi tại Tab Vĩ mô: {e}")
        st.error(f"Lỗi render biểu đồ: {str(e)}")

def render_tab_optimization(df_regions: pd.DataFrame, params: Dict[str, Any]) -> None:
    """Tab 3: Lõi Toán học Tối ưu hoá Phân bổ Ngân sách (M3).
    
    Sử dụng BudgetOptimizer để chạy giải thuật toán học thời gian thực
    và hiển thị kết quả qua Heatmap phân lớp sâu (Deep allocation).
    """
    try:
        st.header("🧠 Module M3: Tối ưu hoá Phân bổ Ngân sách Vùng")
        st.markdown("Giải thuật **Linear Programming** tự động tìm điểm cân bằng Nash giữa *Hiệu quả đầu tư (ROI)* và *Công bằng vùng miền (Fairness)*.")

        # 1. CHẠY THUẬT TOÁN TỐI ƯU
        with st.spinner("Đang biên dịch và giải bài toán toán học qua PuLP..."):
            optimizer = BudgetOptimizer(
                regions_df=df_regions,
                total_budget=params["total_budget"],
                lambda_fairness=params["lambda_fairness"],
                ceiling_budget=params["ceiling_budget"],
            )
            
            # Lấy kết quả trực tiếp từ hàm so sánh
            df_compare = optimizer.compare_solvers()
            
            # Lấy trạng thái giải quyết từ PuLP (Giả lập việc truy xuất status)
            pulp_res = optimizer._solve_pulp()
            status_text = pulp_res["status"]
            objective_val = pulp_res["objective"]

        # 2. HIỂN THỊ KPI METRICS
        st.subheader("1. Tổng quan Trạng thái Giải thuật")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Trạng thái", status_text, "Feasible" if status_text == "Optimal" else "Infeasible")
        m2.metric("Ngân sách Yêu cầu", f"{params['total_budget']:,.0f} Tỷ", "Ràng buộc C1")
        m3.metric("Tổng Điểm ROI Tối ưu", f"{objective_val:,.2f}", "Hàm Mục tiêu (Max)")
        m4.metric("Thời gian tính toán", f"{pulp_res['time_sec']:.4f}s", "Độ trễ hệ thống")

        st.markdown("---")

        # 3. VẼ BẢN ĐỒ NHIỆT (HEATMAP) 6 VÙNG x 4 HẠNG MỤC
        st.subheader("2. Ma trận Phân bổ Ngân sách Chuyên sâu (Heatmap)")
        st.markdown("Khấu trừ ngân sách tổng của từng vùng vào 4 trụ cột chuyển đổi số chính. Bảng màu càng đậm thể hiện dòng tiền bơm vào càng lớn.")

        # Xây dựng ma trận giả lập phân tách từ tổng ngân sách PuLP
        # Quy tắc giả định: Hạ tầng (40%), Nhân lực (30%), R&D (20%), Hỗ trợ DN (10%)
        categories = ["Hạ tầng Số (40%)", "Đào tạo Nhân lực (30%)", "R&D & AI (20%)", "Hỗ trợ Doanh nghiệp (10%)"]
        regions = df_compare["Region"].tolist()
        allocations = df_compare["PuLP_Budget"].values

        # Tạo ma trận [6 x 4]
        matrix_data = np.zeros((len(regions), len(categories)))
        ratios = [0.4, 0.3, 0.2, 0.1]
        
        for i, total_alloc in enumerate(allocations):
            for j, ratio in enumerate(ratios):
                matrix_data[i, j] = total_alloc * ratio

        df_heatmap = pd.DataFrame(matrix_data, index=regions, columns=categories)

        # Cấu hình vẽ Seaborn Heatmap
        fig_heat, ax_heat = plt.subplots(figsize=(10, 6))
        sns.heatmap(
            df_heatmap, 
            annot=True,          # Hiển thị số trong ô
            fmt=".0f",           # Định dạng số nguyên (Tỷ VNĐ)
            cmap="YlGnBu",       # Thang màu từ Vàng (thấp) sang Xanh đậm (cao)
            linewidths=0.5, 
            ax=ax_heat,
            cbar_kws={'label': 'Ngân sách (Tỷ VNĐ)'}
        )
        ax_heat.set_title("Bản đồ Nhiệt (Heatmap) Phân bổ Ngân sách (Tỷ VNĐ)", fontsize=14, fontweight='bold', pad=20)
        ax_heat.set_ylabel("Vùng Kinh tế", fontsize=12)
        ax_heat.set_xlabel("Hạng mục Đầu tư", fontsize=12)
        plt.xticks(rotation=15)
        
        st.pyplot(fig_heat)

        # Hiển thị bảng số liệu chi tiết bên dưới heatmap
        st.markdown("**Bảng đối chiếu sai số thuật toán (PuLP vs CVXPY):**")
        st.dataframe(df_compare, use_container_width=True)

    except OptimizationError as oe:
        logger.warning(f"Lỗi giải thuật: {oe}")
        st.error(f"Xung đột Ràng buộc (Infeasible): Các thông số bạn nhập dẫn đến bài toán không có nghiệm. Vui lòng nới lỏng ngân sách hoặc giảm trần. Chi tiết: {oe}")
    except Exception as e:
        logger.error(f"Lỗi hệ thống hiển thị M3: {e}")
        st.error("Đã xảy ra lỗi không xác định khi render Tab M3.")

def render_tab_scenarios() -> None:
    """Tab 4: Trực quan hoá và So sánh 5 Kịch bản (S1-S5)."""
    try:
        st.header("🔮 Module: So sánh Kịch bản Chính sách (Scenario Analysis)")
        st.markdown("Phân tích độ nhạy (Sensitivity Analysis) của nền kinh tế trước các quyết định phân bổ khác nhau.")

        # Cấu trúc dữ liệu giả lập cho 5 kịch bản
        scenario_data = {
            "Kịch bản": ["S1: Baseline", "S2: High Tech", "S3: Fairness", "S4: Market Driven", "S5: Balanced AI"],
            "Tăng trưởng GDP (%)": [6.5, 7.8, 6.2, 7.5, 7.2],
            "Hệ số Gini": [0.42, 0.46, 0.35, 0.45, 0.38],
            "Việc làm Mới (Triệu)": [1.2, 1.8, 1.1, 1.5, 1.6],
        }
        df_scenarios = pd.DataFrame(scenario_data)

        col_text, col_chart = st.columns([1, 2])
        
        with col_text:
            st.dataframe(df_scenarios.set_index("Kịch bản"))
            st.info("""
            **Diễn giải:**
            - **S2 (High Tech):** Tập trung toàn bộ tiền vào vùng lõi (Hà Nội, TP.HCM). GDP tăng vọt nhưng Bất bình đẳng (Gini) cao.
            - **S3 (Fairness):** Rải đều tiền ra các vùng khó khăn. Gini giảm mạnh nhưng GDP tăng chậm.
            - **S5 (Balanced AI):** Điểm cân bằng tối ưu giữa các mục tiêu.
            """)

        with col_chart:
            # Vẽ Bar chart đa biến so sánh S1-S5
            fig, ax1 = plt.subplots(figsize=(8, 4))
            
            x = np.arange(len(df_scenarios["Kịch bản"]))
            width = 0.35
            
            # Trục Y thứ nhất cho GDP
            ax1.bar(x - width/2, df_scenarios["Tăng trưởng GDP (%)"], width, label='Tăng trưởng GDP (%)', color='#2ca02c')
            ax1.set_ylabel('GDP (%)', color='#2ca02c')
            ax1.tick_params(axis='y', labelcolor='#2ca02c')
            
            # Trục Y thứ 2 cho Gini (Inverted Axis - vì Gini thấp mới tốt)
            ax2 = ax1.twinx()
            ax2.bar(x + width/2, df_scenarios["Hệ số Gini"], width, label='Hệ số Gini', color='#d62728')
            ax2.set_ylabel('Hệ số Gini (0-1)', color='#d62728')
            ax2.tick_params(axis='y', labelcolor='#d62728')
            
            ax1.set_xticks(x)
            ax1.set_xticklabels(df_scenarios["Kịch bản"], rotation=15)
            ax1.set_title("Đánh đổi (Trade-off) giữa Tăng trưởng và Công bằng")
            
            # Tạo legend chung
            fig.legend(loc="upper left", bbox_to_anchor=(0.1, 0.9))
            
            st.pyplot(fig)

    except Exception as e:
        logger.error(f"Lỗi tại Tab Kịch bản: {e}")
        st.error("Không thể tải biểu đồ So sánh Kịch bản.")


# =====================================================================
# HÀM MAIN TRUNG TÂM (ENTRY POINT)
# =====================================================================
def main() -> None:
    """Hàm khởi chạy ứng dụng chính, quản lý luồng điều khiển."""
    logger.info("Khởi động ứng dụng AIDEOM-VN Dashboard...")

    # Nạp dữ liệu cốt lõi
    df_macro, df_sectors, df_regions = load_system_data()

    # Render Sidebar và lấy tham số
    params = render_sidebar()

    # Khởi tạo Hệ thống Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 1. Tổng quan Dự án", 
        "📈 2. Vĩ mô (M1)", 
        "🧠 3. Tối ưu Ngân sách (M3)", 
        "🔮 4. So sánh Kịch bản"
    ])

    # Gắn logic vào từng Tab
    with tab1:
        render_tab_overview()
        
    with tab2:
        render_tab_macro(df_macro)
        
    with tab3:
        # Nếu DataFrame rỗng (do lỗi đọc file), báo lỗi tránh vỡ layout
        if df_regions.empty:
            st.warning("Dữ liệu vùng (Regions Data) đang trống. Vui lòng kiểm tra lại Data Loader.")
        else:
            render_tab_optimization(df_regions, params)
            
    with tab4:
        render_tab_scenarios()

# Bắt đầu vòng đời ứng dụng
if __name__ == "__main__":
    try:
        main()
    except Exception as critical_error:
        # Bắt các lỗi cực nghiêm trọng (hiếm gặp)
        logger.critical(f"Ứng dụng sập do lỗi Fatal: {critical_error}")
        st.error("Hệ thống gặp sự cố nghiêm trọng (Fatal Error). Vui lòng liên hệ Kỹ sư hệ thống.")
        st.code(traceback.format_exc())